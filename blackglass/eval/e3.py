"""E3 paired redaction experiment. Configuration and margin selection use validation only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from blackglass import ocr, redaction
from blackglass.contracts import OCRStatus, Selection
from blackglass.data import manifest
from blackglass.eval import _common, e2
from blackglass.eval._cohort import load_cohort
from blackglass.eval._detectors import E3_CONFIG as CONFIG_PATH, selected_detector
from blackglass.text_metrics import NORMALIZATION_POLICY, tokens

POLICY = "bg-c1-e3/1"
# Follow-up protocols with the rebuilt checkpoint. v3 differs from v2 only in the OCR time limit.
SOLO_POLICIES = {"solo_v2": "bg-c1-e3/2", "solo_v3": "bg-c1-e3/3"}
SOLO_TIMEOUTS = {"solo_v2": 180, "solo_v3": 900}
STRATEGIES = ("annotated", "pipeline")


def _readings(image, targets, boxes, mode, params, *, full=None):
    if full is None:
        full = redaction.read_area(image, mode, params)
    full_text = redaction.text_of(full)
    readings = {}
    for target, box in zip(targets, boxes, strict=True):
        x1, y1, x2, y2 = box
        line = redaction.read_area(image[y1:y2, x1:x2], mode, params, line=True)
        readings[target.target_id] = redaction.evidence(
            target.reference, redaction.text_of(line), full_text, words=full.words, box=box)
    return readings, full


def _pipeline(image, regions, mode, params):
    if regions is None:
        return [], "detector_error"
    if not regions:
        return [], "no_regions"
    reading = ocr.ocr(image, regions, preprocessing=mode, config=params)
    if reading.status != OCRStatus.OK:
        return [], "selection_ocr_error"
    choices = [Selection("line", line.id, line.box) for line in reading.lines]
    return choices, "ok" if choices else "no_lines"


def _original(image, regions, mode, params, cache):
    """Reuse only successful, margin-independent observations within one run."""
    if cache is not None and regions is not None:
        key = (image.shape, hashlib.sha256(memoryview(image)).digest(),
               tuple((r.id, tuple(r.box)) for r in regions), mode,
               json.dumps(params, sort_keys=True), ocr.OCR_VERSION)
        if key in cache:
            return cache[key]
    choices, state = _pipeline(image, regions, mode, params)
    full = redaction.read_area(image, mode, params)
    result = tuple(choices), state, full
    if (cache is not None and regions is not None and full.status == OCRStatus.OK
            and state in {"ok", "no_lines", "no_regions"}):
        cache[key] = result
    return result


def _overlay(path, before, after, baseline, post, boxes):
    """Draw only on separate presentation copies, after all OCR calls."""
    panels = []
    for pixels, reading in ((before, baseline), (after, post)):
        panel = Image.fromarray(pixels).copy()
        draw = ImageDraw.Draw(panel)
        outlines = [(box, "orange") for box in boxes]
        outlines.extend((line.box, "deepskyblue") for line in reading.lines)
        for rectangle, color in outlines:
            x1, y1, x2, y2 = rectangle
            draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=2)
        panel.thumbnail((900, 720))
        panels.append(panel)
    comparison = Image.new("RGB", (2 * panels[0].width, panels[0].height))
    comparison.paste(panels[0])
    comparison.paste(panels[1], (panels[0].width, 0))
    comparison.save(path)


def evaluate_image(image, targets, *, kind, regions, params, margin, figures=None, originals=None):
    """Keep pipeline choices independent of annotations. One row per target and condition."""
    size = image.shape[1], image.shape[0]
    boxes = [redaction.expand_box(t.box, size, margin) for t in targets]
    manual = [Selection("line", t.target_id, t.box) for t in targets]
    token_counts = Counter(word for target in targets for word in tokens(target.reference))
    rows = []
    for mode in redaction.MODES:
        choices, state, original_ocr = _original(image, regions, mode, params, originals)
        before, _ = _readings(image, targets, boxes, mode, params, full=original_ocr)
        for strategy, chosen, selection_status in (
                ("annotated", manual, "ok"), ("pipeline", choices, state)):
            masked = redaction.redact(image, chosen, margin_px=margin)
            exported = redaction.export_png(masked.image_rgb)
            decoded = redaction.decode_export(exported)
            after, exported_ocr = _readings(decoded, targets, boxes, mode, params)
            area = int(masked.mask.sum())
            original_area = int(redaction.union_mask(size, [choice.box for choice in chosen]).sum())
            if figures is not None:
                name = f"{targets[0].image_id}_{strategy}_{mode}.png"
                _overlay(figures / name, image, decoded, original_ocr, exported_ocr, boxes)
            for target, region in zip(targets, boxes, strict=True):
                x1, y1, x2, y2 = target.box
                coverage = float(masked.mask[y1:y2, x1:x2].mean())
                row = {
                    "image_id": target.image_id, "target_id": target.target_id, "kind": kind,
                    "strategy": strategy, "mode": mode, "margin_px": margin, "crop": region,
                    "selection_status": selection_status, "selection_count": len(chosen),
                    "area_px": area, "extra_area_px": area - original_area,
                    "target_coverage": coverage, "miss": coverage == 0,
                }
                for phase, reading in (("before", before), ("after", after)):
                    values = reading[target.target_id]
                    row.update({f"{phase}_{key}": value for key, value in values.items()})
                    ambiguous = values["repeated"] or any(
                        token_counts[word] > 1 for word in values["matched_tokens"])
                    row[f"{phase}_ambiguous"] = ambiguous
                    row[f"{phase}_collision"] = ambiguous or values["outside_match"] is True
                rows.append(row)
    return rows


def summarize(rows):
    eligible = [r for r in rows if r["before_readable"] is True]
    denominator = len(eligible)
    residual = sum(r["after_readable"] is True for r in eligible)
    unknown = sum(r["after_readable"] is None for r in eligible)
    baseline_unknown = sum(r["before_readable"] is None for r in rows)
    images = {r["image_id"]: r for r in rows}
    failures = sum(r["selection_status"].endswith("_error") for r in images.values())
    complete = not (baseline_unknown or failures or any(r["after_readable"] is None for r in rows))
    # Diagnostic only. Selection and completeness always use the primary rule above.
    regional = [r for r in rows if r["before_regional_readable"] is True]
    remaining = sum(r["after_regional_readable"] is True for r in regional)
    regional_complete = complete and all(
        r[f"{phase}_regional_readable"] is not None for r in rows for phase in ("before", "after"))
    diagnostics = {
        f"{phase}_{field}": sum(r[f"{phase}_{field}"] is True for r in rows)
        for phase in ("before", "after")
        for field in ("full_match", "regional_match", "outside_match", "outside_only", "mixed_match", "ambiguous")
    }
    return {
        "targets": len(rows), "images": len(images), "complete": complete,
        "baseline_readable": denominator, "baseline_unknown": baseline_unknown,
        "baseline_unreadable": len(rows) - denominator - baseline_unknown,
        "still_readable": residual, "unknown_among_eligible": unknown,
        "post_unknown": sum(r["after_readable"] is None for r in rows),
        "rate": residual / denominator if denominator and complete else None,
        "lower": residual / denominator if denominator else None,
        "upper": (residual + unknown) / denominator if denominator else None,
        "selection_errors": failures, "missed_targets": sum(r["miss"] for r in rows),
        "collisions": sum(r["before_collision"] or r["after_collision"] for r in rows),
        **diagnostics,
        "before_regional_unknown": sum(r["before_regional_readable"] is None for r in rows),
        "after_regional_unknown": sum(r["after_regional_readable"] is None for r in rows),
        "regional_baseline_readable": len(regional), "regional_still_readable": remaining,
        "regional_complete": regional_complete,
        "regional_rate": remaining / len(regional) if regional and regional_complete else None,
        "residual_from_outside_only": sum(r["after_readable"] is True and
                                           r["after_regional_readable"] is False for r in eligible),
        "selected": sum(r["selection_count"] for r in images.values()),
        "area_px": sum(r["area_px"] for r in images.values()),
        "extra_area_px": sum(r["extra_area_px"] for r in images.values()),
    }


def _write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, tuple)) else v
                             for k, v in row.items()})


def _save(directory, rows, metrics):
    from matplotlib.figure import Figure

    failures = [r for r in rows if r["miss"] or r["selection_status"] != "ok"
                or r["before_readable"] is None or r["after_readable"] is None
                or (r["before_readable"] and r["after_readable"])]
    _write_csv(directory / "per_sample.csv", rows, list(rows[0]))
    _write_csv(directory / "failure_cases.csv", failures, list(rows[0]))
    summary = metrics["conditions"]
    _write_csv(directory / "condition_summary.csv", [{"condition": k, **v} for k, v in summary.items()],
               ["condition", *next(iter(summary.values()))])
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    for index, stats in enumerate(summary.values()):
        rate = stats["rate"]
        if rate is None:
            ax.text(index, .05, "Unavailable", ha="center")
        else:
            ax.bar(index, rate, color="#006d77")
            ax.text(index, rate + .02, f"{stats['still_readable']}/{stats['baseline_readable']}", ha="center")
    ax.set_xticks(range(len(summary)), list(summary))
    ax.set_xlim(-.5, len(summary) - .5)
    ax.set(ylim=(0, 1.15), ylabel="Residual readable share", title=f"E3 · {metrics['split']} · Tesseract 5")
    fig.savefig(directory / "figures" / "conditions.png")
    with manifest.atomic_text_writer(directory / "metrics.json") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)


def _photo_detector(settings):
    """One lazy YOLO instance per invocation. Cache only immutable original-image Regions."""
    predict = settings.predictor()
    identity = (settings.backend, settings.hashes["detector_config"], settings.hashes.get("weights"))
    cache = {}

    def detect(row, rgb):
        key = (row["image_id"], row["sha256"], identity)
        if key not in cache:
            cache[key] = tuple(predict(rgb.copy()))
        return cache[key]

    return detect


def _run_margin(root, paths, stage, out, cohort, config, params, margin, detect, argv, info, input_hashes,
                originals, workers=1):
    images, by_image = cohort.images, cohort.by_image
    directory = _common.unique_run_dir(out, stage)
    figures = directory / "figures"
    figures.mkdir()
    rows = []
    order = list(by_image)
    solo = config["policy"] in SOLO_POLICIES.values()
    if solo:
        with (directory / "progress_inputs.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(inputs=input_hashes, cohort_sha256=cohort.sha256, params=params,
                           policy=config["policy"], margin=margin, split=stage, argv=argv,
                           workers=workers,
                           tesseract=info["version"], ocr_version=ocr.OCR_VERSION,
                           git=_common.git_revision(root)), stream, indent=2)
    if stage == "val" and solo:
        # Process the known bottleneck first, without changing cohort or scoring.
        order.sort(key=lambda key: key != "photo_211c434f1e0a")

    def measure(key, rgb, regions):
        measured = evaluate_image(rgb, by_image[key], kind=images[key]["kind"], regions=regions,
                                  params=params, margin=margin, figures=figures, originals=originals)
        if solo:
            with manifest.atomic_text_writer(directory / f"{key}.json") as stream:
                json.dump(measured, stream, allow_nan=False)
        return measured

    # Detection stays serial. Images are independent, and rows keep the serial order.
    pool = ThreadPoolExecutor(workers)
    pending = []
    try:
        for index, key in enumerate(order, start=1):
            row = images[key]
            print(f"E3 {stage} {directory.name} margin={margin} {index}/{len(by_image)} {key}", flush=True)
            rgb = cohort.pixels(root, key)
            if row["kind"] == "screenshot":
                regions = [ocr.full_image_region(rgb)]
            else:
                try:
                    regions = detect(row, rgb)
                except (ValueError, RuntimeError, OSError, ImportError):
                    regions = None
            pending.append((key, pool.submit(measure, key, rgb, regions)))
        for key, future in pending:
            measured = future.result()
            rows.extend(measured)
            if solo and stage == "val" and any(r["selection_status"].endswith("_error")
                                               or r["before_readable"] is None
                                               or r["after_readable"] is None for r in measured):
                _write_csv(directory / "incomplete.csv", rows, list(rows[0]))
                raise ValueError(f"incomplete validation at {key}, see {directory}")
    finally:
        pool.shutdown(cancel_futures=True)
    conditions = {}
    for strategy in STRATEGIES:
        for mode in redaction.MODES:
            subset = [r for r in rows if r["strategy"] == strategy and r["mode"] == mode]
            conditions[f"{strategy}/{mode}"] = summarize(subset)
    metrics = {
        "experiment": "e3", "split": stage, "policy": config["policy"], "margin_px": margin,
        "backend": config["backend"], "conditions": conditions, "excluded": cohort.excluded,
        "cohort": cohort.coverage, "cohort_sha256": cohort.sha256,
        "e2_crop_pad_px": config["e2_crop_pad_px"], "line_psm": config["line_psm"],
        "ocr_timeout_s": params["timeout_s"],
        "regional_diagnostic": "B-1: positive overlap with expanded crop",
        "targets": sum(map(len, by_image.values())) + len(cohort.excluded),
        "images_by_kind": dict(Counter(images[key]["kind"] for key in by_image)),
        "normalization": NORMALIZATION_POLICY,
        "complete": all(s["complete"] for s in conditions.values()),
    }
    for key, path in paths.items():
        if _common.file_sha256(path) != input_hashes[key]:
            raise ValueError(f"{key} changed during evaluation")
    _save(directory, rows, metrics)
    _common.write_run_manifest(
        directory, experiment="e3", split=stage, argv=argv, seed=cohort.seed, inputs=paths,
        config={**config, "margin_px": margin, "ocr": params},
        extra={"cohort_sha256": cohort.sha256, "tesseract_version": info["version"], "ocr_version": ocr.OCR_VERSION,
               "complete": metrics["complete"], "normalization": NORMALIZATION_POLICY,
               "packages": _common.package_versions(["pillow-heif", "opencv-python-headless"])})
    print(f"E3 {stage}, margin={margin}, complete={metrics['complete']} -> {directory}")
    return metrics, directory


def _resolve_detector(root, manifest_path, config, *, tune):
    backend = config["backend"]
    requested = config["detector"].copy()
    weights = None
    if backend == "yolo":
        weights = (root / requested.pop("weights")).resolve()
        if not weights.is_relative_to(root):
            raise ValueError("expected repo-local YOLO weights")
    detector = selected_detector(root, manifest_path, backend, weights=weights, requested=requested,
                                 solo_v2=config["policy"] in SOLO_POLICIES.values())
    resolved = detector.params.copy()
    if weights is not None:
        resolved["weights"] = weights.relative_to(root).as_posix()
    if not tune and config["detector"] != resolved:
        raise ValueError("frozen detector settings disagree with validation")
    config["detector"] = resolved
    return detector


def _trial_order(trial):
    return trial["mean_rate"], trial["extra_area"], trial["margin"]


def _margins(config, *, tune):
    candidates = config["candidates"]
    if (not isinstance(candidates, list) or not candidates
            or any(type(m) is not int or m < 0 for m in candidates) or len(set(candidates)) != len(candidates)):
        raise ValueError("distinct nonnegative integer margins required")
    if tune:
        return candidates
    trials = config["trials"]
    if (type(config["margin_px"]) is not int or not isinstance(trials, list)
            or [trial["margin"] for trial in trials] != candidates
            or any(type(t["margin"]) is not int or type(t["mean_rate"]) not in (int, float)
                   or not 0 <= t["mean_rate"] <= 1 or type(t["extra_area"]) is not int
                   or t["extra_area"] < 0 or not isinstance(t["run"], str) or not t["run"].strip()
                   for t in trials)):
        raise ValueError("incomplete validation evidence")
    best = min(trials, key=_trial_order)
    if best["margin"] != config["margin_px"]:
        raise ValueError("margin disagrees with validation evidence")
    return [config["margin_px"]]


def _check_e2_run(paths, hashes, stage, cohort, record):
    """Match the annotated inputs even when the E2 producer reports only coverage counts."""
    source = json.loads(paths["e2_metrics"].read_text(encoding="utf-8"))
    if not isinstance(source, dict) or source.get("experiment") != "e2" or source.get("split") != stage:
        raise ValueError("split differs from the supplied E2 run")
    if "cohort_sha256" in source:
        if source["cohort_sha256"] != cohort.sha256:
            raise ValueError("target cohort differs from the supplied E2 run")
    else:
        # The team E2 run stores the exact input digests in the adjacent run manifest.
        path = paths["e2_metrics"].with_name("run_manifest.json")
        paths["e2_run_manifest"] = path
        hashes["e2_run_manifest"] = _common.file_sha256(path)
        run = json.loads(path.read_text(encoding="utf-8"))
        if (source.get("cohort") != cohort.coverage or run["experiment"] != "e2" or run["split"] != stage
                or any(run["inputs"][key]["sha256"] != hashes[key] for key in ("manifest", "split", "targets"))
                or any(run["config"][key] != source[key] for key in ("params", "line_psm", "crop_pad_px"))):
            raise ValueError("inputs or config differ from the supplied E2 run")
    if any(source.get(key) != record[key] for key in ("params", "line_psm", "crop_pad_px")):
        raise ValueError("preprocessing differs from the supplied E2 run")


def run(args, argv):
    root = args.root.resolve()
    stage = args.split
    if args.tune and stage != "val":
        raise ValueError("margin tuning requires validation")
    selected = root / args.config
    if args.tune and selected.exists():
        raise ValueError("frozen E3 config already exists")
    paths = {"manifest": root / args.manifest, "split": root / "manifests/split_v1.json",
             "targets": root / (args.targets or f"data/annotations/targets_{stage}.jsonl"),
             "ocr_config": root / ocr.SELECTED_CONFIG_PATH,
             "policy": root / args.policy if args.tune else selected}
    if args.e2_metrics:
        paths["e2_metrics"] = root / args.e2_metrics
    for path in paths.values():
        if not path.is_file():
            raise ValueError(f"missing {path}")
    input_hashes = {key: _common.file_sha256(path) for key, path in paths.items()}
    config = json.loads(paths["policy"].read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config["policy"] != SOLO_POLICIES.get(args.solo, POLICY)
            or not isinstance(config["decision"], str) or not config["decision"].strip()):
        raise ValueError("approved E3 policy and decision reference required")
    if args.solo:
        baseline = json.loads((root / "configs/e3_policy.json").read_text(encoding="utf-8"))
        baseline["detector"]["weights"] = "weights/yolo11n_solo_v2.pt"
        baseline["ocr_timeout_s"] = SOLO_TIMEOUTS[args.solo]
        for field in ("backend", "candidates", "detector", "ocr_timeout_s"):
            if baseline[field] != config[field]:
                raise ValueError(f"unexpected E3 {args.solo} setting: {field}")
        if not args.e2_metrics:
            raise ValueError("E3 follow-ups require the corresponding E2 metrics")
    if config["backend"] not in ("classical", "yolo") or not isinstance(config["detector"], dict):
        raise ValueError("invalid detector settings")
    cohort = load_cohort(root, paths, stage, checker=e2.check_cohort)
    detector = _resolve_detector(root, paths["manifest"], config, tune=args.tune)
    paths.update(detector.paths)
    if any(detector.hashes[k] != input_hashes[k] for k in ("manifest", "split")):
        raise ValueError("manifest or split changed during validation")
    input_hashes.update(detector.hashes)
    hashes = {**detector.hashes, "ocr_config": input_hashes["ocr_config"]}
    if not args.tune and (config["selected_on"] != "val" or config["frozen_inputs"] != hashes):
        raise ValueError("expected validation-selected config matching frozen inputs")
    margins = _margins(config, tune=args.tune)
    frozen_ocr = e2._read_frozen(paths["ocr_config"])
    record = e2._validate_selected(frozen_ocr, root=root, paths=paths, stage=stage, cohort=cohort)
    if args.e2_metrics:
        _check_e2_run(paths, input_hashes, stage, cohort, record)
    # E2's padding is provenance only. E3 expands each reference box by its own trial margin.
    for key, value in (("e2_crop_pad_px", record["crop_pad_px"]), ("line_psm", record["line_psm"])):
        if key in config and config[key] != value:
            raise ValueError(f"E3 {key} differs from E2 validation")
        config[key] = value
    if (not args.tune or "ocr" in config) and config.get("ocr") != record["params"]:
        raise ValueError("E3 preprocessing differs from E2 validation")
    if not args.tune and (config["validation_targets_sha256"] != record["targets_sha256"]
                          or config["validation_cohort_sha256"] != record["cohort_sha256"]):
        raise ValueError("E3 validation cohort differs from E2")
    params = ocr.resolve_config(record["params"])
    if "ocr_timeout_s" in config:
        timeout = config["ocr_timeout_s"]
        if type(timeout) is not int or not 0 < params["timeout_s"] <= timeout:
            raise ValueError("E3 OCR timeout must be a positive integer at least as long as E2's timeout")
        params["timeout_s"] = timeout
    info = ocr.readiness(params)
    if not info["ready"]:
        raise ValueError("Tesseract 5 or required language data unavailable")
    detect = None
    if any(cohort.images[key]["kind"] == "photo" for key in cohort.by_image):
        detect = _photo_detector(detector)
    trials = []
    originals = {} if args.tune else None
    for margin in margins:
        metrics, directory = _run_margin(root, paths, stage, root / args.out, cohort, config, params,
                                         margin, detect, argv, info, input_hashes, originals, args.workers)
        stats = list(metrics["conditions"].values())
        if not metrics["complete"]:
            raise ValueError(f"incomplete observations, see {directory}")
        if args.tune:
            if any(s["rate"] is None for s in stats):
                raise ValueError("unavailable validation denominator")
            trials.append({"margin": margin, "mean_rate": sum(s["rate"] for s in stats) / len(stats),
                           "extra_area": sum(s["extra_area_px"] for s in stats), "run": directory.name})
    if args.tune:
        best = min(trials, key=_trial_order)
        config.update(selected_on="val", margin_px=best["margin"], trials=trials,
                      frozen_inputs=hashes, validation_targets_sha256=input_hashes["targets"],
                      validation_cohort_sha256=cohort.sha256, ocr=record["params"])
        selected.parent.mkdir(parents=True, exist_ok=True)
        with selected.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2, allow_nan=False)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    _common.add_standard_options(parser, default_manifest=e2.DEFAULT_MANIFEST,
                                 default_config=CONFIG_PATH, default_out=Path("outputs/e3"))
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--e2-metrics", type=Path,
                        help="Verify split and input cohort against a particular E2 metrics.json")
    parser.add_argument("--tune", action="store_true")
    followup = parser.add_mutually_exclusive_group()
    for name in SOLO_POLICIES:
        followup.add_argument("--" + name.replace("_", "-"), dest="solo", action="store_const", const=name,
                              help=f"Isolated follow-up with the rebuilt weights, {SOLO_TIMEOUTS[name]} s OCR limit")
    parser.add_argument("--workers", type=int, default=1, help="Images evaluated at the same time")
    parser.add_argument("--policy", type=Path, default=Path("configs/e3_policy.json"))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.solo:
        if args.config != CONFIG_PATH or args.policy != Path("configs/e3_policy.json") or args.out != Path("outputs/e3"):
            parser.error("E3 follow-up paths are fixed and isolated")
        args.config = Path(f"configs/validation-selected/e3_{args.solo}.json")
        args.policy = Path(f"configs/e3_{args.solo}_policy.json")
        args.out = Path("outputs") / f"e3-{args.solo.replace('_', '-')}"
        if args.split == "test" and (args.root / args.out / "test").exists():
            parser.error("A test directory already exists. Inspect its evidence before proceeding.")
    try:
        return run(args, argv)
    except (ValueError, OSError, KeyError, TypeError, ImportError, RuntimeError, csv.Error) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
