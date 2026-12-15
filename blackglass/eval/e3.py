"""E3 paired redaction experiment. Configuration and margin selection use validation only."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from blackglass import ocr, redaction
from blackglass.contracts import OCRStatus, Selection
from blackglass.data import manifest, split
from blackglass.eval import _common, e2
from blackglass.text_metrics import NORMALIZATION_POLICY, tokens

POLICY = "bg-c1-e3/1"
CONFIG_PATH = Path("configs/validation-selected/e3.json")
STRATEGIES = ("annotated", "pipeline")


def _readings(image, targets, boxes, mode, params):
    full = redaction.read_area(image, mode, params)
    full_text = redaction.text_of(full)
    readings = {}
    for target, box in zip(targets, boxes, strict=True):
        x1, y1, x2, y2 = box
        line = redaction.read_area(image[y1:y2, x1:x2], mode, params, line=True)
        readings[target.target_id] = redaction.evidence(
            target.reference, redaction.text_of(line), full_text)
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


def evaluate_image(image, targets, *, kind, regions, params, margin, figures=None):
    """Keep pipeline choices independent of annotations. One row per target and condition."""
    size = image.shape[1], image.shape[0]
    boxes = [redaction.expand_box(t.box, size, margin) for t in targets]
    manual = [Selection("line", t.target_id, t.box) for t in targets]
    token_counts = Counter(word for target in targets for word in tokens(target.reference))
    rows = []
    for mode in redaction.MODES:
        choices, state = _pipeline(image, regions, mode, params)
        before, original_ocr = _readings(image, targets, boxes, mode, params)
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
                    row[f"{phase}_collision"] = values["repeated"] or any(
                        token_counts[word] > 1 for word in values["matched_tokens"])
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
        "selected": sum(r["selection_count"] for r in images.values()),
        "area_px": sum(r["area_px"] for r in images.values()),
        "extra_area_px": sum(r["extra_area_px"] for r in images.values()),
    }


def _cohort(root, paths, stage):
    frozen = split._read_frozen(paths["split"], "v1")
    with paths["manifest"].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(manifest.MANIFEST_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("missing manifest columns")
        rows = list(reader)
    issues = split.check_leakage(rows)
    if issues:
        raise ValueError(issues[0])
    images = {}
    for row in rows:
        key = row["image_id"]
        if key in images or row["schema_version"] != manifest.SCHEMA_VERSION:
            raise ValueError("duplicate image ID or incompatible manifest")
        if not re.fullmatch("[0-9a-f]{64}", row["sha256"]) or key != f"{row['kind']}_{row['sha256'][:12]}":
            raise ValueError("invalid content-derived image ID")
        if (not row["licence"].strip() or row["source"] not in ("team-own", "generated", "supplementary")
                or row["format"] not in ("JPEG", "PNG", "HEIF") or row["path"] != row["relative_path"]
                or row["member"] != row["owner"] or Path(row["relative_path"]).is_absolute()
                or ".." in Path(row["relative_path"]).parts):
            raise ValueError("invalid provenance, format or manifest aliases")
        if frozen.groups.get(row["capture_group"]) != row["split"]:
            raise ValueError("manifest disagrees with frozen split")
        if row["template_id"] and row["capture_group"] != row["template_id"]:
            raise ValueError("template and capture group disagree")
        if row["orientation_policy"] != manifest.ORIENTATION_POLICY or row["kind"] not in ("photo", "screenshot"):
            raise ValueError("unsupported image policy")
        images[key] = row
    with paths["targets"].open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            if (not isinstance(item, dict) or "region_id" not in item
                    or not isinstance(item["reference_text"], str)
                    or not isinstance(item["target_id"], str)
                    or not isinstance(item["image_id"], str)
                    or not isinstance(item["region_id"], (str, type(None)))):
                raise ValueError("invalid target-line record")
    targets = e2.read_targets(paths["targets"])
    by_image = defaultdict(list)
    excluded = []
    for target in targets:
        row = images.get(target.image_id)
        if not row or row["split"] != stage:
            raise ValueError("target is outside the requested split")
        width, height = int(row["width"]), int(row["height"])
        if (not target.target_id.strip() or any(type(v) is not int for v in target.box)
                or target.box[2] > width or target.box[3] > height):
            raise ValueError("invalid target ID or geometry")
        if target.status == "illegible":
            if target.reference:
                raise ValueError("illegible reference must be empty")
            excluded.append({"image_id": target.image_id, "target_id": target.target_id,
                             "reason": "illegible"})
        else:
            by_image[target.image_id].append(target)
    if not by_image:
        raise ValueError("no verified target lines")
    required = {key for key, row in images.items()
                if row["kind"] == "photo" and row["split"] == stage}
    if required.difference(by_image, (item["image_id"] for item in excluded)):
        raise ValueError("missing target records for split photos")
    for key in by_image:
        row = images[key]
        photo = (root / row["relative_path"]).resolve()
        if not photo.is_relative_to(root) or _common.file_sha256(photo) != row["sha256"]:
            raise ValueError("image path or SHA-256 mismatch")
    return images, by_image, excluded, frozen.seed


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


def _run_margin(root, paths, stage, out, cohort, config, params, margin, detect, argv, info):
    images, by_image, excluded, seed = cohort
    directory = _common.unique_run_dir(out, stage)
    figures = directory / "figures"
    figures.mkdir()
    rows = []
    for key, targets in by_image.items():
        row = images[key]
        rgb = e2.load_canonical_rgb(root / row["relative_path"])
        if rgb.shape[:2] != (int(row["height"]), int(row["width"])):
            raise ValueError("decoded dimensions disagree with manifest")
        if row["kind"] == "screenshot":
            regions = [ocr.full_image_region(rgb)]
        else:
            try:
                regions = detect(rgb.copy(), backend=config["backend"], config=config["detector"])
            except (ValueError, RuntimeError, OSError, ImportError):
                regions = None
        rows.extend(evaluate_image(rgb, targets, kind=row["kind"], regions=regions,
                                   params=params, margin=margin, figures=figures))
    conditions = {}
    for strategy in STRATEGIES:
        for mode in redaction.MODES:
            subset = [r for r in rows if r["strategy"] == strategy and r["mode"] == mode]
            conditions[f"{strategy}/{mode}"] = summarize(subset)
    metrics = {
        "experiment": "e3", "split": stage, "policy": POLICY, "margin_px": margin,
        "backend": config["backend"], "conditions": conditions, "excluded": excluded,
        "targets": sum(map(len, by_image.values())) + len(excluded),
        "images_by_kind": dict(Counter(images[key]["kind"] for key in by_image)),
        "normalization": NORMALIZATION_POLICY,
        "complete": all(s["complete"] for s in conditions.values()),
    }
    _save(directory, rows, metrics)
    _common.write_run_manifest(
        directory, experiment="e3", split=stage, argv=argv, seed=seed, inputs=paths,
        config={**config, "margin_px": margin, "ocr": params},
        extra={"tesseract_version": info["version"], "ocr_version": ocr.OCR_VERSION,
               "complete": metrics["complete"], "normalization": NORMALIZATION_POLICY,
               "packages": _common.package_versions(["pillow-heif", "opencv-python-headless"])})
    print(f"E3 {stage}, margin={margin}, complete={metrics['complete']} -> {directory}")
    return metrics, directory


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
    for path in paths.values():
        if not path.is_file():
            raise ValueError(f"missing {path}")
    config = json.loads(paths["policy"].read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config["policy"] != POLICY
            or not isinstance(config["decision"], str) or not config["decision"].strip()):
        raise ValueError("approved E3 policy and decision reference required")
    backend = config["backend"]
    if backend not in ("classical", "yolo") or not isinstance(config["detector"], dict):
        raise ValueError("invalid detector settings")
    if backend == "yolo":
        paths["weights"] = root / config["detector"]["weights"]
        config["detector"]["weights"] = str(paths["weights"])
    hashes = {key: _common.file_sha256(path) for key, path in paths.items()
              if key not in ("targets", "policy")}
    if not args.tune and (config["selected_on"] != "val" or config["frozen_inputs"] != hashes):
        raise ValueError("expected validation-selected config matching frozen inputs")
    margins = config["candidates"] if args.tune else [config["margin_px"]]
    if (not isinstance(margins, list) or not margins
            or any(type(m) is not int or m < 0 for m in margins) or len(set(margins)) != len(margins)):
        raise ValueError("distinct nonnegative integer margins required")
    if not args.tune:
        trials = config["trials"]
        if not trials or [trial["margin"] for trial in trials] != config["candidates"]:
            raise ValueError("incomplete validation evidence")
        best = min(trials, key=lambda t: (t["mean_rate"], t["extra_area"], t["margin"]))
        if best["margin"] != config["margin_px"]:
            raise ValueError("margin disagrees with validation evidence")
        if stage == "val" and config["validation_targets_sha256"] != _common.file_sha256(paths["targets"]):
            raise ValueError("validation targets changed after tuning")
    cohort = _cohort(root, paths, stage)
    params = e2._read_selected(paths["ocr_config"])
    info = ocr.readiness(params)
    if not info["ready"]:
        raise ValueError("Tesseract 5 or required language data unavailable")
    detect = None
    if any(cohort[0][key]["kind"] == "photo" for key in cohort[1]):
        detect = importlib.import_module(f"blackglass.detection.{backend}").detect
    trials = []
    for margin in margins:
        metrics, directory = _run_margin(root, paths, stage, root / args.out, cohort, config, params,
                                         margin, detect, argv, info)
        stats = list(metrics["conditions"].values())
        if not metrics["complete"]:
            raise ValueError(f"incomplete observations, see {directory}")
        if args.tune:
            if any(s["rate"] is None for s in stats):
                raise ValueError("unavailable validation denominator")
            trials.append({"margin": margin, "mean_rate": sum(s["rate"] for s in stats) / len(stats),
                           "extra_area": sum(s["extra_area_px"] for s in stats), "run": directory.name})
    if args.tune:
        best = min(trials, key=lambda t: (t["mean_rate"], t["extra_area"], t["margin"]))
        config.update(selected_on="val", margin_px=best["margin"], trials=trials,
                      frozen_inputs=hashes, validation_targets_sha256=_common.file_sha256(paths["targets"]))
        if backend == "yolo":
            config["detector"]["weights"] = str(paths["weights"].relative_to(root))
        selected.parent.mkdir(parents=True, exist_ok=True)
        with selected.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2, allow_nan=False)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    _common.add_standard_options(parser, default_manifest=e2.DEFAULT_MANIFEST,
                                 default_config=CONFIG_PATH, default_out=Path("outputs/e3"))
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--policy", type=Path, default=Path("configs/e3_policy.json"))
    args = parser.parse_args(argv)
    try:
        return run(args, argv)
    except (ValueError, OSError, KeyError, TypeError, ImportError, RuntimeError, csv.Error) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
