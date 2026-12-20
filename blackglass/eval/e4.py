"""Evaluate clean and LSB-replacement PNG fixtures on a frozen split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from blackglass.contracts import ScoreStatus, is_flagged
from blackglass.data.manifest import MANIFEST_PATH, Row, atomic_text_writer, read_csv, read_manifest
from blackglass.eval import _common, _reference_score
from blackglass.stego.fixtures import (
    CONDITIONS, FIXTURE_COLUMNS, FIXTURE_MANIFEST, IMAGE_ERRORS, RECIPE_PATH, SPLITS,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

REAL_SCORER = "blackglass.steganalysis:score_png"
ALTERNATE_SCORER = "blackglass.steganalysis.score:score_png"
REFERENCE_SCORER = "blackglass.eval._reference_score:score_png"
DEFAULT_THRESHOLD = Path("configs/validation-selected/e4_threshold.json")
DEFAULT_OUT = Path("outputs/e4")
DECISION_RULE = "score <= threshold"
CRITERION = "balanced_accuracy"
DRY_RUN = "dry-run, not reportable"
RATES = ("lsb010", "lsb050")
SCORE_COLUMNS = (
    "fixture_id", "cover_id", "capture_group", "split", "condition", "expected_rate",
    "changed_fraction", "fixture_sha256", "verified", "score_status", "score", "threshold",
    "flagged", "actual", "correct", "reason",
)

Scores = Mapping[str, float]
Scorer = Callable[..., object]
Metrics = dict[str, Any]


@dataclass(frozen=True)
class ThresholdConfig:
    value: float
    settings: dict[str, Any]
    path: Path
    file_sha256: str

    @classmethod
    def read(cls, path: Path) -> ThresholdConfig:
        data = path.read_bytes()
        config = json.loads(data.decode("utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("threshold file must contain a JSON object")
        value = config.get("threshold")
        try:
            value = float(value) if type(value) in (float, int) else math.nan
        except OverflowError:
            value = math.nan
        if not math.isfinite(value):
            raise ValueError("threshold file must contain a finite numeric threshold")
        if config.get("selected_on") != "val":
            raise ValueError("threshold file requires selected_on == 'val'")
        if config.get("decision_rule") != DECISION_RULE:
            raise ValueError(f"threshold file requires decision_rule == {DECISION_RULE!r}")
        # schemas/e4_threshold.schema.json: criterion and scorer are required (cross-review O-3).
        if config.get("criterion") != CRITERION:
            raise ValueError(f"threshold file requires criterion == {CRITERION!r}")
        if not isinstance(config.get("scorer"), str) or not config["scorer"]:
            raise ValueError("threshold file requires a non-empty string scorer")
        fields = (
            "criterion", "scorer", "scorer_version", "validation_fixture_manifest_sha256", "created_utc",
        )
        for field in fields:
            if field in config and not isinstance(config[field], str):
                raise ValueError(f"threshold {field} must be a string")
        fixture_hash = config.get("validation_fixture_manifest_sha256")
        if fixture_hash is not None and not re.fullmatch(r"[0-9a-f]{64}", fixture_hash):
            raise ValueError("threshold validation_fixture_manifest_sha256 must be 64 lowercase hex digits")
        settings = {key: config[key] for key in ("selected_on", "decision_rule", *fields) if key in config}
        return cls(value, settings, path, hashlib.sha256(data).hexdigest())


@dataclass(frozen=True)
class SampleScore:
    status: str
    score: float | None = None
    flagged: bool | None = None
    reason: str = ""


def _actual(row: Row) -> str:
    return "clean" if row["condition"] == "clean" else "embedded"


def _comparison(clean: list[float], embedded: list[float], threshold: float | None) -> Metrics:
    n_clean, n_embedded = len(clean), len(embedded)
    auc = None
    if n_clean and n_embedded:
        from sklearn.metrics import roc_auc_score

        labels = [0] * n_clean + [1] * n_embedded
        auc = float(roc_auc_score(labels, -np.asarray(clean + embedded)))

    result: Metrics = {"n_clean": n_clean, "n_embedded": n_embedded, "roc_auc": auc}
    if threshold is None:
        return result

    fp = sum(is_flagged(score, threshold) for score in clean)
    tp = sum(is_flagged(score, threshold) for score in embedded)
    tn, fn = n_clean - fp, n_embedded - tp
    result.update(
        TN=tn, FP=fp, FN=fn, TP=tp,
        confusion_matrix={"clean": {"clean": tn, "flagged": fp}, "embedded": {"clean": fn, "flagged": tp}},
        confusion_matrix_list=[[tn, fp], [fn, tp]],
        balanced_accuracy=(tp / n_embedded + tn / n_clean) / 2 if n_clean and n_embedded else None,
        clean_false_positive_rate=fp / n_clean if n_clean else None,
        recall=tp / n_embedded if n_embedded else None,
    )
    return result


def _by_cover(rows: Sequence[Row], scores: Scores) -> dict[str, dict[str, float]]:
    covers: dict[str, dict[str, float]] = {}
    for row in rows:
        score = scores.get(row["fixture_id"])
        if score is not None:
            covers.setdefault(row["cover_id"], {})[row["condition"]] = score
    return covers


def evaluate(
    rows: Sequence[Row], scores: Scores, threshold: float | None, *,
    results: Mapping[str, SampleScore], fixture_failures: Mapping[str, str],
    missing: Sequence[tuple[str, str]] = (),
) -> Metrics:
    """Summarize a split's scored fixtures without reading or writing any files.

    ``missing`` lists expected (cover_id, condition) pairs that have no fixture row.
    """
    counts = {
        condition: dict(expected=0, verified=0, usable=0, invalid_by_reason=Counter())
        for condition in CONDITIONS
    }
    grouped: dict[str, list[float]] = {condition: [] for condition in CONDITIONS}
    fractions: dict[str, list[float]] = {condition: [] for condition in CONDITIONS}
    for row in rows:
        fixture_id, condition = row["fixture_id"], row["condition"]
        count = counts[condition]
        count["expected"] += 1
        if row["changed_fraction"]:
            fractions[condition].append(float(row["changed_fraction"]))
        if fixture_id in fixture_failures:
            count["invalid_by_reason"]["fixture_check_failed"] += 1
        else:
            count["verified"] += 1
            if fixture_id in scores:
                count["usable"] += 1
                grouped[condition].append(scores[fixture_id])
            else:
                count["invalid_by_reason"][results[fixture_id].reason] += 1
    for _, condition in missing:
        counts[condition]["expected"] += 1
        counts[condition]["invalid_by_reason"]["missing_fixture"] += 1

    covers = _by_cover(rows, scores)
    paired = {}
    for rate in RATES:
        per_cover = {
            cover_id: cover[rate] - cover["clean"] for cover_id, cover in covers.items()
            if "clean" in cover and rate in cover
        }
        deltas = list(per_cover.values())
        paired[rate] = {
            "n_pairs": len(deltas),
            "per_cover": per_cover,
            "share_dropped": sum(delta < 0 for delta in deltas) / len(deltas) if deltas else None,
            "mean_delta": mean(deltas) if deltas else None,
            "median_delta": median(deltas) if deltas else None,
        }

    usable, expected = len(scores), len(rows) + len(missing)
    return {
        "counts": counts,
        "n_covers": len({row["cover_id"] for row in rows} | {cover_id for cover_id, _ in missing}),
        "complete": usable == expected, "coverage": usable / expected if expected else None,
        "fixture_check": {
            "expected": expected, "verified": len(rows) - len(fixture_failures),
            "failed": len(fixture_failures),
            "failures": [{"fixture_id": key, "reason": reason} for key, reason in fixture_failures.items()],
            "missing": [{"cover_id": cover_id, "condition": condition} for cover_id, condition in missing],
        },
        "pooled": _comparison(grouped["clean"], grouped["lsb010"] + grouped["lsb050"], threshold),
        "per_rate": {rate: _comparison(grouped["clean"], grouped[rate], threshold) for rate in RATES},
        "paired": paired,
        "changed_fractions": {
            condition: {
                "n": len(values), "expected": CONDITIONS[condition] / 2,
                "mean": mean(values) if values else None, "median": median(values) if values else None,
                "min": min(values) if values else None, "max": max(values) if values else None,
            }
            for condition, values in fractions.items()
        },
    }


def _check_threshold(split: str, config: ThresholdConfig | None, spec: str) -> None:
    configured = config.settings.get("scorer") if config else None
    if configured is not None and configured != spec:
        message = f"threshold scorer {configured!r} does not match chosen scorer {spec!r}"
        if split == "test":
            raise ValueError(message)
        print(f"warning: {message}", file=sys.stderr)


def _load_scorer(spec: str) -> Scorer:
    module, separator, attribute = spec.partition(":")
    if not separator or not module or not attribute.isidentifier():
        raise ValueError(f"invalid scorer spec {spec!r}; expected module:function")
    scorer = getattr(importlib.import_module(module), attribute, None)
    if not callable(scorer):
        raise ValueError(f"{spec} does not name a callable scorer")
    return scorer


def _real_scorer(spec: str | None) -> tuple[Scorer, str]:
    chosen = REAL_SCORER if spec is None else spec
    try:
        try:
            return _load_scorer(chosen), chosen
        except ModuleNotFoundError as exc:
            if spec is not None or exc.name != REAL_SCORER.split(":")[0]:
                raise
            chosen = ALTERNATE_SCORER
            return _load_scorer(chosen), chosen
    except (ImportError, OSError, ValueError) as exc:
        raise ValueError(
            f"BLOCKED: Caglar's real scorer {chosen} is unavailable ({exc}). "
            "Use --scorer reference for dry-runs."
        ) from exc


def _score(scorer: Scorer, raw: bytes, threshold: float | None) -> SampleScore:
    try:
        result = scorer(raw, threshold=threshold)
    except Exception as exc:
        return SampleScore("error", reason=f"scorer_error: {exc}")
    try:
        status = ScoreStatus(result.status)
        score, flagged, reason = result.score, result.flagged, result.reason
    except (AttributeError, ValueError, TypeError):
        return SampleScore("invalid", reason="invalid_score_result")
    if not isinstance(reason, str):
        return SampleScore(status.value, reason="invalid_score_result")
    if status not in (ScoreStatus.OK, ScoreStatus.NOT_CALIBRATED):
        return SampleScore(status.value, reason=reason or status.value)
    if threshold is not None and status != ScoreStatus.OK:
        return SampleScore(status.value, reason=reason or status.value)
    if score is None:
        return SampleScore(status.value, reason="missing_score")
    if isinstance(score, (bool, np.bool_)) or not isinstance(score, Real):
        return SampleScore(status.value, reason="invalid_score")
    try:
        score = float(score)
    except OverflowError:
        return SampleScore(status.value, reason="nonfinite_score")
    if not math.isfinite(score):
        return SampleScore(status.value, reason="nonfinite_score")
    if threshold is not None:
        if not isinstance(flagged, (bool, np.bool_)) or bool(flagged) != is_flagged(score, threshold):
            return SampleScore(status.value, reason="inconsistent_flag")
        return SampleScore(status.value, score, bool(flagged), reason)
    return SampleScore(status.value, score, reason=reason)


def _distribution(axis: Axes, rows: Sequence[Row], scores: Scores, threshold: float | None) -> None:
    from matplotlib.ticker import MaxNLocator

    grouped: dict[str, list[float]] = {condition: [] for condition in CONDITIONS}
    for row in rows:
        score = scores.get(row["fixture_id"])
        if score is not None:
            grouped[row["condition"]].append(score)
    bins = np.histogram_bin_edges([score for group in grouped.values() for score in group], bins=20)
    for condition, values in grouped.items():
        axis.hist(values, bins=bins, histtype="step", linewidth=2.2, label=condition)
    if threshold is not None:
        axis.axvline(threshold, color="black", linestyle="--", label=f"Threshold ({threshold:.4g})")
    axis.set(xlabel="Imbalance score", ylabel="Fixtures per bin")
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1))


def _paired_plot(axis: Axes, rows: Sequence[Row], scores: Scores, threshold: float | None) -> None:
    for cover in _by_cover(rows, scores).values():
        axis.plot(list(CONDITIONS), [cover.get(condition, np.nan) for condition in CONDITIONS],
                  marker="o", alpha=0.45, color="tab:blue")
    if threshold is not None:
        axis.axhline(threshold, color="black", linestyle="--", label=f"Threshold ({threshold:.4g})")
        axis.legend()
    axis.set_xticks(range(len(CONDITIONS)), list(CONDITIONS))
    axis.set(ylabel="Imbalance score")


def _confusion(axis: Axes, comparison: Metrics) -> None:
    matrix = np.asarray(comparison["confusion_matrix_list"])
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
    for (row, column), count in np.ndenumerate(matrix):
        axis.text(column, row, str(count), ha="center", va="center", fontsize=20,
                  color="white" if image.norm(count) > 0.55 else "black")
    axis.set_xticks([0, 1], ["Clean", "Flagged"])
    axis.set_yticks([0, 1], ["Clean", "Embedded"])
    axis.set(xlabel="Predicted", ylabel="Actual")


def _example_histograms(figure: Figure, root: Path, rows: Sequence[Row]) -> str:
    verified: dict[str, dict[str, Path]] = {}
    for row in rows:
        if row["condition"] in ("clean", "lsb050"):
            verified.setdefault(row["cover_id"], {})[row["condition"]] = root / row["path"]
    image_id = next((key for key in sorted(verified) if len(verified[key]) == 2), None)
    if image_id is None:
        _figure_message(figure, "No cover with verified clean and lsb050 fixtures")
        return "Example RGB histograms"

    paths = verified[image_id]
    pixels: list[NDArray[np.uint8]] = []
    try:
        for condition in ("clean", "lsb050"):
            with Image.open(paths[condition]) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    raise ValueError("expected an RGB PNG")
                pixels.append(np.array(image))
    except IMAGE_ERRORS:
        _figure_message(figure, "Example PNGs could not be decoded as RGB")
        return f"Example RGB histograms · {image_id}"

    axes = figure.subplots(3, 2, sharex=True, sharey="row")
    values = np.arange(100, 141)
    even = values % 2 == 0
    for channel, channel_name in enumerate(("Red", "Green", "Blue")):
        for column, (condition, arr) in enumerate(zip(("clean", "lsb050"), pixels)):
            axis = axes[channel, column]
            counts = np.bincount(arr[:, :, channel].ravel(), minlength=256)[values]
            axis.bar(values[even], counts[even], color="tab:blue", width=0.85, label="Even")
            axis.bar(values[~even], counts[~even], color="tab:orange", width=0.85, label="Odd")
            axis.set(xticks=[100, 110, 120, 130, 140], xlim=(99.5, 140.5))
            if channel == 0:
                axis.set_title(condition)
            if column == 0:
                axis.set_ylabel(f"{channel_name} count")
            if channel == 2:
                axis.set_xlabel("Channel value")
    axes[0, 1].legend()
    return f"Example RGB histograms · {image_id}"


def _figure_message(figure: Figure, message: str) -> None:
    axis = figure.subplots()
    axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes)
    axis.set_axis_off()


def _threshold_examples(rows: Sequence[Row], scores: Scores, threshold: float) -> Metrics:
    ranked = sorted(
        ((row, score) for row in rows if (score := scores.get(row["fixture_id"])) is not None),
        key=lambda item: (abs(item[1] - threshold), item[0]["fixture_id"]),
    )
    examples = []
    for row, score in ranked:
        flagged = is_flagged(score, threshold)
        actual = _actual(row)
        examples.append({
            "fixture_id": row["fixture_id"], "cover_id": row["cover_id"],
            "condition": row["condition"], "score": score, "actual": actual, "flagged": flagged,
            "correct": flagged == (actual == "embedded"), "distance": abs(score - threshold),
        })
    return {"misclassified": [item for item in examples if not item["correct"]], "closest": examples[:4]}


def _near_threshold(
    figure: Figure, root: Path, rows: Sequence[Row], examples: Metrics, threshold: float,
) -> str:
    misclassified = examples["misclassified"]
    selected = misclassified or examples["closest"]
    title = f"{'Misclassified fixtures' if misclassified else 'Closest fixtures'} · Threshold {threshold:.4g}"
    if not selected:
        _figure_message(figure, "No scored fixtures")
        return title

    columns = min(4, len(selected))
    n_rows = math.ceil(len(selected) / columns)
    figure.set_size_inches(max(10, 3.5 * columns), 3 * n_rows + 1)
    axes = figure.subplots(n_rows, columns, squeeze=False)
    for axis in axes.flat:
        axis.set_axis_off()
    paths = {row["fixture_id"]: root / row["path"] for row in rows}
    for axis, item in zip(axes.flat, selected):
        try:
            with Image.open(paths[item["fixture_id"]]) as image:
                image.thumbnail((320, 240))
                axis.imshow(image.convert("RGB"))
        except IMAGE_ERRORS:
            axis.text(0.5, 0.5, "Image unavailable", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(
            f"{item['fixture_id']}\n{item['actual']} · score {item['score']:.4g}", fontsize=12, wrap=True,
        )
    return title


def _rate_comparison(axis: Axes, metrics: Metrics) -> None:
    comparisons = {"pooled": metrics["pooled"], **metrics["per_rate"]}
    positions = np.arange(len(comparisons))
    for offset, (key, label) in zip((-0.25, 0, 0.25), (
        ("balanced_accuracy", "Balanced accuracy"),
        ("clean_false_positive_rate", "Clean false positive rate"),
        ("recall", "Recall"),
    )):
        values = [result[key] if result[key] is not None else np.nan for result in comparisons.values()]
        axis.bar(positions + offset, values, width=0.22, label=label)
    axis.set_xticks(positions, list(comparisons))
    axis.set(ylim=(0, 1.05), ylabel="Fraction")
    axis.legend()


def _changed_fractions(axis: Axes, rows: Sequence[Row]) -> None:
    for index, condition in enumerate(CONDITIONS):
        values = [
            float(row["changed_fraction"]) for row in rows
            if row["condition"] == condition and row["changed_fraction"]
        ]
        axis.scatter([index] * len(values), values, color="tab:blue", alpha=0.45,
                     label="Observed" if index == 0 else None)
    axis.scatter(range(len(CONDITIONS)), [rate / 2 for rate in CONDITIONS.values()],
                 marker="+", s=140, color="tab:orange", label="Expected (rate / 2)")
    axis.set_xticks(range(len(CONDITIONS)), list(CONDITIONS))
    axis.set(ylabel="Changed fraction of RGB values")
    axis.legend()


def _write_figures(
    directory: Path, root: Path, split: str, rows: Sequence[Row], scores: Scores, metrics: Metrics,
    threshold: float | None,
) -> None:
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    suffix = f"{split} · {metrics['scorer']}"

    def save(figure: Figure, name: str, title: str) -> None:
        heading = f"{title}\n{suffix}"
        figure.suptitle(heading)
        path = directory / name
        FigureCanvasAgg(figure).print_figure(path, dpi=140, metadata={"Title": heading})
        figure.clear()

    directory.mkdir(parents=True, exist_ok=True)
    with rc_context({"font.size": 12, "figure.titlesize": 16}):
        figure = Figure(figsize=(10, 5.7), layout="constrained")
        _distribution(figure.subplots(), rows, scores, threshold)
        save(figure, "score_distribution.png", "Score distributions")

        figure = Figure(figsize=(10, 5.7), layout="constrained")
        _paired_plot(figure.subplots(), rows, scores, threshold)
        save(figure, "paired_scores.png", "Scores by cover")

        figure = Figure(figsize=(13, 8.5), layout="constrained")
        failed = {item["fixture_id"] for item in metrics["fixture_check"]["failures"]}
        checked = [row for row in rows if row["fixture_id"] not in failed]
        save(figure, "example_histograms.png", _example_histograms(figure, root, checked))

        figure = Figure(figsize=(10, 5.7), layout="constrained")
        _changed_fractions(figure.subplots(), rows)
        save(figure, "changed_fractions.png", "Observed changed fractions")

        if threshold is not None:
            for key, comparison in {"pooled": metrics["pooled"], **metrics["per_rate"]}.items():
                figure = Figure(figsize=(10, 6), layout="constrained")
                _confusion(figure.subplots(), comparison)
                save(figure, f"confusion_{key}.png", f"Confusion matrix · {key}")
            figure = Figure(figsize=(10, 4.5), layout="constrained")
            save(figure, "near_threshold.png", _near_threshold(figure, root, rows, metrics["near_threshold"], threshold))
            figure = Figure(figsize=(10, 5.7), layout="constrained")
            _rate_comparison(figure.subplots(), metrics)
            save(figure, "rate_comparison.png", "Classification metrics by comparison")


def _write_scores(
    path: Path, rows: Sequence[Row], results: Mapping[str, SampleScore],
    fixture_failures: Mapping[str, str], threshold: float | None,
) -> None:
    with atomic_text_writer(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        for row in rows:
            sample = results[row["fixture_id"]]
            actual = _actual(row)
            writer.writerow({
                **{column: row[column] for column in SCORE_COLUMNS[:7]},
                "fixture_sha256": row["sha256"], "verified": row["fixture_id"] not in fixture_failures,
                "score_status": sample.status, "score": sample.score, "threshold": threshold,
                "flagged": sample.flagged, "actual": actual, "reason": sample.reason,
                "correct": sample.flagged == (actual == "embedded") if sample.flagged is not None else None,
            })


def _print_summary(metrics: Metrics, directory: Path) -> None:
    def number(value: float | None) -> str:
        return f"{value:.3f}" if value is not None else "n/a"

    print(f"{metrics['split']} · {metrics['scorer']}")
    print(f"{'Comparison':<12}{'Clean':>7}{'Embedded':>10}{'ROC-AUC':>10}{'Bal. acc.':>11}{'Clean FPR':>11}{'Recall':>8}")
    for name, result in {"pooled": metrics["pooled"], **metrics["per_rate"]}.items():
        print(
            f"{name:<12}{result['n_clean']:>7}{result['n_embedded']:>10}{number(result['roc_auc']):>10}"
            f"{number(result.get('balanced_accuracy')):>11}{number(result.get('clean_false_positive_rate')):>11}"
            f"{number(result.get('recall')):>8}"
        )
    if metrics["threshold"] is None:
        print("Threshold-free evaluation")
    usable = sum(count["usable"] for count in metrics["counts"].values())
    print(f"Coverage: {usable}/{metrics['fixture_check']['expected']} usable ({metrics['coverage']:.1%})")
    print(f"Run directory: {directory}")


def _split_rows(manifest: Path, split: str) -> list[Row]:
    try:
        all_rows = read_csv(manifest, FIXTURE_COLUMNS)
    except FileNotFoundError:
        raise ValueError(f"BLOCKED: fixture manifest is missing: {manifest}") from None
    rows = sorted(
        (row for row in all_rows if row["split"] == split),
        key=lambda row: (row["cover_id"], row["condition"], row["fixture_id"]),
    )
    if not rows:
        raise ValueError(f"BLOCKED: fixture manifest {manifest} has no {split} fixtures")
    fixture_ids: set[str] = set()
    conditions: set[tuple[str, str]] = set()
    for row in rows:
        fixture_id = row["fixture_id"]
        key = (row["cover_id"], row["condition"])
        if not fixture_id or not key[0]:
            raise ValueError("fixture_id and cover_id are required")
        if key[1] not in CONDITIONS:
            raise ValueError(f"unknown fixture condition {key[1]!r} for {fixture_id}")
        if fixture_id in fixture_ids or key in conditions:
            raise ValueError(f"duplicate fixture for {key[0]} / {key[1]}: {fixture_id}")
        fixture_ids.add(fixture_id)
        conditions.add(key)
    return rows


def _dataset_covers(root: Path, split: str) -> dict[str, Row] | None:
    """Covers from the dataset manifest, to re-check fixture inheritance (cross-review O-6).

    Test runs are BLOCKED without the dataset manifest; validation runs only warn.
    """
    path = root / MANIFEST_PATH
    if not path.is_file():
        if split == "test":
            raise ValueError(f"BLOCKED: dataset manifest is missing: {path}")
        print(f"warning: {path} is missing; fixture inheritance not re-checked", file=sys.stderr)
        return None
    return {row["image_id"]: row for row in read_manifest(path)}


def _missing_fixtures(
    rows: Sequence[Row], split: str, covers: Mapping[str, Row] | None,
) -> list[tuple[str, str]]:
    """Expected (cover_id, condition) pairs without a row: every split photo needs every condition."""
    present = {(row["cover_id"], row["condition"]) for row in rows}
    expected = {cover_id for cover_id, _ in present}
    if covers is not None:
        expected.update(key for key, row in covers.items() if row["split"] == split and row["kind"] == "photo")
    return [
        (cover_id, condition) for cover_id in sorted(expected) for condition in CONDITIONS
        if (cover_id, condition) not in present
    ]


def _check_inheritance(row: Row, covers: Mapping[str, Row]) -> None:
    source = covers.get(row["cover_id"])
    if source is None or row["image_id"] != source["image_id"]:
        raise ValueError(f"cover {row['cover_id']!r} is missing from the dataset manifest")
    if row["cover_sha256"] != source["sha256"] or any(
        row[column] != source[column] for column in ("split", "capture_group")
    ):
        raise ValueError("fixture cover SHA256, split or capture group differs from the dataset manifest")


def _fixture_paths(
    root: Path, rows: Sequence[Row], covers: Mapping[str, Row] | None = None,
) -> tuple[dict[str, Path], dict[str, str]]:
    paths: dict[str, Path] = {}
    failures: dict[str, str] = {}
    for row in rows:
        fixture_id = row["fixture_id"]
        try:
            if row["verified"] != "True":
                raise ValueError(row["verify_error"] or "fixture is marked unverified")
            if covers is not None:
                _check_inheritance(row, covers)
            relative = Path(row["path"])
            path = (root / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(root):
                raise ValueError("fixture path must be relative to the dataset root")
            if not path.is_file():
                raise ValueError(f"fixture file missing: {row['path']}")
            if _common.file_sha256(path) != row["sha256"]:
                raise ValueError("PNG SHA256 mismatch")
        except (OSError, RuntimeError, ValueError) as exc:
            failures[fixture_id] = str(exc)
            print(f"fixture check failed for {fixture_id}: {exc}", file=sys.stderr)
        else:
            paths[fixture_id] = path
    return paths, failures


def run(
    root: Path, split: str, scorer_fn: Scorer, scorer_spec: str, threshold_cfg: ThresholdConfig | None,
    out: Path, *, manifest: Path = FIXTURE_MANIFEST, argv: Sequence[str] = (),
) -> Metrics:
    """Check every fixture, score the verified bytes, and write an isolated evaluation run."""
    if split not in SPLITS:
        raise ValueError(f"invalid split {split!r}")
    if split == "test" and threshold_cfg is None:
        raise ValueError("--split test requires a validation threshold file")
    _check_threshold(split, threshold_cfg, scorer_spec)
    threshold = threshold_cfg.value if threshold_cfg else None
    root = root.resolve()
    manifest = root / manifest
    rows = _split_rows(manifest, split)
    covers = _dataset_covers(root, split)
    missing = _missing_fixtures(rows, split, covers)
    for cover_id, condition in missing:
        print(f"fixture missing from {manifest.name}: {cover_id} / {condition}", file=sys.stderr)
    paths, failures = _fixture_paths(root, rows, covers)
    results = {
        fixture_id: SampleScore("fixture_check_failed", reason=reason)
        for fixture_id, reason in failures.items()
    }
    for row in rows:
        fixture_id = row["fixture_id"]
        if fixture_id not in paths:
            continue
        try:
            raw = paths[fixture_id].read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("PNG SHA256 mismatch after fixture check")
        except (OSError, ValueError) as exc:
            failures[fixture_id] = str(exc)
            results[fixture_id] = SampleScore("fixture_check_failed", reason=str(exc))
            print(f"fixture check failed for {fixture_id}: {exc}", file=sys.stderr)
        else:
            results[fixture_id] = _score(scorer_fn, raw, threshold)

    scores = {key: sample.score for key, sample in results.items() if sample.score is not None}
    metrics = evaluate(rows, scores, threshold, results=results, fixture_failures=failures, missing=missing)
    reference = scorer_spec == REFERENCE_SCORER or scorer_fn is _reference_score.score_png
    reportable = not reference and all(row["dry_run"] == "False" for row in rows)
    scorer_tag = _reference_score.SCORER_ID if reference else scorer_spec
    if not reportable and DRY_RUN not in scorer_tag:
        scorer_tag += f" ({DRY_RUN})"
    threshold_info = None
    if threshold_cfg is not None:
        threshold_info = {"value": threshold, **threshold_cfg.settings, "sha256": threshold_cfg.file_sha256}
    metrics.update(
        split=split, scorer=scorer_tag, scorer_spec=scorer_spec, reportable=reportable, threshold=threshold_info,
        near_threshold=_threshold_examples(rows, scores, threshold) if threshold is not None else None,
    )
    directory = _common.unique_run_dir(root / out, split)
    _write_figures(directory / "figures", root, split, rows, scores, metrics, threshold)
    _write_scores(directory / "per_sample.csv", rows, results, failures, threshold)
    recipe = root / RECIPE_PATH
    base_seeds = sorted({int(row["base_seed"]) for row in rows if row["base_seed"]})
    _common.write_run_manifest(
        directory, experiment="e4", split=split, argv=argv,
        seed=base_seeds[0] if len(base_seeds) == 1 else None,
        inputs={
            "fixture_manifest": manifest,
            "threshold_config": threshold_cfg.path if threshold_cfg else None,
            "recipe": recipe if recipe.is_file() else None,
        },
        config={"threshold": threshold_info, "scorer_spec": scorer_spec},
        extra={
            "scorer": scorer_tag, "reportable": reportable, "complete": metrics["complete"],
            "fixture_base_seeds": base_seeds,
            "fixture_recipe_sha256": sorted({row["recipe_sha256"] for row in rows if row["recipe_sha256"]}),
        },
    )
    with atomic_text_writer(directory / "metrics.json") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    _print_summary(metrics, directory)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    _common.add_standard_options(
        parser, default_manifest=FIXTURE_MANIFEST, default_config=DEFAULT_THRESHOLD, default_out=DEFAULT_OUT,
    )
    parser.add_argument("--threshold-file", type=Path, dest="config", default=argparse.SUPPRESS,
                        help="alias of --config")
    parser.add_argument("--scorer", choices=("real", "reference"), default="real")
    parser.add_argument("--scorer-spec", help="override the real scorer as module:function")
    args = parser.parse_args(argv)

    try:
        root = args.root.resolve()
        path = root / args.config
        try:
            config = ThresholdConfig.read(path)
        except FileNotFoundError:
            if args.split == "test":
                raise ValueError(f"--split test requires a validation threshold file: {path}") from None
            if args.config != DEFAULT_THRESHOLD:
                raise
            config = None
        if args.scorer == "reference":
            if args.scorer_spec is not None:
                raise ValueError("--scorer-spec requires --scorer real")
            scorer, spec = _reference_score.score_png, REFERENCE_SCORER
        else:
            scorer, spec = _real_scorer(args.scorer_spec)
        run(root, args.split, scorer, spec, config, args.out, manifest=args.manifest, argv=argv)
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
