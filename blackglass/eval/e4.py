"""Evaluate clean and LSB-replacement PNG fixtures on a frozen split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from blackglass.data.manifest import Row, atomic_text_writer, read_csv
from blackglass.eval import _reference_score
from blackglass.stego.fixtures import CONDITIONS, FIXTURE_COLUMNS, FIXTURE_MANIFEST, IMAGE_ERRORS, SPLITS

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

REAL_SCORER = "blackglass.steganalysis.score:score_png"
DEFAULT_THRESHOLD = Path("configs/e4_threshold.json")
DIRECTION = "lower_is_stego"
DRY_RUN = "dry-run, not reportable"
RATES = ("lsb010", "lsb050")
SCORE_COLUMNS = ("fixture_id", "image_id", "condition", "rate", "score", "prediction", "correct")
THRESHOLD_FIGURES = (
    "confusion_pooled.png", *(f"confusion_{rate}.png" for rate in RATES), "near_threshold.png",
)
PACKAGES = ("numpy", "pillow", "pandas", "matplotlib", "scikit-learn")

Scores = Mapping[str, float | None]
Scorer = Callable[[Path], float | None]
Metrics = dict[str, Any]


@dataclass(frozen=True)
class ThresholdConfig:
    value: float
    direction: str
    selected_on: str
    criterion: str
    scorer: str
    scorer_version: str | None = None
    file_sha256: str | None = None

    @classmethod
    def read(cls, path: Path) -> ThresholdConfig:
        data = path.read_bytes()
        config = json.loads(data.decode("utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("threshold file must contain a JSON object")
        value = config.get("threshold")
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("threshold file must contain a finite numeric threshold")
        fields = ("direction", "selected_on", "criterion", "scorer")
        for field in fields:
            if not isinstance(config.get(field), str) or not config[field].strip():
                raise ValueError(f"threshold file must contain a nonempty {field!r} string")
        version = config.get("scorer_version")
        if version is not None and not isinstance(version, str):
            raise ValueError("threshold scorer_version must be a string")
        return cls(
            value=float(value), direction=config["direction"], selected_on=config["selected_on"],
            criterion=config["criterion"], scorer=config["scorer"], scorer_version=version,
            file_sha256=hashlib.sha256(data).hexdigest(),
        )


def _prediction(score: float, threshold: float) -> str:
    return "stego" if score < threshold else "clean"


def _actual(row: Row) -> str:
    return "clean" if row["condition"] == "clean" else "stego"


def _comparison(clean: list[float], stego: list[float], threshold: float | None) -> Metrics:
    n_clean, n_stego = len(clean), len(stego)
    auc = None
    if n_clean and n_stego:
        from sklearn.metrics import roc_auc_score

        labels = [0] * n_clean + [1] * n_stego
        auc = float(roc_auc_score(labels, -np.asarray(clean + stego)))

    result: Metrics = {"n_clean": n_clean, "n_stego": n_stego, "roc_auc": auc}
    if threshold is None:
        return result

    fp = sum(_prediction(score, threshold) == "stego" for score in clean)
    tp = sum(_prediction(score, threshold) == "stego" for score in stego)
    tn, fn = n_clean - fp, n_stego - tp
    result.update(
        TN=tn, FP=fp, FN=fn, TP=tp,
        balanced_accuracy=(tp / n_stego + tn / n_clean) / 2 if n_clean and n_stego else None,
        clean_false_positive_rate=fp / n_clean if n_clean else None,
        recall=tp / n_stego if n_stego else None,
    )
    return result


def _by_cover(rows: Sequence[Row], scores: Scores) -> dict[str, dict[str, float]]:
    covers: dict[str, dict[str, float]] = {}
    for row in rows:
        score = scores.get(row["fixture_id"])
        if row["verified"] == "True" and score is not None:
            covers.setdefault(row["image_id"], {})[row["condition"]] = score
    return covers


def evaluate(rows: Sequence[Row], scores: Scores, threshold: float | None) -> Metrics:
    """Summarize a split's scored fixtures without reading or writing any files."""
    counts = {condition: dict(scored=0, unavailable=0, unverified=0) for condition in CONDITIONS}
    grouped: dict[str, list[float]] = {condition: [] for condition in CONDITIONS}
    unverified = []
    for row in rows:
        fixture_id, condition = row["fixture_id"], row["condition"]
        score = scores.get(fixture_id)
        if row["verified"] != "True":
            counts[condition]["unverified"] += 1
            unverified.append({"fixture_id": fixture_id, "verify_error": row["verify_error"]})
        elif score is None:
            counts[condition]["unavailable"] += 1
        else:
            counts[condition]["scored"] += 1
            grouped[condition].append(score)

    covers = _by_cover(rows, scores)
    paired = {}
    for rate in RATES:
        deltas = [
            cover[rate] - cover["clean"] for cover in covers.values() if "clean" in cover and rate in cover
        ]
        paired[rate] = {
            "n_pairs": len(deltas),
            "share_dropped": sum(delta < 0 for delta in deltas) / len(deltas) if deltas else None,
            "mean_delta": mean(deltas) if deltas else None,
            "median_delta": median(deltas) if deltas else None,
        }

    return {
        "counts": counts, "unverified": unverified, "n_covers": len({row["image_id"] for row in rows}),
        "pooled": _comparison(grouped["clean"], grouped["lsb010"] + grouped["lsb050"], threshold),
        "per_rate": {rate: _comparison(grouped["clean"], grouped[rate], threshold) for rate in RATES},
        "paired": paired,
    }


def _matches_scorer(config: ThresholdConfig, scorer_id: str) -> bool:
    return config.scorer == scorer_id or (
        scorer_id == _reference_score.SCORER_ID and config.scorer == "reference"
    )


def _check_threshold(split: str, config: ThresholdConfig | None, scorer_id: str) -> None:
    if split == "test" and (config is None or config.selected_on != "val"):
        raise ValueError("--split test requires a threshold file with selected_on == 'val'")
    if config is None:
        return
    if config.direction != DIRECTION:
        raise ValueError(f"unsupported threshold direction {config.direction!r}; expected {DIRECTION!r}")
    if not _matches_scorer(config, scorer_id):
        message = f"threshold scorer {config.scorer!r} does not match chosen scorer {scorer_id!r}"
        print(f"warning: {message}", file=sys.stderr)
        if split == "test":
            raise ValueError(message)


def _real_scorer() -> Scorer:
    try:
        from blackglass.steganalysis.score import score_png
    except ImportError as exc:
        raise ValueError(
            f"real scorer {REAL_SCORER} is unavailable ({exc}). Use --scorer reference for dry-runs."
        ) from exc
    return score_png


def _git_commit(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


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
    matrix = np.array([[comparison["TN"], comparison["FP"]], [comparison["FN"], comparison["TP"]]])
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
    for (row, column), count in np.ndenumerate(matrix):
        axis.text(column, row, str(count), ha="center", va="center", fontsize=20,
                  color="white" if image.norm(count) > 0.55 else "black")
    axis.set_xticks([0, 1], ["Clean", "Stego"])
    axis.set_yticks([0, 1], ["Clean", "Stego"])
    axis.set(xlabel="Predicted class", ylabel="Actual class")


def _example_histograms(figure: Figure, root: Path, rows: Sequence[Row]) -> str:
    verified: dict[str, dict[str, Path]] = {}
    for row in rows:
        if row["verified"] == "True" and row["condition"] in ("clean", "lsb050"):
            verified.setdefault(row["image_id"], {})[row["condition"]] = root / row["path"]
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


def _near_threshold(
    figure: Figure, root: Path, rows: Sequence[Row], scores: Scores, threshold: float,
) -> str:
    ranked = sorted(
        ((row, score) for row in rows if (score := scores.get(row["fixture_id"])) is not None),
        key=lambda item: (abs(item[1] - threshold), item[0]["fixture_id"]),
    )
    misclassified = [(row, score) for row, score in ranked if _prediction(score, threshold) != _actual(row)]
    selected = misclassified or ranked[:4]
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
    for axis, (row, score) in zip(axes.flat, selected):
        try:
            with Image.open(root / row["path"]) as image:
                image.thumbnail((320, 240))
                axis.imshow(image.convert("RGB"))
        except IMAGE_ERRORS:
            axis.text(0.5, 0.5, "Image unavailable", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(f"{row['fixture_id']}\n{row['condition']} · score {score:.4g}", fontsize=12, wrap=True)
    return title


def _write_figures(
    directory: Path, root: Path, split: str, rows: Sequence[Row], scores: Scores, metrics: Metrics,
    threshold: float | None,
) -> list[Path]:
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    paths: list[Path] = []
    suffix = f"{split} · {metrics['scorer']}"
    if not metrics["reportable"]:
        suffix += "\nDRY-RUN – not reportable"

    def save(figure: Figure, name: str, title: str) -> None:
        heading = f"{title}\n{suffix}"
        figure.suptitle(heading)
        path = directory / name
        FigureCanvasAgg(figure).print_figure(path, dpi=140, metadata={"Title": heading})
        paths.append(path)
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
        save(figure, "example_histograms.png", _example_histograms(figure, root, rows))

        if threshold is not None:
            for key, comparison in {"pooled": metrics["pooled"], **metrics["per_rate"]}.items():
                figure = Figure(figsize=(10, 6), layout="constrained")
                _confusion(figure.subplots(), comparison)
                save(figure, f"confusion_{key}.png", f"Confusion matrix · {key}")
            figure = Figure(figsize=(10, 4.5), layout="constrained")
            save(figure, "near_threshold.png", _near_threshold(figure, root, rows, scores, threshold))
        else:
            for name in THRESHOLD_FIGURES:
                (directory / name).unlink(missing_ok=True)
    return paths


def _write_scores(path: Path, rows: Sequence[Row], scores: Scores, threshold: float | None) -> None:
    with atomic_text_writer(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        for row in rows:
            score = scores.get(row["fixture_id"])
            prediction = _prediction(score, threshold) if score is not None and threshold is not None else None
            writer.writerow({
                **{column: row[column] for column in SCORE_COLUMNS[:4]},
                "score": score, "prediction": prediction,
                "correct": prediction == _actual(row) if prediction is not None else None,
            })


def _print_summary(metrics: Metrics, paths: Sequence[Path]) -> None:
    def number(value: float | None) -> str:
        return f"{value:.3f}" if value is not None else "n/a"

    print(f"{metrics['split']} · {metrics['scorer']}")
    print(f"{'Comparison':<12}{'Clean':>7}{'Stego':>7}{'ROC-AUC':>10}{'Bal. acc.':>11}{'Clean FPR':>11}{'Recall':>8}")
    for name, result in {"pooled": metrics["pooled"], **metrics["per_rate"]}.items():
        print(
            f"{name:<12}{result['n_clean']:>7}{result['n_stego']:>7}{number(result['roc_auc']):>10}"
            f"{number(result.get('balanced_accuracy')):>11}{number(result.get('clean_false_positive_rate')):>11}"
            f"{number(result.get('recall')):>8}"
        )
    if metrics["threshold"] is None:
        print("Threshold-free evaluation")
    print("Wrote")
    for path in paths:
        print(f"  {path}")


def run(
    root: Path, split: str, scorer_fn: Scorer | None, scorer_id: str, threshold_cfg: ThresholdConfig | None,
    out: Path,
) -> Metrics:
    """Read and score a split, then write its metrics, CSV, and figures."""
    if split not in SPLITS:
        raise ValueError(f"invalid split {split!r}")
    _check_threshold(split, threshold_cfg, scorer_id)
    if scorer_fn is None:
        scorer_fn = _real_scorer()
    threshold = threshold_cfg.value if threshold_cfg else None

    manifest = root / FIXTURE_MANIFEST
    rows = [row for row in read_csv(manifest, FIXTURE_COLUMNS) if row["split"] == split]
    with manifest.open("rb") as stream:
        manifest_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    scores: dict[str, float | None] = {}
    fixture_ids: set[str] = set()
    cover_conditions: set[tuple[str, str]] = set()
    for row in rows:
        fixture_id = row["fixture_id"]
        key = (row["image_id"], row["condition"])
        if key[1] not in CONDITIONS:
            raise ValueError(f"unknown fixture condition {key[1]!r} for {fixture_id}")
        if fixture_id in fixture_ids or key in cover_conditions:
            raise ValueError(f"duplicate fixture for {key[0]} / {key[1]}: {fixture_id}")
        fixture_ids.add(fixture_id)
        cover_conditions.add(key)
        if row["verified"] == "True":
            score = scorer_fn(root / row["path"])
            if score is not None and not math.isfinite(score):
                raise ValueError(f"scorer returned a nonfinite score for {fixture_id}")
            scores[fixture_id] = None if score is None else float(score)

    metrics = evaluate(rows, scores, threshold)
    for row in metrics["unverified"]:
        print(f"unverified {row['fixture_id']}: {row['verify_error']}", file=sys.stderr)
    reportable = scorer_id != _reference_score.SCORER_ID and not any(
        row["verified"] == "True" and row["dry_run"] == "True" for row in rows
    )
    scorer_version = None
    if threshold_cfg and _matches_scorer(threshold_cfg, scorer_id):
        scorer_version = threshold_cfg.scorer_version
    scorer_tag = scorer_id
    if scorer_version and scorer_id == REAL_SCORER:
        scorer_tag += f" (version {scorer_version})"
    if not reportable and DRY_RUN not in scorer_tag:
        scorer_tag += f" ({DRY_RUN})"

    threshold_hash = threshold_cfg.file_sha256 if threshold_cfg else None
    metrics.update(
        split=split, scorer=scorer_tag, reportable=reportable,
        threshold={
            "value": threshold, "direction": threshold_cfg.direction, "selected_on": threshold_cfg.selected_on,
            "criterion": threshold_cfg.criterion, "sha256": threshold_hash,
        } if threshold_cfg else None,
        provenance={
            "scorer_id": scorer_id, "scorer_version": scorer_version, "threshold_file_sha256": threshold_hash,
            "fixture_manifest_sha256": manifest_hash, "git_commit": _git_commit(root),
            "python_version": platform.python_version(),
            "package_versions": {name: metadata.version(name) for name in PACKAGES},
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
    )

    directory = root / out / split
    metrics_path, scores_path = directory / "metrics.json", directory / "per_image_scores.csv"
    figures = _write_figures(directory / "figures", root, split, rows, scores, metrics, threshold)
    _write_scores(scores_path, rows, scores, threshold)
    with atomic_text_writer(metrics_path) as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    _print_summary(metrics, [metrics_path, scores_path, *figures])
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--scorer", choices=("real", "reference"), default="real")
    parser.add_argument("--threshold-file", type=Path, help=f"default: {DEFAULT_THRESHOLD.as_posix()}")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("results/e4"))
    args = parser.parse_args(argv)

    try:
        root = args.root.resolve()
        path = root / (args.threshold_file or DEFAULT_THRESHOLD)
        try:
            config = ThresholdConfig.read(path)
        except FileNotFoundError:
            if args.split == "test":
                raise ValueError(f"--split test requires a validation threshold file: {path}") from None
            if args.threshold_file is not None:
                raise
            config = None
        reference = args.scorer == "reference"
        run(
            root, args.split, _reference_score.score_png if reference else None,
            _reference_score.SCORER_ID if reference else REAL_SCORER, config, args.out,
        )
    except (OSError, ValueError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
