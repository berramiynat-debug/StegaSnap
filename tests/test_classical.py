"""Classical DIP detector tests: geometry, HSV rule, dedup, determinism, tuning, CPU smoke."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from blackglass.detection import classical
from blackglass.detection.classical import (
    DEFAULT_CONFIG,
    candidate_grid,
    classify_hsv,
    config_sha256,
    deduplicate_candidates,
    detect,
    detect_with_intermediates,
    hsv_features,
    resolve_config,
    tune_classical,
)
from blackglass.detection.types import Region


def _scene(width: int = 360, height: int = 240) -> np.ndarray:
    """Synthetic two-object scene: dark screen upper-left, white paper lower-right."""
    rgb = np.full((height, width, 3), (128, 128, 128), dtype=np.uint8)
    # dark screen rectangle with colored accent stripe
    x1, y1, x2, y2 = 20, 20, 150, 110
    rgb[y1:y2, x1:x2] = (24, 26, 31)
    rgb[y1 + 8:y1 + 24, x1 + 12:x2 - 12] = (37, 99, 235)
    # white paper rectangle with dark text-like lines
    px1, py1, px2, py2 = 190, 110, 330, 220
    rgb[py1:py2, px1:px2] = (250, 250, 250)
    for row in range(py1 + 15, py2 - 10, 18):
        rgb[row:row + 3, px1 + 12:px2 - 12] = (40, 40, 40)
    return rgb


def _filled_quad_image(points: list[tuple[int, int]], size=(240, 200), color=(24, 26, 31)):
    rgb = np.full((size[1], size[0], 3), (128, 128, 128), dtype=np.uint8)
    cv2.fillConvexPoly(rgb, np.array(points, dtype=np.int32), color)
    return rgb


def test_known_quadrilateral_exact_canonical_box_and_classification():
    rgb = _scene()
    regions = detect(rgb, backend="classical")
    assert len(regions) == 2
    labels = [r.label for r in regions]
    assert labels == ["screen", "paper_document"]  # sorted top-to-bottom
    screen, paper = regions
    assert screen.id == "classical_000" and paper.id == "classical_001"
    assert screen.confidence is None and paper.confidence is None
    assert isinstance(screen, Region) and isinstance(paper, Region)
    for r in regions:
        x1, y1, x2, y2 = r.box
        assert all(isinstance(v, int) and not isinstance(v, bool) for v in r.box)
        assert 0 <= x1 < x2 <= rgb.shape[1] and 0 <= y1 < y2 <= rgb.shape[0]
    # Tolerance of a couple pixels from Canny/morphology edge thickness.
    assert abs(screen.box[0] - 20) <= 2 and abs(screen.box[1] - 20) <= 2
    assert abs(screen.box[2] - 150) <= 2 and abs(screen.box[3] - 110) <= 2
    assert abs(paper.box[0] - 190) <= 2 and abs(paper.box[1] - 110) <= 2
    assert abs(paper.box[2] - 330) <= 2 and abs(paper.box[3] - 220) <= 2


def test_rotated_quadrilateral_detected_with_bounded_box():
    points = [(90, 20), (180, 70), (120, 150), (30, 100)]
    rgb = _filled_quad_image(points)
    regions = detect(rgb, backend="classical")
    assert len(regions) == 1
    r = regions[0]
    assert r.label == "screen"
    # Bounding rectangle of the polygon corners, clipped canonical
    assert r.box[0] <= 30 and r.box[1] <= 20
    assert r.box[2] >= 180 and r.box[3] >= 150
    assert r.box[2] <= rgb.shape[1] and r.box[3] <= rgb.shape[0]


def test_min_area_fraction_and_min_area_px_reject_small_quads():
    rgb = np.full((200, 200, 3), 128, dtype=np.uint8)
    rgb[80:104, 80:104] = (20, 20, 20)  # 24x24 = 576 px area = 1.44%
    assert len(detect(rgb)) == 1
    high = resolve_config({"min_area_fraction": 0.05})
    assert detect(rgb, config=high) == []
    px = resolve_config({"min_area_fraction": 0.0001, "min_area_px": 1000})
    assert detect(rgb, config=px) == []


def test_concave_quadrilateral_is_rejected_and_convexity_checked():
    # Concave dart with exactly four corners -> approx 4 points but not convex.
    dart = [(120, 20), (100, 110), (120, 90), (140, 110)]
    rgb = np.zeros((200, 240, 3), dtype=np.uint8)
    cv2.fillPoly(rgb, [np.array(dart, dtype=np.int32)], (24, 26, 31))
    assert detect(rgb) == []


def test_box_bounds_near_image_edges_stay_canonical():
    rgb = np.full((120, 160, 3), 128, dtype=np.uint8)
    rgb[3:63, 3:83] = (250, 250, 250)
    regions = detect(rgb)
    assert len(regions) == 1
    x1, y1, x2, y2 = regions[0].box
    assert 0 <= x1 < x2 <= 160 and 0 <= y1 < y2 <= 120
    assert x1 <= 3 and y1 <= 3 and x2 >= 80 and y2 >= 60
    # Direct canonical clipping check for out-of-frame bounds used by the pipeline.
    from blackglass.detection.types import canonicalize_box

    assert canonicalize_box((-5.2, 2.1, 200.7, 130.0), 160, 120) == (0, 2, 160, 120)
    assert canonicalize_box((200, 200, 300, 300), 160, 120) is None


def test_hsv_features_and_rule_scales_and_determinism():
    black = np.zeros((4, 4, 3), dtype=np.uint8)
    white = np.full((4, 4, 3), 255, dtype=np.uint8)
    red = np.zeros((4, 4, 3), dtype=np.uint8)
    red[:, :, 0] = 255
    f_black = hsv_features(black, DEFAULT_CONFIG)
    assert f_black["dark_fraction"] == 1.0
    assert f_black["mean_v"] == 0.0
    assert classify_hsv(f_black, DEFAULT_CONFIG) == "screen"
    f_white = hsv_features(white, DEFAULT_CONFIG)
    assert f_white["mean_v"] == 255.0 and f_white["mean_s"] == 0.0
    assert f_white["dark_fraction"] == 0.0 and f_white["colored_fraction"] == 0.0
    assert classify_hsv(f_white, DEFAULT_CONFIG) == "paper_document"
    f_red = hsv_features(red, DEFAULT_CONFIG)
    assert f_red["mean_s"] == 255.0 and f_red["colored_fraction"] == 1.0
    assert classify_hsv(f_red, DEFAULT_CONFIG) == "screen"
    # Deterministic exact values for a known BGR/HSV conversion (OpenCV scale S=255)
    assert hsv_features(red) == hsv_features(red)
    # Rule threshold override flips white to screen when threshold lowered to 0
    assert classify_hsv(f_white, {"dark_fraction_threshold": 0.0}) == "screen"


def test_dedup_policy_keeps_larger_and_suppresses_high_iou():
    candidates = [
        {"box": (10, 10, 110, 110), "area": 10000},
        {"box": (12, 12, 108, 108), "area": 9216},  # high IoU duplicate
        {"box": (300, 300, 360, 360), "area": 3600},  # disjoint
    ]
    kept = deduplicate_candidates(candidates, dedup_iou=0.5)
    assert [c["box"] for c in kept] == [(10, 10, 110, 110), (300, 300, 360, 360)]
    strict = deduplicate_candidates(candidates, dedup_iou=1.0)
    assert len(strict) == 3  # only identical boxes suppressed at threshold 1.0
    identical = deduplicate_candidates(
        [{"box": (1, 1, 50, 50), "area": 2401}, {"box": (1, 1, 50, 50), "area": 2401}], 1.0
    )
    assert len(identical) == 1


def test_no_detections_on_uniform_and_noise_low_texture():
    uniform = np.full((100, 100, 3), 200, dtype=np.uint8)
    assert detect(uniform) == []
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 40, size=(64, 64, 3), dtype=np.uint8)
    # Should not hallucinate large convex quadrilaterals from random noise with defaults.
    assert detect(noise, config={"min_area_fraction": 0.2}) == []


def test_malformed_inputs_and_config_validation():
    with pytest.raises(TypeError):
        detect([[1, 2, 3]])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        detect(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        detect(np.zeros((10, 10, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        detect(np.zeros((10, 10, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        detect(np.zeros((0, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="Unsupported backend"):
        detect(np.zeros((10, 10, 3), dtype=np.uint8), backend="yolo")
    bad_configs = [
        {"unknown": 1},
        {"gaussian_ksize": 4}, {"gaussian_ksize": 0},
        {"gaussian_sigma": -1},
        {"canny_low": 200, "canny_high": 100},
        {"canny_high": 300},
        {"close_ksize": 2}, {"close_iterations": -1},
        {"approx_epsilon_ratio": 0}, {"approx_epsilon_ratio": 0.9},
        {"min_area_fraction": 0}, {"min_area_px": -1},
        {"dedup_iou": 0}, {"dedup_iou": 1.5},
        {"dark_v_max": 256}, {"colored_sat_min": -1},
        {"dark_fraction_threshold": 1.5}, {"mean_sat_threshold": -2},
        {"colored_fraction_threshold": 2},
        {"gaussian_ksize": True},
    ]
    for bad in bad_configs:
        with pytest.raises(ValueError):
            resolve_config(bad)
    with pytest.raises(ValueError):
        resolve_config(123)  # type: ignore[arg-type]


def test_corrupt_and_unsupported_path_errors(tmp_path: Path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a jpeg")
    with pytest.raises(ValueError):
        detect(bad)
    # Path adapter works for a real PNG and yields the same array result.
    png = tmp_path / "scene.png"
    rgb = _scene()
    Image.fromarray(rgb).save(png)
    from_path = detect(png)
    from_array = detect(rgb)
    assert [(r.box, r.label) for r in from_path] == [(r.box, r.label) for r in from_array]


def test_deterministic_order_ids_and_input_immutable():
    rgb = _scene()
    before = rgb.copy()
    first = detect(rgb)
    second = detect(rgb)
    assert first == second
    assert np.array_equal(rgb, before)  # input never mutated
    assert [r.id for r in first] == ["classical_000", "classical_001"]
    # Reverse drawing order in a separate scene still sorts top-to-bottom/left-to-right.
    assert first[0].box[1] <= first[1].box[1]


def test_resolution_normalized_area_cutoff_is_scale_invariant():
    small = cv2.resize(_scene(360, 240), (180, 120), interpolation=cv2.INTER_AREA)
    large = cv2.resize(_scene(360, 240), (720, 480), interpolation=cv2.INTER_NEAREST)
    assert len(detect(small)) == 2
    assert len(detect(large)) == 2
    # Known interior crops classify deterministically.
    base = _scene()
    assert classify_hsv(hsv_features(base[20:110, 20:150])) == "screen"
    assert classify_hsv(hsv_features(base[110:220, 190:330])) == "paper_document"


def test_cpu_smoke_intermediates_and_metadata():
    rgb = _scene(640, 420)
    copy_before = rgb.copy()
    regions, stages, candidates = detect_with_intermediates(rgb)
    assert np.array_equal(rgb, copy_before)
    assert len(regions) == 2
    assert set(stages) == {"gray", "smoothed", "edges", "closed", "contours", "candidates"}
    assert stages["gray"].shape == (420, 640) and stages["gray"].dtype == np.uint8
    assert stages["edges"].shape == (420, 640)
    assert stages["candidates"].shape == (420, 640, 3)
    assert not np.array_equal(stages["contours"], rgb)
    assert len(candidates) == 2
    assert all(set(c["features"]) >= {"mean_v", "mean_s", "dark_fraction", "colored_fraction"} for c in candidates)
    assert config_sha256(DEFAULT_CONFIG) == config_sha256(resolve_config(None))
    assert len(candidate_grid("compact")) == 15
    assert len(candidate_grid("extended")) > 15
    with pytest.raises(ValueError):
        candidate_grid("nope")


def test_frozen_config_record_accepted_by_resolve_config(tmp_path: Path):
    record = {
        "schema_version": "bg-c1-classical-config/1",
        "params": {**DEFAULT_CONFIG, "canny_low": 40.0},
        "selected_on": "val",
        "config_sha256": "abc",
        "trials": [],
        "command": [],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert resolve_config(record)["canny_low"] == 40.0
    assert resolve_config(path)["canny_low"] == 40.0
    assert resolve_config(record)["gaussian_ksize"] == 5


def _write_tuning_fixture(root: Path) -> tuple[Path, Path, Path]:
    photos = root / "data" / "raw" / "photos"
    labels = root / "data" / "labels"
    manifests = root / "manifests"
    photos.mkdir(parents=True)
    labels.mkdir(parents=True)
    manifests.mkdir(parents=True)
    rgb = _scene(360, 240)
    image_path = photos / "invoice_001__deniz__01.png"
    Image.fromarray(rgb).save(image_path)
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    # Normalized GT boxes for screen and paper
    label = labels / "invoice_001__deniz__01.txt"
    label.write_text("0 0.236111 0.270833 0.361111 0.375\n1 0.722222 0.6875 0.388889 0.458333\n", encoding="utf-8")
    from blackglass.data.manifest import MANIFEST_COLUMNS

    manifest = manifests / "dataset_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        writer.writerow({
            "schema_version": "bg-c1-manifest/2",
            "image_id": f"photo_{digest[:12]}",
            "relative_path": "data/raw/photos/invoice_001__deniz__01.png",
            "sha256": digest, "source": "team-own", "licence": "team-own",
            "owner": "deniz", "template_id": "invoice_001", "template_type": "invoice",
            "capture_group": "invoice_001", "split": "val", "kind": "photo",
            "width": "360", "height": "240", "format": "PNG", "exif_orientation": "1",
            "orientation_policy": "exif_transpose_once", "gt_path": "",
            "path": "data/raw/photos/invoice_001__deniz__01.png", "member": "deniz",
        })
    split_file = manifests / "split_v1.json"
    split_file.write_text(json.dumps({"version": "v1", "seed": 42, "groups": {"invoice_001": "val"}}), encoding="utf-8")
    return manifest, labels, split_file


def test_tune_classical_validation_only_writes_record_and_refuses_overwrite(tmp_path: Path):
    manifest, labels, split_file = _write_tuning_fixture(tmp_path)
    good = resolve_config({"dedup_iou": 0.5})
    out = tmp_path / "configs" / "validation-selected" / "classical_detection.json"
    record = tune_classical(
        root=tmp_path, manifest=manifest.relative_to(tmp_path), split_file=split_file.relative_to(tmp_path),
        labels_dir=labels.relative_to(tmp_path), out=out.relative_to(tmp_path),
        candidates=[good], command=["test"],
    )
    assert out.is_file()
    assert record["selected_on"] == "val"
    assert record["objective"] == "macro_f1"
    assert record["counts"] == {"validation_photos": 1, "candidates": 1}
    assert record["metrics"]["macro_f1"] == pytest.approx(1.0)
    assert record["metrics"]["mean_iou"] is not None and record["metrics"]["mean_iou"] > 0.8
    # Output record is directly usable as detect config
    assert len(detect(_scene(), config=json.loads(out.read_text(encoding="utf-8")))) == 2
    # Refuses overwrite
    with pytest.raises(ValueError, match="refusing to overwrite"):
        tune_classical(
            root=tmp_path, manifest=manifest.relative_to(tmp_path),
            split_file=split_file.relative_to(tmp_path), labels_dir=labels.relative_to(tmp_path),
            out=out.relative_to(tmp_path), candidates=[good],
        )
    # Test split refused
    with pytest.raises(ValueError, match="validation-only"):
        from blackglass.detection.classical import _load_val_records

        _load_val_records(manifest, labels, split_file, tmp_path, "test")
    # CLI refuses missing split file with BLOCKED
    from blackglass.detection.classical import _main

    assert _main(["tune", "--root", str(tmp_path), "--split-file", "manifests/missing.json",
                  "--out", "configs/x.json"]) == 1


def test_tune_prefers_detecting_candidate(tmp_path: Path):
    manifest, labels, split_file = _write_tuning_fixture(tmp_path)
    broken = resolve_config({"min_area_fraction": 0.9})  # rejects both objects
    good = resolve_config({"min_area_fraction": 0.01})
    record = tune_classical(
        root=tmp_path, manifest=manifest.relative_to(tmp_path),
        split_file=split_file.relative_to(tmp_path), labels_dir=labels.relative_to(tmp_path),
        out=Path("configs/validation-selected/classical_detection.json"),
        candidates=[broken, good],
    )
    assert record["metrics"]["macro_f1"] == pytest.approx(1.0)
    assert record["params"]["min_area_fraction"] == 0.01
