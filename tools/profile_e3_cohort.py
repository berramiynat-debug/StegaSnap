"""Time adaptive OCR for every E3 validation page and detected screen. Diagnostic only.

    python -m tools.profile_e3_cohort --out docs/solo/validation-timing.json

The E3 v2 policy allows 180 s per call. This run uses a longer limit to learn how long each call
needs. It measures time and line counts, never compares text with references, and writes no E3 trial.
Calls run in parallel, so the times are slightly longer than in a serial run.
"""
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from blackglass import ocr
from blackglass.contracts import OCRStatus
from blackglass.detection import yolo
from blackglass.eval._cohort import load_canonical_rgb
from blackglass.eval._common import file_sha256, git_revision


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=900, help="seconds per Tesseract call")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    policy = json.loads(Path("configs/e3_solo_v2_policy.json").read_text(encoding="utf-8"))
    settings = policy["detector"]
    record = json.loads(Path("configs/validation-selected/yolo_solo_v2.json").read_text(encoding="utf-8"))
    if file_sha256(Path(settings["weights"])) != record["weights_sha256"]:
        raise ValueError("weights differ from the validation record")
    params = {**ocr.load_config(), "timeout_s": args.limit}
    with Path("manifests/dataset_manifest.csv").open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "val"]

    predict = yolo.YoloDetector(weights_path=Path(settings["weights"]), conf=settings["conf"],
                                iou=settings["iou"], device=settings["device"]).predict
    jobs = []
    for row in rows:
        rgb = load_canonical_rgb(Path(row["path"]), expected_sha256=row["sha256"])
        jobs.append((row, "page", rgb, [ocr.full_image_region(rgb)]))
        if row["kind"] == "photo":
            jobs.extend((row, "region", rgb, [region]) for region in predict(rgb))

    def measure(job):
        row, scope, rgb, regions = job
        start = time.perf_counter()
        reading = ocr.ocr(rgb, regions, preprocessing="adaptive", config=params)
        seconds = round(time.perf_counter() - start, 1)
        x1, y1, x2, y2 = regions[0].box
        result = dict(image_id=row["image_id"], file=Path(row["path"]).name, scope=scope,
                      input_megapixels=round((x2 - x1) * (y2 - y1) * params["scale"] ** 2 / 1e6, 1),
                      seconds=seconds, ok=reading.status == OCRStatus.OK, lines=len(reading.lines),
                      problems=[w for w in reading.warnings if w.startswith("ocr_failed")])
        print(result, flush=True)
        return result

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(measure, jobs))
    limit = policy["ocr_timeout_s"]
    summary = dict(split="val", mode="adaptive", policy_limit_s=limit, diagnostic_limit_s=args.limit,
                   workers=args.workers, calls=len(results), failed=sum(not r["ok"] for r in results),
                   over_policy_limit=sum(r["seconds"] > limit for r in results),
                   longest_s=max(r["seconds"] for r in results), git=git_revision(Path.cwd()),
                   tesseract=ocr.readiness(params)["version"], params=params, results=results)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
    print({k: v for k, v in summary.items() if k != "results"})


if __name__ == "__main__":
    main()
