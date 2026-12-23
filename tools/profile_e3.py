"""Profile one fixed validation page. Run with python -m tools.profile_e3.

Reproduce the pytesseract 0.3.13 image_to_data TSV invocation, separating
temporary PNG creation from the child process. This never writes an E3 trial.
"""
import csv
import json
import subprocess
import time
from pathlib import Path

import psutil
from pytesseract import pytesseract as tess

from blackglass import ocr
from blackglass.eval._cohort import load_canonical_rgb
from blackglass.eval._common import file_sha256


def main():
    with Path("manifests/dataset_manifest.csv").open(encoding="utf-8-sig") as stream:
        row, = (r for r in csv.DictReader(stream) if r["split"] == "val"
                and Path(r["path"]).name == "invoice_002__caglar__04.HEIC")
    policy = Path("configs/e3_policy.json")
    cfg = ocr.load_config()
    cfg["timeout_s"] = json.loads(policy.read_text())["ocr_timeout_s"]
    assert cfg["timeout_s"] == 180
    info = ocr.readiness(cfg)
    if not info["ready"]:
        raise RuntimeError(info)
    stats = dict(image_id=row["image_id"], split="val", source_sha256=row["sha256"],
                 policy_sha256=file_sha256(policy), ocr_sha256=file_sha256(ocr.SELECTED_CONFIG_PATH),
                 version=info["version"], mode="adaptive", params=cfg)
    start = time.perf_counter()
    rgb = load_canonical_rgb(Path(row["path"]), expected_sha256=row["sha256"])
    decoded = time.perf_counter()
    pixels, _ = ocr.preprocess(rgb, "adaptive", cfg)
    prepared = time.perf_counter()
    with tess.save(pixels) as (base, filename):
        saved = time.perf_counter()
        stats.update(input_shape=rgb.shape, output_shape=pixels.shape, decode_s=decoded-start,
                     preprocess_s=prepared-decoded, temp_png_s=saved-prepared,
                     temp_bytes=Path(filename).stat().st_size)
        args = [ocr.tesseract_cmd(cfg), filename, base, "-l", cfg["lang"], "-c",
                "tessedit_create_tsv=1", "--oem", str(cfg["oem"]), "--psm", str(cfg["psm"])]
        begin = time.perf_counter()
        peak = cpu = 0
        timed_out = False
        with subprocess.Popen(args, **tess.subprocess_args()) as child:
            watch = psutil.Process(child.pid)
            try:
                while True:
                    try:
                        peak = max(peak, watch.memory_info().rss)
                        times = watch.cpu_times()
                        cpu = times.user + times.system
                    except psutil.NoSuchProcess:
                        pass
                    remaining = cfg["timeout_s"] - (time.perf_counter() - begin)
                    if remaining <= 0:
                        timed_out = True
                        child.kill()
                        _, err = child.communicate()
                        break
                    try:
                        _, err = child.communicate(timeout=min(1, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
            stats.update(tesseract_s=time.perf_counter()-begin, child_cpu_s=cpu,
                         child_sampled_peak_rss_bytes=peak, returncode=child.returncode,
                         timed_out=timed_out, stderr=err.decode(errors="replace")[:2000],
                         tsv_complete=not timed_out and child.returncode == 0
                         and Path(base+".tsv").is_file() and Path(base+".tsv").stat().st_size > 0)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
