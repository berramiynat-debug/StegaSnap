"""Build the course archive FinalProject_<GroupName>.zip (Proposal V6 section 9).

    python tools/make_delivery.py --group BLACKGLASS --report report.pdf --slides presentation.pdf
    python tools/make_delivery.py --group BLACKGLASS --draft      # rehearsal without the two PDFs

``src/`` holds the files of the current commit (never untracked or edited files) and the YOLO
weights, whose SHA-256 must equal the frozen validation record. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = "weights/yolo11n_blackglass.pt"
THRESHOLD = "configs/validation-selected/yolo_threshold.json"


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", required=True, help="confirmed group name used in the file name")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--slides", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "delivery")
    parser.add_argument("--draft", action="store_true", help="allow missing PDFs; adds _DRAFT to the name")
    args = parser.parse_args(argv)

    pdfs = {"report.pdf": args.report, "presentation.pdf": args.slides}
    problems = []
    for name, path in pdfs.items():
        if path is None:
            if not args.draft:
                problems.append(f"{name} was not given")
        elif not path.is_file() or path.read_bytes()[:5] != b"%PDF-":
            problems.append(f"{path} is not a PDF file")
    if git("status", "--porcelain", "--untracked-files=no").strip():
        problems.append("tracked files have uncommitted changes")
    weights = ROOT / WEIGHTS
    if not weights.is_file():
        problems.append(f"{WEIGHTS} is missing")
    else:
        expected = json.loads(git("show", f"HEAD:{THRESHOLD}"))["weights_sha256"]
        if hashlib.sha256(weights.read_bytes()).hexdigest() != expected:
            problems.append(f"{WEIGHTS} does not match weights_sha256 in {THRESHOLD}")
    target = args.out / f"FinalProject_{args.group}{'_DRAFT' if args.draft else ''}.zip"
    if target.exists():
        problems.append(f"{target} already exists")
    if problems:
        print("BLOCKED: " + "; ".join(problems), file=sys.stderr)
        return 2

    # autocrlf off: recorded hashes refer to the committed bytes, not to a Windows checkout.
    source = git("-c", "core.autocrlf=false", "archive", "--format=zip", "--prefix=src/", "HEAD")
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(source)) as src, \
            zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as out:
        for info in src.infolist():
            if not info.is_dir():
                out.writestr(info.filename, src.read(info))
        out.write(weights, f"src/{WEIGHTS}")
        for name, path in pdfs.items():
            if path is not None:
                out.write(path, name)
        count = len(out.namelist())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"{target}\ncommit {git('rev-parse', 'HEAD').decode().strip()}\nfiles {count}\nsha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
