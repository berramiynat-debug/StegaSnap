"""Shared command-line options and provenance for BG-C1 evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from blackglass.contracts import CONTRACT_VERSION
from blackglass.data.manifest import atomic_text_writer

PACKAGES = (
    "numpy", "pillow", "pandas", "matplotlib", "scikit-learn", "opencv-python-headless", "opencv-python",
    "pytesseract", "ultralytics", "gradio", "torch",
)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git_revision(root: Path) -> dict[str, str | bool | None]:
    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "--no-optional-locks", *args], cwd=root, capture_output=True,
                text=True, errors="replace", check=True, timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    commit = git("rev-parse", "HEAD") or None
    status = git("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def hardware_info() -> dict[str, str | int | None]:
    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
    }


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


_WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def tesseract_executable() -> str | None:
    """Locate Tesseract like blackglass.ocr.tesseract_cmd: $TESSERACT_CMD, PATH, Windows default."""
    try:
        from blackglass.ocr import tesseract_cmd  # Çağlar's OCR module, when present
    except ImportError:
        tesseract_cmd = None
    if tesseract_cmd is not None:
        return tesseract_cmd()
    explicit = os.environ.get("TESSERACT_CMD")
    if explicit:
        return explicit
    found = shutil.which("tesseract")
    if found:
        return found
    if os.name == "nt" and _WINDOWS_TESSERACT.is_file():
        return str(_WINDOWS_TESSERACT)
    return None


def tesseract_version() -> str | None:
    try:
        executable = tesseract_executable()
        if executable is None:
            return None
        result = subprocess.run(
            [executable, "--version"], capture_output=True, text=True, errors="replace",
            check=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = result.stdout.strip().splitlines()
    return lines[0] if lines else None


def unique_run_dir(out_base: Path, split: str) -> Path:
    parent = out_base / split
    parent.mkdir(parents=True, exist_ok=True)
    commit = git_revision(Path.cwd())["commit"]
    revision = commit[:7] if isinstance(commit, str) else "nogit"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}_{revision}"
    directory = parent / name
    attempt = 1
    while True:
        try:
            directory.mkdir(exist_ok=False)
        except FileExistsError:
            attempt += 1
            directory = parent / f"{name}_{attempt}"
        else:
            return directory


def write_run_manifest(
    run_dir: Path, *, experiment: str, split: str, argv: Sequence[str], seed: int | None,
    inputs: Mapping[str, Path | None], config: Mapping[str, Any], extra: Mapping[str, Any],
) -> None:
    command = ["python", "-m", "blackglass.eval", experiment, *argv]
    command_line = subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
    manifest = {
        "contract_version": CONTRACT_VERSION, "experiment": experiment, "split": split,
        "command": command_line, "argv": command, "seed": seed,
        "inputs": {
            name: {"path": str(path), "sha256": file_sha256(path)} if path is not None else None
            for name, path in inputs.items()
        },
        "config": dict(config), "extra": dict(extra), "git": git_revision(Path.cwd()),
        "python": platform.python_version(), "packages": package_versions(PACKAGES),
        "tesseract": tesseract_version(), "hardware": hardware_info(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    with atomic_text_writer(run_dir / "run_manifest.json") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def add_standard_options(
    parser: argparse.ArgumentParser, *, default_manifest: Path, default_config: Path, default_out: Path,
) -> None:
    parser.add_argument("--manifest", type=Path, default=default_manifest)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument("--root", type=Path, default=Path("."))
