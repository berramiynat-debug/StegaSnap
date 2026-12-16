"""Shared evaluation artifacts and runtime metadata tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from blackglass.contracts import CONTRACT_VERSION
from blackglass.eval import _common


def test_unique_run_dir_never_reuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: timezone | None = None) -> datetime:
            return datetime(2026, 12, 12, 12, 34, 56, tzinfo=tz)

    monkeypatch.setattr(_common, "datetime", FixedDatetime)
    monkeypatch.setattr(_common, "git_revision", lambda root: {"commit": "abcdef1234", "dirty": True})
    first = _common.unique_run_dir(tmp_path, "val")
    previous = first / "metrics.json"
    previous.write_text("prior run", encoding="utf-8")
    second = _common.unique_run_dir(tmp_path, "val")
    third = _common.unique_run_dir(tmp_path, "val")
    base = tmp_path / "val" / "20261212T123456Z_abcdef1"
    assert (first, second, third) == (base, base.with_name(base.name + "_2"), base.with_name(base.name + "_3"))
    assert all(path.is_dir() for path in (first, second, third))
    assert previous.read_text(encoding="utf-8") == "prior run"


def test_run_manifest_contents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_common, "tesseract_version", lambda: None)
    manifest = tmp_path / "source manifest.csv"
    manifest.write_bytes(b"input")
    run_dir = _common.unique_run_dir(tmp_path / "outputs", "test")
    _common.write_run_manifest(
        run_dir, experiment="example", split="test",
        argv=["--split", "test", "--manifest", manifest.name], seed=42,
        inputs={"manifest": manifest, "optional": None}, config={"value": 2}, extra={"reportable": False},
    )
    result = json.loads((run_dir / "run_manifest.json").read_bytes())
    assert result["contract_version"] == CONTRACT_VERSION
    assert result["experiment"] == "example" and result["split"] == "test" and result["seed"] == 42
    assert result["command"].startswith("python -m blackglass.eval example --split test --manifest ")
    assert result["argv"][-1] == manifest.name
    assert result["inputs"] == {
        "manifest": {"path": str(manifest), "sha256": hashlib.sha256(b"input").hexdigest()},
        "optional": None,
    }
    assert result["config"] == {"value": 2} and result["extra"] == {"reportable": False}
    assert result["git"] == {"commit": None, "dirty": None}
    assert result["python"] and result["packages"]["numpy"] and result["tesseract"] is None
    assert set(result["hardware"]) == {"platform", "machine", "processor", "cpu_count"}
    assert datetime.fromisoformat(result["created_utc"]).utcoffset() == timezone.utc.utcoffset(None)


def test_tesseract_version_probe_handles_missing_executable_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_common, "tesseract_executable", lambda: None)
    assert _common.tesseract_version() is None
    monkeypatch.setattr(_common, "tesseract_executable", lambda: "tesseract")

    def timeout(args: list[str], **options: object) -> None:
        assert args == ["tesseract", "--version"] and options["timeout"] == 5
        raise subprocess.TimeoutExpired(args, 5)

    monkeypatch.setattr(_common.subprocess, "run", timeout)
    assert _common.tesseract_version() is None


def test_tesseract_executable_falls_back_to_env_then_windows_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import builtins
    real_import = builtins.__import__

    def no_ocr(name: str, *args: object, **kwargs: object) -> object:
        if name == "blackglass.ocr":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_ocr)
    monkeypatch.setenv("TESSERACT_CMD", "custom-tesseract")
    assert _common.tesseract_executable() == "custom-tesseract"
    monkeypatch.delenv("TESSERACT_CMD")
    monkeypatch.setattr(_common.shutil, "which", lambda name: None)
    fake = tmp_path / "tesseract.exe"
    fake.write_bytes(b"")
    monkeypatch.setattr(_common, "_WINDOWS_TESSERACT", fake)
    monkeypatch.setattr(_common.os, "name", "nt")
    assert _common.tesseract_executable() == str(fake)
    monkeypatch.setattr(_common, "_WINDOWS_TESSERACT", tmp_path / "missing.exe")
    assert _common.tesseract_executable() is None
