"""The course archive holds committed files, one verified checkpoint and the two PDFs."""

import hashlib
import json
import zipfile

import pytest

from tools import make_delivery


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A repository stand-in with one committed file and both validation records."""
    (tmp_path / "weights").mkdir()
    records = {}
    for name, (weights, record) in make_delivery.MODELS.items():
        (tmp_path / weights).write_bytes(name.encode())
        records[record] = {"weights_sha256": hashlib.sha256(name.encode()).hexdigest()}
    for name in ("report", "slides"):
        (tmp_path / f"{name}.pdf").write_bytes(b"%PDF-1.4 " + name.encode())
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("src/README.md", "committed")
        archive.writestr("src/docs/solo/report.pdf", "draft")
        archive.writestr("src/docs/berra/presentation.pdf", "draft")
    state = {"dirty": b""}

    def git(*args):
        if args[0] == "status":
            return state["dirty"]
        if args[0] == "show":
            return json.dumps(records[args[1].removeprefix("HEAD:")]).encode()
        if args[0] == "rev-parse":
            return b"0" * 40
        assert "archive" in args and args[-1] == "HEAD"
        return source.read_bytes()

    monkeypatch.setattr(make_delivery, "ROOT", tmp_path)
    monkeypatch.setattr(make_delivery, "git", git)

    def build(*extra):
        return make_delivery.main([
            "--group", "G", "--report", str(tmp_path / "report.pdf"),
            "--slides", str(tmp_path / "slides.pdf"), "--out", str(tmp_path / "out"), *extra])

    return tmp_path, state, build


@pytest.mark.parametrize("model", ["original", "solo-v2"])
def test_archive_layout_holds_only_the_requested_checkpoint(project, model):
    root, _, build = project
    assert build("--model", model) == 0
    with zipfile.ZipFile(root / "out" / "FinalProject_G.zip") as archive:
        weights = make_delivery.MODELS[model][0]
        assert sorted(archive.namelist()) == sorted(
            ["src/README.md", f"src/{weights}", "report.pdf", "presentation.pdf"])
        assert archive.read(f"src/{weights}") == model.encode()


def test_rebuilt_checkpoint_cannot_replace_the_original(project, capsys):
    root, _, build = project
    original, _ = make_delivery.MODELS["original"]
    (root / original).write_bytes(b"solo-v2")
    assert build() == 2
    assert "does not match weights_sha256" in capsys.readouterr().err
    assert not (root / "out").exists()


def test_dirty_tree_and_existing_archive_are_refused(project, capsys):
    root, state, build = project
    state["dirty"] = b" M README.md"
    assert build("--model", "solo-v2") == 2
    assert "uncommitted" in capsys.readouterr().err
    state["dirty"] = b""
    assert build("--model", "solo-v2") == 0
    before = (root / "out" / "FinalProject_G.zip").read_bytes()
    assert build("--model", "solo-v2") == 2
    assert (root / "out" / "FinalProject_G.zip").read_bytes() == before
