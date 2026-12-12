"""Phase 0 smoke tests: package imports and the eval dispatcher behaves."""

import blackglass
from blackglass.eval import __main__ as dispatcher
from blackglass.eval.__main__ import main as eval_main


def test_package_importable():
    import blackglass.data.manifest  # noqa: F401
    import blackglass.data.split  # noqa: F401
    import blackglass.stego.fixtures  # noqa: F401
    import blackglass.eval._reference_score  # noqa: F401

    assert blackglass.__version__


def test_dispatcher_help_and_unknown(capsys):
    assert eval_main(["--help"]) == 0
    assert "e4" in capsys.readouterr().out
    assert eval_main(["e9"]) == 2


def test_dispatcher_missing_experiment_is_reported(capsys, monkeypatch):
    monkeypatch.setitem(dispatcher.EXPERIMENTS, "missing_experiment_for_test", "Example owner")
    assert eval_main(["missing_experiment_for_test"]) == 2
    assert "Example owner" in capsys.readouterr().err
