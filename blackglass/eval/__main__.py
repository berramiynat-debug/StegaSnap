"""Dispatcher for `python -m blackglass.eval <experiment> [args...]`.

Each experiment lives in `blackglass/eval/<name>.py` and exposes `main(argv) -> int`.
E1-E3 belong to other team members; until their modules exist this prints who owns them.
"""

from __future__ import annotations

import importlib
import sys

EXPERIMENTS = {
    "e1": "Cemre (detection: classical vs YOLO)",
    "e2": "Caglar (OCR preprocessing)",
    "e3": "Berra (redaction verification)",
    "e4": "Oguz (steganalysis evaluation)",
}

USAGE = "usage: python -m blackglass.eval {e1,e2,e3,e4} [options]"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print(USAGE)
        for name, owner in EXPERIMENTS.items():
            print(f"  {name}  {owner}")
        return 0 if argv else 2
    name, rest = argv[0], argv[1:]
    if name not in EXPERIMENTS:
        print(f"unknown experiment {name!r}\n{USAGE}", file=sys.stderr)
        return 2
    try:
        module = importlib.import_module(f"blackglass.eval.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != f"blackglass.eval.{name}":
            raise
        print(f"{name} is not implemented yet (owner: {EXPERIMENTS[name]}).", file=sys.stderr)
        return 2
    entry = getattr(module, "main", None)
    if entry is None:
        print(f"{name} has no main() yet (owner: {EXPERIMENTS[name]}).", file=sys.stderr)
        return 2
    return int(entry(rest) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
