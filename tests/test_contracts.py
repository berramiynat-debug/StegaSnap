"""G0 contract tests: contract hash, shared records, schema examples (no network, no real data)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from blackglass import contracts
from blackglass.contracts import ScoreResult, ScoreStatus, is_flagged
from blackglass.data.manifest import MANIFEST_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas"


def _validate(value, schema, where="$"):
    """Tiny JSON-Schema subset (type, const, enum, required, properties, pattern, items, min*)."""
    errors = []
    types = schema.get("type")
    if types is not None:
        allowed = types if isinstance(types, list) else [types]
        mapping = {"string": str, "integer": int, "number": (int, float), "object": dict,
                   "array": list, "null": type(None), "boolean": bool}
        ok = any(isinstance(value, mapping[t]) and not (t in ("integer", "number") and isinstance(value, bool))
                 for t in allowed)
        if not ok:
            return [f"{where}: expected {allowed}, got {type(value).__name__}"]
    if "const" in schema and value != schema["const"]:
        errors.append(f"{where}: expected const {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: {value!r} not in enum")
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{where}: {value!r} does not match {schema['pattern']}")
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{where}: too short")
    if isinstance(value, (int, float)) and "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{where}: below minimum")
    if isinstance(value, dict):
        errors += [f"{where}: missing {key}" for key in schema.get("required", []) if key not in value]
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                errors += _validate(value[key], sub, f"{where}.{key}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 10**9):
            errors.append(f"{where}: wrong length")
        if "items" in schema:
            for index, item in enumerate(value):
                errors += _validate(item, schema["items"], f"{where}[{index}]")
    return errors


def test_contract_text_hash_matches_published_value():
    data = (ROOT / contracts.CONTRACT_PATH).read_bytes()
    assert hashlib.sha256(data).hexdigest() == contracts.CONTRACT_SHA256
    assert contracts.CONTRACT_VERSION == "BG-C1/1"


@pytest.mark.parametrize("name", [
    "dataset_manifest_row", "target_line", "e4_fixture_row", "e4_threshold", "run_manifest",
])
def test_schema_examples_validate(name):
    schema = json.loads((SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8"))
    example = json.loads((SCHEMAS / "examples" / f"{name}.example.json").read_text(encoding="utf-8"))
    assert _validate(example, schema) == []


def test_schema_rejects_bad_records():
    schema = json.loads((SCHEMAS / "target_line.schema.json").read_text(encoding="utf-8"))
    example = json.loads((SCHEMAS / "examples" / "target_line.example.json").read_text(encoding="utf-8"))
    assert _validate({**example, "box_xyxy": [1, 2, 3]}, schema)
    assert _validate({**example, "status": "guessed"}, schema)
    threshold = json.loads((SCHEMAS / "e4_threshold.schema.json").read_text(encoding="utf-8"))
    ex = json.loads((SCHEMAS / "examples" / "e4_threshold.example.json").read_text(encoding="utf-8"))
    assert _validate({**ex, "selected_on": "test"}, threshold)


def test_manifest_schema_matches_writer_columns():
    schema = json.loads((SCHEMAS / "dataset_manifest_row.schema.json").read_text(encoding="utf-8"))
    assert set(schema["required"]) == set(MANIFEST_COLUMNS)


def test_committed_manifest_rows_validate():
    schema = json.loads((SCHEMAS / "dataset_manifest_row.schema.json").read_text(encoding="utf-8"))
    path = ROOT / "manifests" / "dataset_manifest.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows, "committed manifest is empty"
    for row in rows:
        assert _validate(row, schema) == [], row["image_id"]


def test_score_result_rules():
    assert ScoreResult("ok", 0.1, 0.2, True).status is ScoreStatus.OK
    assert ScoreResult("not_calibrated", 0.1).flagged is None
    with pytest.raises(ValueError):
        ScoreResult("ok")  # ok needs a score
    with pytest.raises(ValueError):
        ScoreResult("ok", 0.1, 0.2)  # thresholded ok needs flagged
    with pytest.raises(ValueError):
        ScoreResult("error", flagged=False, reason="x")  # error is never a negative
    with pytest.raises(ValueError):
        ScoreResult("unsupported")  # needs a reason
    with pytest.raises(ValueError):
        ScoreResult("ok", float("nan"), None)
    with pytest.raises(ValueError):
        ScoreResult("bogus", reason="x")


def test_decision_rule_equality_flags():
    assert is_flagged(0.5, 0.5) and is_flagged(0.4, 0.5) and not is_flagged(0.6, 0.5)


def test_class_map_matches_detection_contract_proposal():
    assert contracts.CLASS_NAMES == ("screen", "paper_document")
