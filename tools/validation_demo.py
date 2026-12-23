"""Record Gradio controller output from fixed validation inputs. No test inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from blackglass import app, redaction

# Field labels on the fictional validation e-mail that a reviewer would treat as private.
PRIVATE = ("Kimlik", "Telefon", "E-posta", "Adres", "Doğum", "Kimden", "Kime")


def checked(row):
    data = Path(row["path"]).read_bytes()
    if row["split"] != "val" or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Expected an unchanged validation sample")
    return data


def show(pixels, path):
    img = Image.fromarray(pixels)
    img.thumbnail((1400, 1100), Image.Resampling.LANCZOS)
    img.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["screenshot", "classical", "yolo-solo"])
    parser.add_argument("--out", type=Path, default=Path(".cache/demo"))
    args = parser.parse_args()
    dest = args.out / args.case
    dest.mkdir(parents=True, exist_ok=False)
    screen = args.case == "screenshot"
    name = "email_view_001.png" if screen else "hr_table_008__oguz__01.JPG"
    with open("manifests/dataset_manifest.csv", encoding="utf-8-sig") as source:
        row, = (r for r in csv.DictReader(source) if Path(r["path"]).name == name)
    session = app.ReviewSession()
    try:
        record = dict(case=args.case, input=name, source_sha256=row["sha256"], checks={})
        if screen:
            with open("manifests/e4_fixtures.csv", encoding="utf-8-sig") as stream:
                for fixture in csv.DictReader(stream):
                    if fixture["cover_id"] == "photo_01b2166317ed" and fixture["condition"] in {"clean", "lsb050"}:
                        assert session.upload_bytes(checked(fixture)).ok
                        score = session.state.score
                        assert score.flagged is (fixture["condition"] == "lsb050")
                        record[fixture["condition"]] = [score.score, score.threshold, score.flagged]
            assert "clean" in record and "lsb050" in record
        assert session.upload_bytes(checked(row)).ok
        if not screen:
            assert session.state.score.status == app.ScoreStatus.UNSUPPORTED
            assert session.set_backend(args.case).ok
        assert session.set_mode("screenshot" if screen else "photo").ok
        assert session.set_ocr_mode("clahe" if screen else "gray_scale2x").ok
        step = session.detect()
        assert step.ok and session.state.regions, step.message
        state = session.state
        show(state.overlay_rgb, dest / "detection.png")
        step = session.run_ocr()
        assert step.ok, step.message
        show(state.overlay_rgb, dest / "ocr.png")
        choices = session.line_choices()
        assert len(choices) >= 3
        record.update(regions=[label for label, _ in session.region_choices()],
                      provenance=state.detection_provenance, preprocessing=state.ocr_mode,
                      lines=len(choices), words=len(state.ocr_result.words),
                      selected=[label for label, _ in choices[:3]])
        print(record, flush=True)
        cases = {"lines": dict(line_ids=[token for _, token in choices[:3]])}
        if screen:
            private = [token for (_, token), line in zip(choices, session.current_lines(), strict=True)
                       if any(word in line.text for word in PRIVATE)]
            assert private, "expected private fields among the recognized lines"
            record["private"] = [line.text for line in session.current_lines()
                                 if any(word in line.text for word in PRIVATE)]
            cases.update(private=dict(line_ids=private),
                         region=dict(region_ids=[session.region_choices()[0][1]]),
                         manual=dict(manual_box=state.ocr_result.lines[0].box))
        for key, selection in cases.items():
            step = session.redact_and_verify(**selection)
            assert step.ok, step.message
            payload = Path(state.export_path).read_bytes()
            assert payload == state.export_bytes
            pixels = redaction.decode_export(payload)
            mask = state.redaction.mask
            assert mask.any() and not np.any(pixels[mask])
            assert np.array_equal(pixels[~mask], state.image_rgb[~mask])
            assert np.array_equal(pixels, state.redacted_rgb)
            assert state.verification, state.verification_error
            show(pixels, dest / f"{key}.png")
            record["checks"][key] = dict(status=step.status, pixels=int(mask.sum()), margin=state.margin_px,
                export_sha256=hashlib.sha256(payload).hexdigest(), verification=state.verification.status,
                observations=state.verification.per_target)
            print(key, step.message, flush=True)
        (dest / "observations.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        session.cleanup()


if __name__ == "__main__":
    main()
