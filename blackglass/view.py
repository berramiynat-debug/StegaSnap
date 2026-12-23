"""View model of the BLACKGLASS page: everything the browser shows, as one JSON object.

:func:`view_model` only reads a :class:`blackglass.app.ReviewSession`. It calls no component and
writes no file, so every state of the page can be tested without a browser. The browser inserts
all strings with ``textContent``; OCR text, file names and error messages are never markup.

An error, a missing component, an unsupported file or an unknown check is never reported as clean.
"""

from __future__ import annotations

import re
import statistics
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from blackglass.contracts import OCRStatus, ScoreResult, ScoreStatus
from blackglass.text_metrics import tokens

MAX_LISTED_LINES = 3
REGION_NOUN = {"screen": "screen", "paper_document": "page"}
HIDDEN_DATA_SCOPE = (
    "This check covers one synthetic LSB pattern in the original PNG. "
    "It cannot show that a file is free of hidden data."
)
# Text that looks personal, found by its pattern alone. These are suggestions: nothing is marked
# until the reviewer does it. An ID number is any 11 digits that do not start with 0. The check
# digits are not tested, because one misread digit would then hide the number.
PERSONAL = (
    ("id", "ID number", "ID numbers", re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")),
    ("phone", "phone number", "phone numbers", re.compile(
        r"(?<!\d)(?:(?:\+?90|0)[\s.-]*\(?[2-5]\d{2}|\(?5\d{2})\)?[\s.-]*\d{3}[\s.-]*\d{2}[\s.-]*\d{2}(?!\d)")),
    # OCR often reads the at sign as a copyright or registered sign.
    ("email", "e-mail address", "e-mail addresses", re.compile(
        r"[\w.+-]+(?:\s?@\s?|\s?[©®])[\w-]+(?:\.[\w-]+)+")),
    ("iban", "IBAN", "IBANs", re.compile(r"\bTR\s?\d{2}(?:\s?\d{4}){5}\s?\d{2}(?!\d)")),
)


@dataclass
class PageState:
    """What the page needs besides the controller state. One per session."""

    file_name: str = ""
    # None: not checked yet. "": OCR is ready. Otherwise the reason why it is not.
    ocr_problem: str | None = None
    margin_px: int | None = None
    margin_error: str = ""
    step: str = ""       # upload | detect | ocr | internal: the last step of opening or reading
    outcome: Any = None  # its StepResult
    cover: Any = None    # StepResult of the last masking
    # `ocr_problem` as it was during that masking. Tesseract does not fail when a language file is
    # missing, it reads with the other one, so only "" makes a check count.
    cover_ocr_problem: str | None = None
    # One job at a time per session. `ticket` names the newest request; older jobs stop early.
    lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)
    ticket: int = 0
    sequence: int = 0


# --- small helpers ---------------------------------------------------------------------------

def score_label(result: ScoreResult) -> str:
    """Exact UI labels (matching blackglass.steganalysis.ui_label contract)."""
    status = ScoreStatus(result.status)
    if status is ScoreStatus.OK:
        return "LSB signal flagged" if result.flagged else "No LSB signal flagged"
    if status is ScoreStatus.NOT_CALIBRATED:
        return "LSB check not calibrated (no validation threshold)"
    if status is ScoreStatus.UNSUPPORTED:
        return f"LSB check unavailable: {result.reason}"
    return f"LSB check error: {result.reason}"


def plain(message: str) -> str:
    """Drop the Markdown lead-in of a StepResult message (``**Upload error:** ...``)."""
    return re.sub(r"^\*\*[^*]+\*\*\s*", "", message or "").strip()


def reading_order(lines: Sequence[Any]) -> list[Any]:
    """Group lines by vertical position, then read each group from left to right."""
    if not lines:
        return []

    def middle(line: Any) -> float:
        return (line.box[1] + line.box[3]) / 2

    reach = 0.6 * statistics.median(line.box[3] - line.box[1] for line in lines)
    rows: list[list[Any]] = []
    for line in sorted(lines, key=lambda item: (middle(item), item.box[0])):
        if rows and middle(line) - statistics.fmean(middle(item) for item in rows[-1]) <= reach:
            rows[-1].append(line)
        else:
            rows.append([line])
    return [line for row in rows for line in sorted(row, key=lambda item: item.box[0])]


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _text(value: str) -> list[str]:
    return ["text", value]


def _read(value: str) -> list[str]:
    """Text that was read from the image; the page sets it in the monospace face."""
    return ["read", value]


def _quoted(words: Sequence[str]) -> str:
    shown = [f"“{word}”" for word in words[:MAX_LISTED_LINES]]
    if len(words) > MAX_LISTED_LINES:
        shown.append(f"{len(words) - MAX_LISTED_LINES} more")
    return shown[0] if len(shown) == 1 else f"{', '.join(shown[:-1])} and {shown[-1]}"


def _match_box(line: Any, words: Mapping[str, Any], start: int, end: int) -> Sequence[int]:
    """The box of the words behind ``line.text[start:end]``, or the whole line if they are unknown."""
    members = [words.get(name) for name in line.word_ids]
    if not members or None in members or " ".join(word.text for word in members) != line.text:
        return line.box
    hit, position = [], 0
    for word in members:
        if position < end and start < position + len(word.text):
            hit.append(word.box)
        position += len(word.text) + 1
    if not hit:
        return line.box
    return (min(box[0] for box in hit), min(box[1] for box in hit),
            max(box[2] for box in hit), max(box[3] for box in hit))


def personal_text(lines: Sequence[Any], words: Sequence[Any] = (), covered: Sequence[Any] = (),
                  token: Any = lambda line: line.id) -> list[dict[str, Any]]:
    """Count text that looks personal, by kind. Matches inside a ``covered`` box are left out."""
    by_id = {word.id: word for word in words}
    groups = []
    for kind, one, many, pattern in PERSONAL:
        count, tokens_found = 0, []
        for line in lines:
            hits = sum(
                not any(_inside(_match_box(line, by_id, *match.span()), box) for box in covered)
                for match in pattern.finditer(line.text)
            )
            if hits:
                count += hits
                tokens_found.append(token(line))
        if count:
            groups.append({"kind": kind, "count": count, "noun": one if count == 1 else many,
                           "tokens": tokens_found})
    return groups


# --- parts of the page -----------------------------------------------------------------------

def _hidden_data(score: ScoreResult | None, provenance: str) -> dict[str, Any] | None:
    if score is None:
        return None
    status = ScoreStatus(score.status)
    if status is ScoreStatus.OK and score.flagged is not None:
        state, short = ("flagged", "signal flagged") if score.flagged else ("none", "none flagged")
    elif status in (ScoreStatus.OK, ScoreStatus.NOT_CALIBRATED):
        state, short = "not_calibrated", "not calibrated"
    elif status is ScoreStatus.UNSUPPORTED:
        state, short = "unavailable", "not available"
    else:
        state, short = "error", "check failed"
    return {
        "state": state,
        "short": short,
        "label": score_label(score),
        "score": None if score.score is None else f"{score.score:.6f}",
        "threshold": None if score.threshold is None else f"{score.threshold:.6f}",
        "rule": "" if score.threshold is None else "A score at or below the threshold is flagged.",
        "reason": score.reason,
        "provenance": provenance,
        "scope": HIDDEN_DATA_SCOPE,
    }


def _ocr_readiness(problem: str | None) -> dict[str, Any]:
    if problem is None:
        return {"state": "checking", "title": "Checking whether text can be read", "detail": ""}
    if not problem:
        return {
            "state": "ready",
            "title": "Ready to read Turkish and English",
            "detail": "Tesseract 5 is installed with both languages.",
        }
    title, detail = _missing_ocr(problem)
    return {"state": "missing", "title": title, "detail": detail}


def _missing_ocr(message: str) -> tuple[str, str]:
    found = re.search(r"missing languages:\s*([^;]+)", message)
    # Without Tesseract every language counts as missing, so look at the binary first.
    languages = [item.strip() for item in found.group(1).split(",")] if found else []
    if "tur" in languages and "eng" not in languages:
        return (
            "The Turkish language file is missing",
            "Tesseract is installed, but it can’t read this without tur.traineddata. "
            "Put the file in your tessdata folder, then check again.",
        )
    if languages == ["eng"]:
        return (
            "The English language file is missing",
            "Tesseract is installed, but it can’t read this without eng.traineddata. "
            "Put the file in your tessdata folder, then check again.",
        )
    if found or "Tesseract" in message:
        return (
            "Tesseract is not ready",
            "Reading text needs Tesseract 5 with tur.traineddata and eng.traineddata. "
            f"Install it, then check again. Cause: {message}",
        )
    return "Text can’t be read yet", f"Cause: {message}"


def _size_cause(cause: str) -> str:
    found = re.search(r"(\d+) (bytes|pixels); limit is (\d+)", cause)
    if not found:
        return cause
    size, limit = int(found.group(1)), int(found.group(3))
    if found.group(2) == "pixels":
        return f"It has {size / 1e6:.1f} million pixels, and the limit is {limit / 1e6:g} million."
    return f"It is {size / 2**20:.1f} MB, and the limit is {limit / 2**20:g} MB."


def _action(do: str, label: str, **values: Any) -> dict[str, Any]:
    return {"do": do, "label": label, **values}


_CLASSICAL = _action("read", "Use classical detection", settings={"backend": "classical", "mode": "photo"})
_AS_SCREENSHOT = _action("read", "Read it as a screenshot", settings={"mode": "screenshot"})
_DRAW = _action("draw", "Draw a box")


def _problem(session: Any) -> dict[str, Any] | None:
    """The last step as a title, a cause and a next step, or None when it simply worked."""
    page, state = session.page, session.state
    # A failed masking comes first. After a good one, what reading reported still holds.
    covering = page.cover is not None and not page.cover.ok
    outcome = page.cover if covering else page.outcome
    if outcome is None:
        return None
    cause = plain(outcome.message)

    def build(kind: str, title: str, next_step: str, *actions: Any, error: bool = True,
              why: str | None = None) -> dict[str, Any]:
        return {"kind": kind, "error": error, "title": title,
                "cause": cause if why is None else why, "next": next_step, "actions": list(actions)}

    if covering and state.image_rgb is None:
        return build("closed", "This image is no longer open",
                     "BLACKGLASS was restarted or the page was idle for too long. Open the file again.",
                     why="No image is held for this page.")
    if covering:
        if "stale" in cause.lower():
            return build("stale", "These marks are out of date",
                         "The image was read again after they were set. Mark the text once more.")
        return build("not_covered", "The image was not covered",
                     "No file was made. Your marks are still here, so you can try again.")
    if page.step == "internal":
        return build("internal", "Something went wrong", "Open the file again. Nothing was saved.")
    if page.step == "upload" and not outcome.ok:
        kind = outcome.data.get("kind", "damaged")
        title = {
            "empty": "This file is empty",
            "too_large": "This file is too large",
            "unsupported": "This file type can’t be opened",
        }.get(kind, "This file can’t be read")
        advice = {
            "empty": "Choose another PNG or JPEG.",
            "too_large": "Save a smaller copy, then open that one.",
            "unsupported": "Save it as a PNG or JPEG, then open that copy.",
        }.get(kind, "It may be damaged. Export it again as a PNG or JPEG, then open the new copy.")
        why = {
            "empty": "There is no data in it.",
            "too_large": _size_cause(cause),
            "unsupported": "BLACKGLASS opens still PNG and JPEG images only.",
        }.get(kind, "The image data could not be decoded.")
        return build(kind, title, advice, why=why)
    if page.step == "detect" and not outcome.ok:
        actions = [_AS_SCREENSHOT, _DRAW]
        if state.backend != "classical":
            weights = "weights" in cause.lower()
            title = "The YOLO model file is missing or changed" if weights else "The YOLO detector failed"
            return build("detector", title,
                         "Classical edge detection needs no model file.", _CLASSICAL, *actions)
        return build("detector", "The detector failed",
                     "You can read the whole image as a screenshot, or draw a box.", *actions)
    if page.step == "detect" and outcome.status == "empty":
        return build(
            "no_regions", "No screen or page was found",
            "Draw a box over what should disappear, or read the whole image as a screenshot.",
            _AS_SCREENSHOT, _DRAW, error=False,
            why="The search finished and found nothing in this photo.",
        )
    if page.step == "ocr" and outcome.status == "unavailable":
        title, detail = _missing_ocr(page.ocr_problem or cause)
        return build(
            "ocr_missing", title,
            "You can still draw a box over anything you want covered. Without text reading, the "
            "saved image can’t be checked afterwards, so look it over yourself.",
            _action("check", "Check again"), _DRAW, why=detail,
        )
    if page.step == "ocr" and not outcome.ok:
        return build("ocr_error", "The text could not be read",
                     "Try again, choose another clean-up under Reading settings, or draw a box.",
                     _action("read", "Read again", settings={}), _DRAW)
    if page.step == "ocr" and outcome.status == "empty":
        return build(
            "no_text", "No text was found",
            "If you can see text, choose another clean-up under Reading settings, or draw a box.",
            _DRAW, error=False, why="Reading finished without an error and returned no lines.",
        )
    return None


# --- the check after covering ----------------------------------------------------------------

def _merge_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    """One state per target from its rows for each OCR mode."""
    if any(row.get("readable") is True for row in rows):
        return "readable"
    if not rows or any(row.get("readable") is not False for row in rows):
        return "unknown"
    return "covered"


_UNKNOWN_REASONS = {
    "ocr_error": "OCR did not finish on the covered image, so this mark has no result.",
    "missing_baseline": "No text could be read there before it was covered, so there is nothing to compare.",
}


def _inside(box: Sequence[int], outer: Sequence[int]) -> bool:
    return outer[0] <= box[0] and outer[1] <= box[1] and box[2] <= outer[2] and box[3] <= outer[3]


def _describe_target(session: Any, target: Any) -> str:
    if target.kind == "line":
        return next((line.text for line in session.current_lines() if line.id == target.id), target.id)
    if target.kind == "manual":
        return "Drawn box"
    label = next((region.label for region in session.state.regions if region.id == target.id), "")
    return f"Whole {REGION_NOUN.get(label, 'region')}"


def _finding(state: str, target: Any, name: str, rows: Sequence[Mapping[str, Any]],
             open_lines: Sequence[Any], line_token: Any, not_ready: str) -> dict[str, Any]:
    """Reason and next step for one target."""
    covered = _read(name) if target.kind == "line" else _text(
        "the drawn box" if target.kind == "manual" else f"the {name.lower()}")
    title = f"“{name}”" if target.kind == "line" else name
    change = _action("change", "Change marks")
    if state == "covered":
        return {"reason": "", "title": title, "parts": [], "actions": [], "elsewhere": []}
    if state == "unknown":
        reason = next((row["reason"] for row in rows if row.get("reason")), "")
        detail = _UNKNOWN_REASONS.get(reason, "The check gave no answer for this mark.")
        if not_ready:
            detail = f"{not_ready}, so OCR finding nothing here proves nothing."
        return {"reason": "unknown", "title": f"{title} could not be checked",
                "parts": [_text(detail + " Look at it yourself.")], "actions": [change], "elsewhere": []}

    readable = [row for row in rows if row.get("readable") is True]
    # A reading at the mask itself comes first: covering another line would not remove it.
    if any(row.get("regional_readable") is True for row in rows):
        return {
            "reason": "at_mask", "title": f"{title} can still be read",
            "parts": [_text("OCR still reads it at the mask itself. Cover a larger area, "
                            "for example with a drawn box.")],
            "actions": [change], "elsewhere": [],
        }
    if all(row.get("outside_only") is True for row in readable):
        words = sorted({word for row in readable for word in row.get("outside_tokens") or ()})
        if words:
            matches = [line for line in open_lines if set(tokens(line.text)) & set(words)]
            same = "the same word is" if len(words) == 1 else "the same words are"
            parts = [_text("You covered "), covered]
            line_tokens = [line_token(line) for line in matches]
            actions = []
            if not matches:
                parts.append(_text(
                    f", but {same} still read somewhere else in the image. No line in the list "
                    "matches, so look for it and draw a box over it."))
                actions = [change]
            elif len(matches) <= MAX_LISTED_LINES:
                where = "another line" if len(matches) == 1 else f"{len(matches)} other lines"
                parts.append(_text(f", but {same} on {where}: "))
                for index, line in enumerate(matches):
                    parts.extend([_text(", ")] if index else [])
                    parts.append(_read(line.text))
                label = "Cover that line too" if len(matches) == 1 else "Cover those lines too"
                actions = [_action("cover_more", label, tokens=line_tokens)]
            else:
                parts.append(_text(f", but {same} on {len(matches)} other lines."))
                actions = [
                    _action("cover_more", f"Cover all {len(matches)}", tokens=line_tokens),
                    _action("show", "Show them", tokens=line_tokens),
                ]
            return {"reason": "elsewhere", "title": f"{_quoted(words)} can still be read",
                    "parts": parts, "actions": actions, "elsewhere": line_tokens}
    return {
        "reason": "maybe", "title": f"{title} may still be readable",
        "parts": [_text("OCR matched it in the covered image but could not tell where. "
                        "Look at the image, then change the marks if you see it.")],
        "actions": [change], "elsewhere": [],
    }


def _evidence_row(row: Mapping[str, Any]) -> dict[str, Any]:
    readable = row.get("readable")
    fields = {
        "Mode": row.get("mode"),
        "Readable": "unknown" if readable is None else ("yes" if readable else "no"),
        "Readable at the mask": {True: "yes", False: "no"}.get(row.get("regional_readable"), "unknown"),
        "CER": None if row.get("cer") is None else f"{row['cer']:.3f}",
        "Matched words": ", ".join(str(word) for word in row.get("matched_tokens") or ()) or None,
        "Outside the mask": ", ".join(str(word) for word in row.get("outside_tokens") or ()) or None,
        "Compared with": row.get("reference_source"),
        "Reason": row.get("reason") or None,
    }
    return {key: str(value) for key, value in fields.items() if value is not None}


def _result(session: Any, rule_note: str) -> dict[str, Any] | None:
    state = session.state
    if state.redaction is None or not state.export_path:
        return None
    check, failure = state.verification, state.verification_error
    problem = session.page.cover_ocr_problem
    not_ready = "" if problem == "" else (
        _missing_ocr(problem)[0] if problem else "It is not known whether OCR was ready")
    by_target: dict[str, list[Mapping[str, Any]]] = {}
    for row in check.per_target if check is not None else ():
        by_target.setdefault(str(row.get("id")), []).append(row)

    chosen = {target.id for target in state.targets if target.kind == "line"}
    boxes = state.redaction.expanded_boxes
    open_lines = [
        line for line in reading_order(session.current_lines())
        if line.id not in chosen and not any(_inside(line.box, box) for box in boxes)
    ]
    items = []
    for index, target in enumerate(state.targets):
        rows = by_target.get(target.id, [])
        status = _merge_rows(rows)
        if not_ready and status == "covered":
            status = "unknown"
        name = _describe_target(session, target)
        items.append({
            "id": target.id, "kind": target.kind, "state": status, "name": name,
            "token": "" if target.kind == "manual" else session._choice_token(target.kind, target.id),
            "box": list(boxes[index] if len(boxes) == len(state.targets) else target.box),
            "evidence": [_evidence_row(row) for row in rows],
            **_finding(status, target, name, rows, open_lines,
                       lambda line: session._choice_token("line", line.id), not_ready),
        })
    order = {"readable": 0, "unknown": 1, "covered": 2}
    items.sort(key=lambda item: order[item["state"]])

    total = len(items)
    readable = sum(item["state"] == "readable" for item in items)
    unknown = sum(item["state"] == "unknown" for item in items)
    covered = total - readable - unknown
    warnings = [str(value) for value in check.warnings] if check is not None else []
    clean = bool(
        total and covered == total and check is not None and check.status == "ok"
        and not failure and not not_ready
    )
    if clean:
        title = "No marked text could be read"
        detail = f"OCR went over the new PNG and found none of your {_count(total, 'mark')}."
        if total == 1:
            detail = "OCR went over the new PNG and did not find your mark."
    elif failure or check is None:
        title = "The result was not checked"
        detail = (f"{_count(total, 'mark')} covered, and the PNG can be saved, but the check failed: "
                  f"{failure or 'no answer'}. Look the image over yourself.")
    elif readable:
        title = f"{readable} of {total} {'needs' if readable == 1 else 'need'} another look"
        notes = [f"{unknown} could not be checked."] if unknown else []
        if covered:
            notes.append(f"{'The other ' if not unknown else ''}{covered} could not be read by OCR in the new PNG.")
        detail = " ".join(notes)
    elif unknown:
        title = f"{unknown} of {total} could not be checked"
        these = "this mark. Look at it" if unknown == 1 else "these marks. Look at them"
        detail = f"The PNG can be saved, but the check gave no answer for {these} yourself."
        if covered:
            detail += f" {covered} could not be read by OCR in the new PNG."
    else:
        title = "The check is not complete"
        detail = f"It ended with status “{check.status}”. Look the image over yourself."
    return {
        "clean": clean, "title": title, "detail": detail,
        "total": total, "readable": readable, "unknown": unknown, "covered": covered,
        "items": items,
        "unmarked": personal_text(
            [line for line in reading_order(session.current_lines()) if line.id not in chosen],
            state.ocr_result.words if state.ocr_result else (), boxes,
            lambda line: session._choice_token("line", line.id),
        ),
        "export": {"path": Path(state.export_path).as_posix(), "name": Path(state.export_path).name},
        "facts": [[key, value] for key, value in (
            ("Check status", "failed" if failure or check is None else check.status),
            ("Check error", failure),
            ("OCR during the check", f"Not ready. {problem}".strip() if not_ready else ""),
            ("Warnings", ", ".join([*warnings, *(str(w) for w in state.redaction.warnings)])),
            ("Rule", rule_note),
            ("Margin", state.margin_provenance),
            ("Detection", state.detection_provenance),
            ("Text reading", state.ocr_provenance),
            ("Original SHA-256", state.raw_sha256 or ""),
            ("Saved PNG SHA-256", state.export_sha256),
        ) if value],
    }


# --- the whole page --------------------------------------------------------------------------

def view_model(session: Any, *, busy: str = "", request: int = 0, sample: bool = False,
               rule_note: str = "") -> dict[str, Any]:
    """Describe the page for one session. ``busy`` names the stage that runs next, if any."""
    state, page = session.state, session.page
    line_tokens = {line.id: token for line, (_, token) in
                   zip(session.current_lines(), session.line_choices(), strict=True)}
    region_tokens = {region.id: token for region, (_, token) in
                     zip(state.regions, session.region_choices(), strict=True)}
    info = state.image_info
    image = None
    if state.image_rgb is not None and info is not None:
        image = {
            "name": page.file_name, "width": info.width, "height": info.height,
            "path": Path(state.display_path).as_posix() if state.display_path else "",
        }
    return {
        "sequence": page.sequence,
        "request": request,
        "run_id": state.run_id,
        "busy": busy,
        "settings": {"mode": state.mode, "backend": state.backend, "ocr_mode": state.ocr_mode},
        "sample": sample,
        "ocr": _ocr_readiness(page.ocr_problem),
        "image": image,
        "hidden_data": _hidden_data(state.score, state.score_provenance),
        "margin": {"px": page.margin_px, "error": page.margin_error},
        "regions": [
            {
                "token": region_tokens[region.id], "box": list(region.box),
                "noun": REGION_NOUN.get(region.label, "region"),
                "label": f"{REGION_NOUN.get(region.label, 'region').capitalize()} found",
            }
            for region in state.regions
        ],
        "lines": [
            {"token": line_tokens[line.id], "text": line.text, "box": list(line.box)}
            for line in reading_order(session.current_lines())
        ],
        "personal": personal_text(
            reading_order(session.current_lines()), token=lambda line: line_tokens[line.id]),
        "lines_read": state.ocr_result is not None
        and OCRStatus(state.ocr_result.status) is OCRStatus.OK,
        "problem": None if busy else _problem(session),
        "result": None if busy else _result(session, rule_note),
    }
