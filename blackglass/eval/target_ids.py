"""D-G2-2 target identities shared by E2 and E3."""

import re


def canonical_id(template_id: str, line_id: int) -> str:
    if not template_id or type(line_id) is not int or line_id < 0:
        raise ValueError(f"invalid template/line identity {template_id!r}/{line_id!r}")
    return f"{template_id}/L{line_id:02d}"


def parse_canonical(target_id: str, template_id: str) -> int:
    """Return the line_id of a canonical target_id for ``template_id``; raise on any other spelling."""
    match = re.fullmatch(r"(.+)/L([0-9]+)", target_id)
    if match is None or match[1] != template_id or canonical_id(template_id, int(match[2])) != target_id:
        raise ValueError(f"target_id {target_id!r} is not canonical {template_id}/L<line_id:02d>")
    return int(match[2])
