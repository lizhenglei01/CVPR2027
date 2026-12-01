"""GUI-only safe writer for percentage corrections proposed by a debugger.

The writer deliberately has no task, sheet, cell, or target-value knowledge.
It accepts the numeric token emitted by the continuation agent after reading
the debugger's correction, then wraps that token in generic WPS number-format
actions.  If no numeric write action is present, it returns no replacement and
the caller must not invent one.
"""

from __future__ import annotations

import ast
import re
from decimal import Decimal, InvalidOperation
from typing import Any


_WRITE_RE = re.compile(
    r"pyautogui\.write\(\s*(['\"])(?P<text>.*?)\1(?:\s*,[^)]*)?\s*\)",
    re.DOTALL,
)
_PERCENT_HINTS = ("percentage", "percent", "ramp factor", "%")


def _string_literal(value: str) -> str | None:
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return None
    return parsed if isinstance(parsed, str) else None


def _numeric_token(text: str, *, percentage_hint: bool) -> tuple[str, str] | None:
    token = text.strip().replace(",", "")
    if not token:
        return None
    has_percent = token.endswith("%")
    if has_percent:
        token = token[:-1].strip()
    try:
        value = Decimal(token)
    except InvalidOperation:
        return None
    if has_percent:
        value /= Decimal(100)
    elif not percentage_hint or value < 0 or value > 1:
        return None
    if value < 0 or value > 1:
        return None
    normalized = format(value, "f").rstrip("0").rstrip(".") or "0"
    return normalized, ("percent_literal" if has_percent else "numeric_literal")


def derive_percentage_target(
    response_text: str,
    actions: list[str],
    correction: str,
) -> dict[str, Any] | None:
    """Derive a target only from a continuation action and its correction.

    The correction must identify a percentage-like field.  The numeric value
    itself must come from ``pyautogui.write`` emitted by M3; this function does
    not contain a fallback target and therefore cannot act as an oracle.
    """
    context = f"{response_text}\n{correction}".lower()
    if not any(hint in context for hint in _PERCENT_HINTS):
        return None
    for action in actions:
        match = _WRITE_RE.search(action)
        if not match:
            continue
        raw_text = _string_literal(repr(match.group("text")))
        if raw_text is None:
            raw_text = match.group("text")
        parsed = _numeric_token(raw_text, percentage_hint=True)
        if parsed is None:
            continue
        target, source_kind = parsed
        return {
            "target_numeric_text": target,
            "source_kind": source_kind,
            "source_action": action,
            "source": "m3_gui_action_derived_from_cuadebug_correction",
        }
    return None


def build_percentage_safe_actions(target_numeric_text: str) -> tuple[str, ...]:
    """Return generic WPS GUI actions for a numeric percentage value."""
    # Excel/WPS-compatible shortcuts: General, numeric entry, Percentage.
    return (
        "pyautogui.hotkey('ctrl', 'shift', '~')",
        f"pyautogui.write({target_numeric_text!r}, interval=0.02)",
        "pyautogui.press('enter')",
        "pyautogui.hotkey('ctrl', 'shift', '5')",
    )

