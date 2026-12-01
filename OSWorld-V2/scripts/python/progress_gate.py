#!/usr/bin/env python3
"""Minimal offline Progress Gate for GUI trajectories.

This first version is deliberately deterministic and model-free.  It does not
change agent actions; it labels each recorded step as OBSERVE, EXECUTE, or
RECOVER using recent reasoning/actions, screenshot change, and lightweight
task-state signals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


OBSERVE = "OBSERVE"
EXECUTE = "EXECUTE"
RECOVER = "RECOVER"


@dataclass
class GateDecision:
    step: int
    state: str
    reason: str
    info_sufficient: bool
    attempted_execution: bool
    screenshot_changed: bool | None
    recent_no_change: int
    recent_observations: int
    recent_writes: int
    tool_error: bool


def _action_type(action: str) -> str:
    m = re.search(r"action=['\"]([^'\"]+)", action or "")
    return m.group(1).lower() if m else "unknown"


def _is_write_action(action: str, response: str) -> bool:
    # Do not infer a write from planning words in the model response.  A
    # response can say "repair" or "enter" for many steps before any edit is
    # actually issued.  Only the executed tool command is authoritative here.
    kind = _action_type(action)
    if kind in {"type", "write", "paste"}:
        return True
    return bool(re.search(r"action=['\"]keypress['\"].*(delete|backspace|return|enter)", action or "", re.I))


def _is_observation(action: str, response: str) -> bool:
    kind = _action_type(action)
    text = f"{action} {response}".lower()
    return kind in {"wait", "scroll", "screenshot", "read_image"} or bool(
        re.search(r"(zoom|read|inspect|check|look|explore|formula bar|sheet|memo)", text)
    ) and not _is_write_action(action, response)


def _has_tool_error(row: dict[str, Any]) -> bool:
    text = json.dumps(row.get("info", {}), ensure_ascii=False).lower()
    text += " " + (row.get("response") or "").lower()
    return bool(re.search(r"(server error|http 5\d\d|execution failed|tool error|not responding|unresponsive)", text))


def _screenshot_hash(row: dict[str, Any], traj_dir: Path) -> str | None:
    name = row.get("screenshot_file")
    if not name:
        return None
    path = traj_dir / name
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _info_sufficient(history: list[dict[str, Any]]) -> bool:
    text = " ".join((r.get("response") or "") for r in history).lower()
    memo_done = bool(re.search(r"(memo content is fully captured|memo content is entirely|fully captured|read the full memo|compile the key facts|compile the requirements)", text))
    model_understood = bool(re.search(r"(repair the model|operating model|role assumptions|territory mapping)", text))
    sheet_names = {
        name for name in (
            "territory_map", "role_assumptions", "headcount_plan",
            "coverage_model", "summary", "charts_input", "charts",
        ) if name in text
    }
    # Require a real post-memo workbook inspection phase.  This prevents a
    # memo-page scroll or the task instruction itself from immediately
    # triggering EXECUTE.
    memo_idx = next((i for i, r in enumerate(history) if re.search(
        r"(memo content is fully captured|memo content is entirely|fully captured|read the full memo|compile the key facts|compile the requirements)",
        (r.get("response") or "").lower())), None)
    post_memo = history[memo_idx + 1:] if memo_idx is not None else []
    workbook_returned = bool(re.search(r"(back on (wps|spreadsheet)|back in the spreadsheet|on the .* sheet|sheet tabs)", " ".join((r.get("response") or "") for r in post_memo).lower()))
    return memo_done and model_understood and workbook_returned and len(post_memo) >= 12 and len(sheet_names) >= 5


def analyze_rows(rows: list[dict[str, Any]], traj_dir: Path, window: int = 8) -> list[GateDecision]:
    decisions: list[GateDecision] = []
    hashes = [_screenshot_hash(row, traj_dir) for row in rows]
    for i, row in enumerate(rows):
        recent = rows[max(0, i - window + 1): i + 1]
        recent_hashes = hashes[max(0, i - window + 1): i + 1]
        no_change = 0
        for a, b in zip(recent_hashes, recent_hashes[1:]):
            if a and b and a == b:
                no_change += 1
        changed = None
        if i > 0 and hashes[i] and hashes[i - 1]:
            changed = hashes[i] != hashes[i - 1]
        observations = sum(_is_observation(r.get("action", ""), r.get("response", "")) for r in recent)
        writes = sum(_is_write_action(r.get("action", ""), r.get("response", "")) for r in recent)
        attempted = _is_write_action(row.get("action", ""), row.get("response", ""))
        error = _has_tool_error(row)
        sufficient = _info_sufficient(rows[: i + 1])

        if error or (attempted and no_change >= 2):
            state, reason = RECOVER, "tool/error or attempted edit without visual progress"
        elif sufficient and no_change >= 2 and writes == 0 and observations >= 4:
            state, reason = EXECUTE, "information appears sufficient; observation has low recent yield"
        elif sufficient and i >= 1 and writes == 0 and observations >= 6:
            state, reason = EXECUTE, "information sufficient and recent window is observation-heavy"
        else:
            state, reason = OBSERVE, "continue gathering state"

        decisions.append(GateDecision(
            step=row.get("step_num", i + 1), state=state, reason=reason,
            info_sufficient=sufficient, attempted_execution=attempted,
            screenshot_changed=changed, recent_no_change=no_change,
            recent_observations=observations, recent_writes=writes, tool_error=error,
        ))
    return decisions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("traj", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=8)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.traj.read_text(encoding="utf-8").splitlines() if line.strip()]
    decisions = analyze_rows(rows, args.traj.parent, args.window)
    payload = {
        "trajectory": str(args.traj), "window": args.window, "records": len(rows),
        "decisions": [asdict(d) for d in decisions],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    first = {}
    for d in decisions:
        first.setdefault(d.state, d.step)
    print(json.dumps({"records": len(rows), "first_state_steps": first}, ensure_ascii=False))


if __name__ == "__main__":
    main()
