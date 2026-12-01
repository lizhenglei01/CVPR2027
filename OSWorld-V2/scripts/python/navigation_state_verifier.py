#!/usr/bin/env python3
"""Offline, task-agnostic GUI navigation effectiveness verifier.

It checks whether a navigation/input action produced a fresh visual state or a
tool error. It never infers task answers and never edits or replays a trace.
"""
from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path

NAV_ACTIONS = {"click", "double_click", "drag", "keypress", "hotkey", "type", "scroll"}

def sha(path: Path) -> str | None:
    try: return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError: return None

def action(row: dict) -> str:
    value = row.get("action", {})
    if isinstance(value, dict): return str(value.get("input", {}).get("action", "")).lower()
    text = str(value).lower()
    for name in NAV_ACTIONS:
        if f"action='{name}'" in text or f'"action":"{name}"' in text: return name
    return ""

def failed(row: dict) -> bool:
    text = json.dumps(row, ensure_ascii=False).lower()
    return any(token in text for token in ("server error", "timeout", "http 5", "command failed", "tool error"))

def verify(trace: Path, screenshot_dir: Path | None) -> list[dict]:
    rows = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    out, previous = [], None
    for row in rows:
        step = int(row.get("step_num", len(out)))
        kind = action(row)
        image = row.get("screenshot_file")
        current = sha(screenshot_dir / image) if screenshot_dir and image else None
        changed = None if previous is None or current is None else current != previous
        is_failure = failed(row)
        if kind in NAV_ACTIONS:
            status = "environment_failure" if is_failure else ("navigation_effective" if changed else "input_suspect")
            out.append({"step": step, "action": kind, "screenshot_changed": changed,
                        "tool_failure": is_failure, "status": status})
        if current: previous = current
    return out

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--screenshots", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = verify(args.trace, args.screenshots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in result) + "\n")
    print(json.dumps({"records": len(result), "output": str(args.output)}))
    return 0

if __name__ == "__main__": raise SystemExit(main())
