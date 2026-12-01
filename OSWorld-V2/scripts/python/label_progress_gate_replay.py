#!/usr/bin/env python3
"""Replay GUI trajectories with task-agnostic execution-latency labels.

The labels are evidence-oriented: they preserve the signals used to assign a
label instead of pretending that a heuristic is ground truth.  No task answer
or Task080-specific vocabulary is used.
"""
from __future__ import annotations

import argparse, json, re
from pathlib import Path
from typing import Any

from progress_gate_v1 import (_text, _action_type, compare_screenshots,
                              has_tool_error, is_observation, is_write_action)

OBSERVE = "normal_observation"
OVER = "over_observation"
EXEC = "execution"
TOOL = "tool_stagnation"
RECOVERY = "recovery"

def _plan(text: str) -> bool:
    return bool(re.search(r"\b(i will|i'll|i am going to|i'm going to|i plan to|i need to)\b.{0,140}\b(type|enter|select|update|edit|modify|change|fill|save|write|set|paste|replace)\b", text, re.I))

def _goal_write(row: dict[str, Any], pending_plan: bool) -> bool:
    """Strictly identify a task-state mutation, excluding navigation input."""
    action = _text(row.get("action")); response = _text(row.get("response"))
    if _action_type(action) not in {"type", "write", "paste"}:
        return False
    value = _text(row.get("text") or row.get("value"))
    if not value:
        m = re.search(r"(?:text|value)='([^']*)'", action)
        value = m.group(1) if m else ""
    if re.fullmatch(r"[A-Z]+\d+(?::[A-Z]+\d+)?", value) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_!:$]*", value):
        return False
    return pending_plan or bool(re.search(
        r"\b(fill|enter|type into|update|edit|modify|change|replace|set|write|paste|save|input|data|value|role|quota|ramp|productivity|headcount)\b",
        response, re.I))

def replay(rows: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    out=[]; obs_streak=0; no_change_streak=0; pending_plan=False
    recent_actions: list[str] = []
    prior=None
    for row in rows:
        action=_text(row.get("action")); response=_text(row.get("response"));
        observation=is_observation(row); write=_goal_write(row, pending_plan); error=has_tool_error(row)
        if observation: obs_streak += 1
        else: obs_streak = 0
        if _plan(response): pending_plan=True
        if write: pending_plan=False
        recent_actions.append(action)
        recent_actions = recent_actions[-4:]
        current=root / _text(row.get("screenshot_file")) if row.get("screenshot_file") else None
        cmp=compare_screenshots(prior, current) if prior else None
        changed = None if cmp is None else cmp.changed
        if changed is False: no_change_streak += 1
        elif changed is True: no_change_streak=0
        if current and current.is_file(): prior=current
        repeated_action = len(recent_actions) >= 3 and len(set(recent_actions[-3:])) == 1
        recovery_signal = bool(re.search(r"\b(recover|recovery|stuck|blocked|replan|re-plan|try a different|alternative approach|restart|reset|rollback|regain control)\b", response, re.I))
        if error or (repeated_action and no_change_streak >= 3): label=TOOL
        elif write: label=EXEC
        elif pending_plan and obs_streak >= 6 and no_change_streak >= 2: label=OVER
        elif recovery_signal and (no_change_streak >= 2 or error): label=RECOVERY
        else: label=OBSERVE
        out.append({"step": int(row.get("step_num", len(out))), "label": label,
                    "action_type": _action_type(action), "is_observation": observation,
                    "is_write": write, "tool_error": error,
                    "pending_plan": pending_plan, "observation_streak": obs_streak,
                    "no_visual_change_streak": no_change_streak,
                    "environment_changed": changed,
                    "evidence": "tool_error" if error else ("write_action" if write else ("plan_plus_low_gain" if label==OVER else "state_reading"))})
    return out

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--output-dir", type=Path, required=True); p.add_argument("trajectories", nargs="+", type=Path); a=p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    for path in a.trajectories:
        rows=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        labels=replay(rows, path.parent); counts={k:sum(x["label"]==k for x in labels) for k in (OBSERVE,OVER,EXEC,TOOL,RECOVERY)}
        payload={"version":"progress-replay-v1","trajectory":str(path),"records":len(labels),"counts":counts,"first_step_by_label":{k:next((x["step"] for x in labels if x["label"]==k),None) for k in counts},"labels":labels}
        out=a.output_dir/(path.parent.parent.name+"_labels.json"); out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"trajectory":str(path),"counts":counts,"output":str(out)},ensure_ascii=False))
if __name__ == "__main__": main()
