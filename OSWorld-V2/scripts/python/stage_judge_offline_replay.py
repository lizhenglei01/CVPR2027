#!/usr/bin/env python3
"""Offline Stage Judge replay for preserved OSWorld trajectories.

The first version is inference-time only: it sends a compact task ledger,
recent trajectory window, and the current screenshot to DeepSeek and records
the returned stage. It never edits the source trajectory or environment.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

STAGES = "READ_SOURCE|RETURN_TARGET|LOCATE|MUTATE|VERIFY|RECOVER"


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def task_ledger(rows: list[dict]) -> dict:
    """Build a small host-owned ledger; it is evidence, not an agent claim."""
    recent = rows[-8:]
    source_steps = [r.get("step_num") for r in rows if any(w in str(r.get("response", "")).lower() for w in ("memo", "source", "operating model"))]
    mutations = [r for r in rows if any(x in str(r.get("action", "")).lower() for x in ("action='type'", "action='write'", "action='paste'"))]
    failures = [r for r in rows if any(w in str(r.get("response", "")).lower() for w in ("failed", "didn't", "no change", "error", "not responding", "blocked"))]
    return {
        "confirmed_facts": ["source evidence observed"] if source_steps else [],
        "source_evidence": {"observed": bool(source_steps), "last_step": source_steps[-1] if source_steps else None},
        "active_subgoal": "continue task according to the instruction" if rows else "",
        "completed_subgoals": [],
        "target_application_state": "unknown",
        "target_region_state": "unknown",
        "recent_actions": [str(r.get("action", ""))[:240] for r in recent],
        "last_mutation": {"step": mutations[-1].get("step_num"), "action": str(mutations[-1].get("action", ""))[:240]} if mutations else None,
        "failure_evidence": [str(r.get("response", ""))[:240] for r in failures[-3:]],
    }


def ask(api_url: str, model: str, key: str, prompt: str, image_path: Path | None) -> tuple[str, dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    if image_path and image_path.is_file():
        encoded = base64.b64encode(image_path.read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
    # Keep the first replay cheap and force a visible short answer.  Some
    # DeepSeek endpoints otherwise spend the whole completion budget in
    # reasoning_content and return an empty message.content.
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 256, "thinking": {"type": "disabled"}}
    req = Request(api_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    last_error = None
    for attempt in range(3):
        try:
            with urlopen(req, timeout=45) as response:
                data = json.load(response)
            break
        except HTTPError as exc:
            last_error = exc
            if exc.code not in {401, 408, 429} and not (500 <= exc.code <= 599):
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    else:
        raise last_error or RuntimeError("Judge request failed")
    message = data.get("choices", [{}])[0].get("message", {})
    raw = message.get("content", "")
    if not raw:
        raw = message.get("reasoning_content", "")
    if isinstance(raw, list):
        raw = "".join(str(item.get("text", item)) if isinstance(item, dict) else str(item) for item in raw)
    return str(raw), data.get("usage", {})


def parse_stage(raw: str) -> tuple[str, str]:
    for stage in ("READ_SOURCE", "RETURN_TARGET", "LOCATE", "MUTATE", "VERIFY", "RECOVER"):
        if f"CURRENT_STAGE={stage}" in raw.upper() or f"NEXT_STAGE={stage}" in raw.upper():
            return stage, "fixed-line"
    return "READ_SOURCE", "fallback"


def parse_bool(raw: str, field: str) -> bool | None:
    import re
    match = re.search(rf"{field}\s*=\s*(TRUE|FALSE)", raw, re.IGNORECASE)
    return None if not match else match.group(1).upper() == "TRUE"


def parse_checklist(raw: str) -> list[dict]:
    import re
    match = re.search(r"SOURCE_CHECKLIST\s*=\s*(\[[^\n]*\])", raw, re.IGNORECASE)
    if not match:
        return []
    try:
        value = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []
    return value if isinstance(value, list) else []


def merge_checklist(existing: list[dict], incoming: list[dict]) -> list[dict]:
    merged = [{**x, "evidence_steps": list(x.get("evidence_steps", []))} for x in existing]
    for item in incoming:
        if not isinstance(item, dict):
            continue
        key = str(item.get("id") or item.get("requirement") or "")
        if not key:
            continue
        evidence = list(item.get("evidence_steps", [])) if isinstance(item.get("evidence_steps"), list) else []
        found = next((x for x in merged if x.get("id") == key), None)
        if found is None:
            merged.append({"id": key, "requirement": str(item.get("requirement") or key), "confirmed": item.get("confirmed") is True and bool(evidence), "evidence_steps": evidence})
        else:
            found["confirmed"] = bool(found.get("confirmed")) or (item.get("confirmed") is True and bool(evidence))
            found["evidence_steps"] = list(dict.fromkeys(found.get("evidence_steps", []) + evidence))
    return merged[:20]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", action="append", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--instruction", default="")
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--end-step", type=int, default=10**9)
    parser.add_argument("--model", default="deepseek-v4-flash-vision-exp")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    args = parser.parse_args()
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY is required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    fixed_checklists: dict[str, list[dict]] = {}
    for trajectory in args.trajectory:
        rows = load_rows(trajectory)
        root = trajectory.parent
        for index in range(0, len(rows), max(1, args.stride)):
            row = rows[index]
            step_number = int(row.get("step_num", index) or index)
            if step_number < args.start_step or step_number > args.end_step:
                continue
            recent = rows[max(0, index - args.window + 1): index + 1]
            screenshot = root / str(row.get("screenshot_file", ""))
            ledger = task_ledger(rows[: index + 1])
            prompt = (f"You are a task-agnostic OSWorld stage judge. Return exactly two lines: "
                      f"CURRENT_STAGE={STAGES}; NEXT_STAGE={STAGES}. Then one short reason. "
                      "READ_SOURCE means acquiring required source facts; RETURN_TARGET means "
                      "facts are sufficient but the target app is not foreground/usable; LOCATE "
                      "means positioning the known target; MUTATE means changing business state; "
                      "VERIFY means checking the result; RECOVER means a tool or execution failure. "
                      "First report FOREGROUND_APP=SOURCE|TARGET|OTHER|UNCERTAIN. Then report "
                      "TARGET_REGION_VISIBLE=TRUE|FALSE, TARGET_REGION_EDITABLE=TRUE|FALSE, "
                      "FOCUS_BLOCKER=TRUE|FALSE, APP_EVIDENCE=..., and REGION_EVIDENCE=.... "
                      "Also return SOURCE_CHECKLIST=[{\"id\":\"fact-1\",\"requirement\":\"...\",\"confirmed\":false,\"evidence_steps\":[]}]. "
                      "Generate requirements from this task, mark confirmed only with current trajectory/screenshot evidence, "
                      "and put supporting step numbers in evidence_steps. "
                      "Do not infer completion from an agent claim alone; use action/screenshot evidence. "
                      f"Task: {args.instruction}\nTask ledger: {json.dumps(ledger, ensure_ascii=False)}\nRecent trajectory: {json.dumps(recent, ensure_ascii=False)}")
            try:
                raw, usage = ask(args.base_url, args.model, key, prompt, screenshot)
                stage, parse_mode = parse_stage(raw)
            except Exception as exc:
                raw, usage, stage, parse_mode = "", {}, "RECOVER", "request_error"
                error = repr(exc)
            else:
                error = None
            import re
            app_match = re.search(r"FOREGROUND_APP\s*=\s*(SOURCE|TARGET|OTHER|UNCERTAIN)", raw, re.IGNORECASE)
            checklist = parse_checklist(raw)
            key = str(trajectory)
            fixed_checklists[key] = merge_checklist(fixed_checklists.get(key, []), checklist)
            complete = bool(fixed_checklists[key]) and all(item.get("confirmed") is True and item.get("evidence_steps") for item in fixed_checklists[key])
            results.append({"trajectory": str(trajectory), "step": row.get("step_num", index), "stage": stage, "foreground_app": app_match.group(1).upper() if app_match else "UNCERTAIN", "target_region_visible": parse_bool(raw, "TARGET_REGION_VISIBLE"), "target_region_editable": parse_bool(raw, "TARGET_REGION_EDITABLE"), "focus_blocker": parse_bool(raw, "FOCUS_BLOCKER"), "source_checklist": fixed_checklists[key], "source_coverage_complete": complete, "ledger": ledger, "parse_mode": parse_mode, "raw": raw, "usage": usage, "error": error})
            time.sleep(0.05)
    args.out.write_text(json.dumps({"schema": "stage-judge-replay-v1", "model": args.model, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"records": len(results), "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
