#!/usr/bin/env python3
"""Semantic ProgressGate-Judge-v2 replay for saved OSWorld trajectories.

The judge is deliberately separate from the rule baseline and the online
Harness plugin.  It receives only a compact recent window and the latest
trajectory screenshot, then returns a short state decision.  It does not
execute actions or alter the original trajectory.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

STATES = {"OBSERVE", "EXECUTE", "RECOVER"}
SUBGOAL_STATES = {"PENDING", "READY", "LOCATING", "MUTATING", "VERIFYING", "COMPLETED", "BLOCKED"}
SUBGOAL_PROGRESS = {"PENDING": 0, "READY": 1, "LOCATING": 2, "MUTATING": 3, "VERIFYING": 4, "COMPLETED": 5, "BLOCKED": 6}
# Adapted from LongHorizon-Harness types.py/role_prompts.py (commit a1dd930):
# keep one routed state change, explicit acceptance criteria, dependencies and
# audit references.  This is the small inference-time subset; its Manager and
# training/runtime stack are intentionally not imported into OSWorld.
SUBGOAL_ROUTES = {"GUI", "CLI", "CLI+GUI"}


def _string_list(value: Any, limit: int = 12) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()][:limit]


def _target_values(value: Any, limit: int = 24) -> list[dict[str, str]]:
    """Normalize dynamic business targets without task-specific rules."""
    if not isinstance(value, list):
        return []
    result: list[dict[str, str]] = []
    for item in value[:limit]:
        if not isinstance(item, dict):
            continue
        target = str(item.get("target") or item.get("cell") or item.get("region") or "").strip()
        expected = str(item.get("expected_value") or item.get("value") or item.get("expected") or "").strip()
        if target and expected:
            result.append({"target": target[:300], "expected_value": expected[:800]})
    return result


def _normalize_subgoal(raw: Any, index: int) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    subgoal_id = str(raw.get("id") or raw.get("subgoal_id") or f"subgoal-{index + 1}").strip()
    title = str(raw.get("title") or raw.get("name") or raw.get("goal") or "").strip()
    if not subgoal_id or not title:
        return None
    status = str(raw.get("status") or "PENDING").upper()
    if status not in SUBGOAL_STATES:
        status = "PENDING"
    route = str(raw.get("route") or raw.get("owner") or "GUI").upper()
    if route not in SUBGOAL_ROUTES:
        route = "GUI"
    acceptance = _string_list(raw.get("acceptance_criteria") or raw.get("acceptance") or raw.get("criteria"))
    return {
        "id": subgoal_id,
        "title": title[:300],
        "task": str(raw.get("task") or raw.get("instruction") or title).strip()[:800],
        "route": route,
        "status": status,
        "target": str(raw.get("target") or raw.get("target_region") or "").strip()[:300],
        "expected": str(raw.get("expected") or raw.get("success_criteria") or "").strip()[:500],
        "expected_state": str(raw.get("expected_state") or raw.get("target_state") or "").strip()[:600],
        "acceptance_criteria": acceptance[:6],
        "depends_on": _string_list(raw.get("depends_on"), 12),
        "boundaries": _string_list(raw.get("boundaries") or raw.get("constraints"), 8),
        "allowed_changes": _string_list(raw.get("allowed_changes") or raw.get("permitted_changes"), 10),
        "preserve_constraints": _string_list(raw.get("preserve_constraints") or raw.get("preserve") or raw.get("keep_unchanged"), 10),
        "target_scope": _string_list(raw.get("target_scope") or raw.get("allowed_targets"), 16),
        "expected_values": _target_values(raw.get("expected_values") or raw.get("targets")),
        "allowed_actions": _string_list(raw.get("allowed_actions"), 10),
        "forbidden_actions": _string_list(raw.get("forbidden_actions"), 10),
        "recovery": _string_list(raw.get("recovery") or raw.get("recovery_actions"), 8),
        "blockers": _string_list(raw.get("blockers"), 8),
        "related_audit_reports": _string_list(raw.get("related_audit_reports") or raw.get("audit_refs"), 8),
        "related_audited_state": str(raw.get("related_audited_state") or "").strip()[:800],
        "evidence": _string_list(raw.get("evidence"), 8),
        "attempts": max(0, int(raw.get("attempts") or 0)),
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def image_data(row: dict[str, Any], root: Path) -> str | None:
    name = row.get("screenshot_file")
    if not name:
        return None
    path = root / str(name)
    if not path.is_file():
        return None
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def action_summary(row: dict[str, Any]) -> str:
    return str(row.get("action", ""))[:500]


def update_folded_memory(host: dict[str, Any], row: dict[str, Any]) -> None:
    """Keep the small MemGUI-style memory view without changing the agent API."""
    step = int(row.get("step_num") or 0)
    action = action_summary(row)
    record = {
        "step": step,
        "action": action[:240],
        "action_class": "input" if re.search(r"type|write|paste", action, re.I) else "navigation_or_control" if re.search(r"scroll|click|keypress|hotkey|move", action, re.I) else "other",
    }
    host["recent_step_record"] = record
    host["folded_action_history"] = [*(host.get("folded_action_history") or []), record][-12:]


def prompt_for(rows: list[dict[str, Any]], window: int, task_state_summary: str, task_instruction: str, persistent_state: dict[str, Any]) -> str:
    recent = rows[-window:]
    records = []
    for row in recent:
        records.append({
            "step": row.get("step_num"),
            "action": action_summary(row),
            "reasoning_or_response": str(row.get("response", ""))[-900:],
            "environment_info": row.get("info", {}),
        })
    return (
        "You are ProgressGate-Judge-v2 for a GUI agent. Judge the current state "
        "from the recent trajectory and screenshot. Return exactly one first line "
        "in this form: PHASE=ENVIRONMENT_PREP|NAVIGATION|BUSINESS_EXECUTION|RECOVERY "
        "STATE=OBSERVE|EXECUTE|RECOVER CONFIDENCE=0.00. "
        "Only BUSINESS_EXECUTION may output STATE=EXECUTE. Also output a second line "
        "TASK_STATE={...} with boolean fields instruction_understood, "
        "required_information_observed, target_application_ready, target_object_located, "
        "concrete_business_goal_available, recent_new_information, recent_business_progress, "
        "recent_navigation_only, recent_tool_failure, recent_execution_attempt, unresolved_blocker. "
        "Then optionally give one short reason. OBSERVE means information gathering "
        "is still useful; EXECUTE means a business-state mutation should happen now; "
        "RECOVER means a tool failure, repeated ineffective action, or execution without "
        "expected progress needs recovery. Environment preparation includes waking the VM, "
        "closing startup dialogs, opening files, and handling setup popups. Navigation "
        "includes switching sheets, scrolling, zooming, selecting a cell, or opening a menu. "
        "Those phases must remain OBSERVE while they are independently useful. However, "
        "navigation that is merely the final positioning step for an already-known business "
        "mutation must not veto EXECUTE. EXECUTE means the agent should stop broad inspection "
        "and begin the pending business mutation on the next turn; it does not require that "
        "the current action itself was a mutation. Do not choose coordinates and do not solve "
        "the task. If required_information_observed, target_application_ready, and "
        "concrete_business_goal_available are true, and the recent records mostly repeat "
        "already-confirmed structure without a new task fact, mark recent_new_information "
        "false and choose EXECUTE.\n\n"
        "Use the LongHorizon-style task contract and single-route subtask protocol: "
        "maintain one dominant state change at a time, do not bundle unrelated sheet "
        "edits, and do not switch to the next subtask until the current one has "
        "independent acceptance evidence. For every generated subgoal include route "
        "(GUI, CLI, or CLI+GUI), task, acceptance_criteria, depends_on, boundaries, "
        "blockers, and related_audit_reports. The Host owns status and completion; "
        "the model may propose a plan but cannot erase completed work or claim completion "
        "without evidence. Keep the active subgoal and its acceptance criteria visible "
        "even while the agent is only navigating toward its target. For a business "
        "mutation subgoal, provide a semantic target, expected_state, allowed_changes, "
        "preserve_constraints, allowed_actions, forbidden_actions, recovery, and "
        "completion criteria. Use expected_values only when the task explicitly "
        "requires exact text or exact cell values. Never invent a test value or ask "
        "the Executor to probe the workbook. Do not prescribe coordinates or a fixed "
        "click/scroll/drag sequence; the Executor chooses those from the current UI.\n\n"
        f"Task instruction: {task_instruction}\n"
        f"Task state summary (prior context, verify it rather than blindly trusting it): {task_state_summary}\n"
        f"Persistent progress state (carry forward confirmed facts and pending goal): {json.dumps(persistent_state, ensure_ascii=False)}\n\n"
        f"Recent records (last {window}):\n{json.dumps(records, ensure_ascii=False)}"
    )


def parse_judgment(text: str) -> dict[str, Any]:
    raw_text = str(text or "")
    fixed = re.search(r"PHASE\s*=\s*(ENVIRONMENT_PREP|NAVIGATION|BUSINESS_EXECUTION|RECOVERY).*?STATE\s*=\s*(OBSERVE|EXECUTE|RECOVER).*?CONFIDENCE\s*=\s*(0(?:\.\d+)?|1(?:\.0+)?)", text, re.I | re.S)
    if fixed:
        phase = fixed.group(1).upper()
        state = fixed.group(2).upper()
        if phase != "BUSINESS_EXECUTION" and state == "EXECUTE":
            state = "OBSERVE"
        task_state = {}
        state_match = re.search(r"TASK_STATE\s*=\s*(\{.*?\})", text, re.I | re.S)
        if state_match:
            try:
                task_state = json.loads(state_match.group(1))
            except json.JSONDecodeError:
                task_state = {}
        return {"phase": phase, "state": state, "confidence": float(fixed.group(3)), "task_state": task_state, "parse_mode": "fixed-line", "raw": raw_text[:12000]}
    json_match = re.search(r"\{.*?\}", text, re.S)
    if json_match:
        try:
            value = json.loads(json_match.group(0))
            state = str(value.get("state", "")).upper()
            if state in STATES:
                phase = str(value.get("phase", "")).upper()
                if phase not in {"ENVIRONMENT_PREP", "NAVIGATION", "BUSINESS_EXECUTION", "RECOVERY"}:
                    phase = "BUSINESS_EXECUTION" if state == "EXECUTE" else "NAVIGATION"
                if phase != "BUSINESS_EXECUTION" and state == "EXECUTE":
                    state = "OBSERVE"
                task_state = value.get("task_state", {})
                return {"phase": phase, "state": state, "confidence": float(value.get("confidence", 0.0)), "task_state": task_state, "parse_mode": "json", "raw": raw_text[:12000]}
        except (ValueError, TypeError):
            pass
    return {"phase": "NAVIGATION", "state": "OBSERVE", "confidence": 0.0, "task_state": {}, "parse_mode": "fallback", "raw": raw_text[:12000]}


def _extract_json_value(text: str, label: str) -> Any:
    """Extract a balanced JSON object/array after LABEL=, including nesting."""
    match = re.search(rf"{re.escape(label)}\s*=\s*", str(text or ""), re.I)
    if not match:
        return None
    source = str(text)[match.end():]
    start = next((i for i, char in enumerate(source) if char in "[{"), None)
    if start is None:
        return None
    opener = source[start]
    closer = "}" if opener == "{" else "]"
    depth = 0
    quoted = False
    escaped = False
    for index in range(start, len(source)):
        char = source[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(source[start:index + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _merge_subgoals(host: dict[str, Any], incoming: Any) -> None:
    """Merge a model-proposed plan without allowing it to erase Host state."""
    if not isinstance(incoming, list) or not incoming:
        return
    existing = {str(item.get("id")): dict(item) for item in host.get("subgoals", []) if isinstance(item, dict) and item.get("id")}
    for index, raw in enumerate(incoming):
        item = _normalize_subgoal(raw, index)
        if not item:
            continue
        subgoal_id = item["id"]
        old = existing.get(subgoal_id, {})
        status = item["status"]
        if old.get("status") == "COMPLETED":
            status = "COMPLETED"
        elif status == "COMPLETED":
            # A Judge claim is not independent completion evidence.
            status = "VERIFYING"
        elif old.get("status") in SUBGOAL_STATES and SUBGOAL_PROGRESS.get(old.get("status"), 0) > SUBGOAL_PROGRESS.get(status, 0):
            # A later fresh-context response may omit progress or repeat an
            # older status. It must not erase Host-owned verification/blocking
            # evidence or move a subgoal backwards.
            status = old["status"]
        evidence = list(dict.fromkeys([*(old.get("evidence") or []), *item["evidence"]]))[-8:]
        existing[subgoal_id] = {
            **old,
            **item,
            "status": status,
            "evidence": evidence,
            "attempts": max(item["attempts"], int(old.get("attempts") or 0)),
        }
    host["subgoals"] = list(existing.values())[:32]
    host["completed_subgoals"] = [x["id"] for x in host["subgoals"] if x.get("status") == "COMPLETED"]
    host["missing_subgoals"] = [x["id"] for x in host["subgoals"] if x.get("status") != "COMPLETED"]
    requested = str(host.get("requested_active_subgoal_id") or "")
    if requested and any(
        x["id"] == requested
        and x.get("status") != "COMPLETED"
        and all(dep in host["completed_subgoals"] for dep in x.get("depends_on", []))
        for x in host["subgoals"]
    ):
        host["active_subgoal_id"] = requested
    active = next((x for x in host["subgoals"] if x["id"] == host.get("active_subgoal_id")), None)
    if (
        not active
        or active.get("status") == "COMPLETED"
        or not all(dep in host["completed_subgoals"] for dep in active.get("depends_on", []))
    ):
        host["active_subgoal_id"] = next((
            x["id"] for x in host["subgoals"]
            if x.get("status") != "COMPLETED" and all(dep in host["completed_subgoals"] for dep in x.get("depends_on", []))
        ), "")


def _complete_evidence_backed_setup_subgoals(host: dict[str, Any]) -> None:
    """Close generic preparation goals only from Host-owned evidence.

    The Judge may propose a plan, but it cannot prove that a source was read
    or that a workbook is ready.  Those two facts come from the source-end
    evidence and the current target-application readiness evidence already
    maintained by the Host.
    """
    source_ready = bool(host.get("source_completion_evidence") or host.get("source_information_sufficient"))
    target_ready = bool(host.get("target_application_ready"))
    for item in host.get("subgoals", []):
        if item.get("status") in {"COMPLETED", "BLOCKED"}:
            continue
        text = " ".join(str(item.get(key, "")) for key in ("title", "target", "expected")).lower()
        is_source_setup = bool(re.search(r"source|memo|document|资料|阅读|read", text)) and not bool(re.search(r"repair|修复|修改", text))
        is_target_setup = bool(re.search(r"workbook|target application|open target|load target|工作簿|目标应用", text)) and not bool(re.search(r"repair|修复|修改", text))
        if source_ready and is_source_setup:
            item["status"] = "COMPLETED"
            item["evidence"] = list(dict.fromkeys([*(item.get("evidence") or []), "host-source-completion-evidence"]))[-8:]
        elif target_ready and is_target_setup:
            item["status"] = "COMPLETED"
            item["evidence"] = list(dict.fromkeys([*(item.get("evidence") or []), "host-target-ready-evidence"]))[-8:]
    host["completed_subgoals"] = [x["id"] for x in host.get("subgoals", []) if x.get("status") == "COMPLETED"]
    host["missing_subgoals"] = [x["id"] for x in host.get("subgoals", []) if x.get("status") != "COMPLETED"]
    active = next((x for x in host.get("subgoals", []) if x["id"] == host.get("active_subgoal_id")), None)
    if not active or active.get("status") == "COMPLETED" or not all(dep in host["completed_subgoals"] for dep in active.get("depends_on", [])):
        host["active_subgoal_id"] = next((
            x["id"] for x in host.get("subgoals", [])
            if x.get("status") not in {"COMPLETED", "BLOCKED"}
            and all(dep in host["completed_subgoals"] for dep in x.get("depends_on", []))
        ), "")


def advance_host_state(host: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    """Monotonic host-owned state; the Judge cannot clear readiness by itself."""
    task = decision.get("task_state") or {}
    raw = decision.get("raw", "")
    candidate: dict[str, Any] = {}
    value = _extract_json_value(raw, "PERSISTENT_STATE")
    if isinstance(value, dict):
        candidate = value
    if isinstance(candidate.get("task_contract"), dict):
        # LongHorizon keeps a stable contract separate from the round plan.
        # Preserve that separation while retaining the old string field for
        # backwards-compatible reports.
        contract = candidate["task_contract"]
        host["task_contract_fields"] = {
            "target_state": str(contract.get("target_state") or "").strip()[:800],
            "state_carrier": str(contract.get("state_carrier") or "").strip()[:400],
            "authoritative_inputs": _string_list(contract.get("authoritative_inputs"), 12),
            "persistence_boundary": str(contract.get("persistence_boundary") or "").strip()[:500],
            "acceptance_constraints": _string_list(contract.get("acceptance_constraints"), 12),
        }
        host["task_contract"] = json.dumps(host["task_contract_fields"], ensure_ascii=False, separators=(",", ":"))[:2400]
    elif isinstance(candidate.get("task_contract"), str) and candidate["task_contract"].strip():
        host["task_contract"] = candidate["task_contract"].strip()[:2400]
    host["requested_active_subgoal_id"] = str(candidate.get("active_subgoal_id") or "").strip()
    _merge_subgoals(host, candidate.get("subgoals"))
    facts = candidate.get("confirmed_facts", [])
    if isinstance(facts, list):
        host["confirmed_facts"] = list(dict.fromkeys(host["confirmed_facts"] + [str(x) for x in facts]))[-12:]
    if not host["pending_business_goal"] and (task.get("concrete_business_goal_available") or candidate.get("pending_business_goal")):
        host["pending_business_goal"] = str(candidate.get("pending_business_goal") or "pending business mutation")
    if task.get("target_object_located") and task.get("target_application_ready"):
        host["target_ready"] = True
    if candidate.get("target_ready") is True:
        host["target_ready"] = True
    if candidate.get("navigation_supports_goal") is True:
        host["navigation_supports_goal"] = True
    # This is an active condition, not a permanent latch: a later clean
    # window may resume execution after a recoverable tool failure.
    host["tool_failure_evidence"] = bool(
        task.get("recent_tool_failure") is True
        or task.get("unresolved_blocker") is True
    )
    # Host-owned readiness is enough to signal the next mutation; recent
    # navigation and the Judge's phase label are not vetoes.
    ready_for_mutation = (
        task.get("required_information_observed") is True
        and task.get("target_application_ready") is True
        and task.get("target_object_located") is True
        and task.get("concrete_business_goal_available") is True
        and task.get("recent_new_information") is False
        and not host.get("tool_failure_evidence")
    )
    if host["pending_business_goal"] and host["target_ready"] and ready_for_mutation:
        decision["state"] = "EXECUTE"
        decision["host_override"] = True
    _complete_evidence_backed_setup_subgoals(host)
    decision["host_state"] = dict(host)
    return decision


def judge(client: OpenAI, model: str, rows: list[dict[str, Any]], traj_root: Path, window: int, max_tokens: int, task_state_summary: str, task_instruction: str, persistent_state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_for(rows, window, task_state_summary, task_instruction, persistent_state) + '\nReturn a third line PERSISTENT_STATE={"confirmed_facts":[],"pending_business_goal":"","task_contract":{"target_state":"","state_carrier":"","authoritative_inputs":[],"persistence_boundary":"","acceptance_constraints":[]},"subgoals":[{"id":"subgoal-1","title":"...","task":"...","route":"GUI","status":"PENDING","target":"","target_scope":[],"expected":"","expected_values":[],"allowed_actions":[],"forbidden_actions":[],"recovery":[],"acceptance_criteria":[],"depends_on":[],"boundaries":[],"blockers":[],"related_audit_reports":[],"related_audited_state":""}],"active_subgoal_id":"","target_ready":false,"navigation_supports_goal":false}. Generate an ordered, short, generic subgoal queue from the task and evidence. Each round routes only one dominant state change. Never claim COMPLETED without independent verification evidence; preserve completed subgoals.'}]
    uri = image_data(rows[-1], traj_root)
    if uri:
        content.append({"type": "image_url", "image_url": {"url": uri}})
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_tokens=max_tokens,
        extra_body={"thinking": {"type": "disabled"}},
    )
    message = response.choices[0].message
    # Reasoning is not a decision.  Disable thinking above and only parse the
    # final assistant content so replay labels are not inferred from scratchpad.
    raw = message.content or ""
    usage = response.usage.model_dump() if response.usage else {}
    return parse_judgment(raw), usage


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectories", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_JUDGE_MODEL", "deepseek-v4-flash-vision-exp"))
    parser.add_argument("--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--task-state-summary", required=True, help="Short current task-state summary supplied to the semantic judge.")
    parser.add_argument("--task-instruction", required=True, help="Original task instruction supplied to the semantic judge.")
    parser.add_argument("--max-step", type=int, default=None, help="Only replay records up to this environment step.")
    parser.add_argument("--sample-every", type=int, default=10, help="Judge every N records; use 1 for every step.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args()
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        parser.error("DEEPSEEK_API_KEY is required")
    client = OpenAI(api_key=key, base_url=args.base_url)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for traj in args.trajectories:
        rows = load_rows(traj)
        if args.max_step is not None:
            rows = [row for row in rows if int(row.get("step_num", 0)) <= args.max_step]
        decisions = []
        persistent_state: dict[str, Any] = {
            "confirmed_facts": [],
            "task_contract": "",
            "task_contract_fields": {
                "target_state": "",
                "state_carrier": "",
                "authoritative_inputs": [],
                "persistence_boundary": "",
                "acceptance_constraints": [],
            },
            "pending_business_goal": "",
            "subgoals": [],
            "active_subgoal_id": "",
            "requested_active_subgoal_id": "",
            "completed_subgoals": [],
            "missing_subgoals": [],
            "target_ready": False,
            "navigation_supports_goal": False,
            "folded_action_history": [],
            "folded_ui_state": {},
            "recent_step_record": None,
        }
        for index in range(len(rows)):
            if index % max(1, args.sample_every) != 0 and index != len(rows) - 1:
                continue
            decision, usage = judge(client, args.model, rows[: index + 1], traj.parent, args.window, args.max_tokens, args.task_state_summary, args.task_instruction, persistent_state)
            update_folded_memory(persistent_state, rows[index])
            decision = advance_host_state(persistent_state, decision)
            task_view = decision.get("task_state") or {}
            persistent_state["folded_ui_state"] = {
                **(persistent_state.get("folded_ui_state") or {}),
                "foreground_app": task_view.get("foreground_app", "UNCERTAIN"),
                "target_application_ready": bool(task_view.get("target_application_ready")),
                "target_region_visible": bool(task_view.get("target_region_visible")),
                "target_region_editable": bool(task_view.get("target_region_editable")),
                "focus_blocker": bool(task_view.get("focus_blocker")),
                "last_observed_step": rows[index].get("step_num", index + 1),
            }
            decisions.append({"step": rows[index].get("step_num", index + 1), **decision, "usage": usage})
            if args.sleep:
                time.sleep(args.sleep)
        payload = {
            "version": "progress-gate-judge-v2-replay",
            "trajectory": str(traj),
            "model": args.model,
            "window": args.window,
            "sample_every": args.sample_every,
            "task_state_summary": args.task_state_summary,
            "task_instruction": args.task_instruction,
            "final_persistent_state": persistent_state,
            "max_step": args.max_step,
            "records": len(rows),
            "judged_records": len(decisions),
            "decisions": decisions,
        }
        output = args.output_dir / f"{traj.parent.parent.name}_judge_v2.json"
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        counts = {state: sum(item["state"] == state for item in decisions) for state in sorted(STATES)}
        first = {state: next((item["step"] for item in decisions if item["state"] == state), None) for state in sorted(STATES)}
        print(json.dumps({"trajectory": str(traj), "counts": counts, "first": first, "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
