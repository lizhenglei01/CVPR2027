"""Score-gated application save, separate from QEMU round snapshots."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from experiments.longhorizon_osworld.score_expectation import parse_plan_expectation_mapping


def application_save_decision(
    *, plan_text: str, subtask_score: dict[str, Any], score_expectation_profile: dict[str, Any] | None
) -> tuple[bool, str, dict[str, Any]]:
    """Save only after a completed, predicted score-bearing subtask is audited PASS."""
    mapping = parse_plan_expectation_mapping(plan_text, score_expectation_profile)
    status = str(subtask_score.get("status") or "UNKNOWN").upper()
    target_status = str(subtask_score.get("target_status") or "UNKNOWN").upper()
    preserved = str(subtask_score.get("preserved_constraints") or "UNKNOWN").upper()

    if not mapping["expected_part_ids"]:
        return False, "no_predicted_score_part", mapping
    if mapping["subtask_phase"] != "score_bearing_attempt":
        return False, "not_score_bearing_attempt", mapping
    if mapping["expected_part_progress"] != "complete":
        return False, "predicted_part_not_complete", mapping
    if status != "PASS" or target_status != "PASS" or preserved != "PASS":
        return False, "subtask_not_fully_passed", mapping
    return True, "audited_score_bearing_target_complete", mapping


async def save_application_state_if_eligible(
    *,
    env: Any,
    round_index: int,
    plan_text: str,
    subtask_score: dict[str, Any],
    score_expectation_profile: dict[str, Any] | None,
    workspace: str | Path,
    enabled: bool = True,
) -> dict[str, Any]:
    """Conditionally send Ctrl+S and record evidence; never claim persistence verified."""
    should_save, reason, mapping = application_save_decision(
        plan_text=plan_text,
        subtask_score=subtask_score,
        score_expectation_profile=score_expectation_profile,
    )
    if not enabled:
        should_save, reason = False, "application_save_disabled"
    record: dict[str, Any] = {
        "round_index": int(round_index),
        "decision": "save" if should_save else "skip",
        "reason": reason,
        "score_mapping": mapping,
        "subtask_status": subtask_score.get("status"),
        "target_status": subtask_score.get("target_status"),
        "preserved_constraints": subtask_score.get("preserved_constraints"),
        "persistence_verified": False,
        "event_at": datetime.now().astimezone().isoformat(),
    }
    if should_save:
        try:
            controller = env.desktop_env.controller
            await asyncio.to_thread(
                controller.execute_action,
                {"action_type": "HOTKEY", "parameters": {"keys": ["ctrl", "s"]}},
            )
            record["status"] = "hotkey_sent"
            await asyncio.sleep(0.8)
            screenshot = await env.screenshot()
            round_dir = Path(workspace) / "round_checkpoints" / f"round_{int(round_index):03d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            screenshot_path = round_dir / "after_score_gated_save.png"
            screenshot_path.write_bytes(bytes(screenshot or b""))
            record["screenshot"] = str(screenshot_path)
        except Exception as exc:  # save failure is evidence, not a task-loop failure
            record["status"] = "save_attempt_failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
    else:
        record["status"] = "skipped"

    event_path = Path(workspace) / "round_checkpoints" / "events.jsonl"
    event_path.parent.mkdir(parents=True, exist_ok=True)
    with event_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
    return record
