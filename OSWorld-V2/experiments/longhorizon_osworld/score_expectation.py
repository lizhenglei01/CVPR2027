"""Blind, task-text-only forecast helpers for likely score-bearing outcomes."""

from __future__ import annotations

import json
import re
from typing import Any


def build_score_expectation_prompt(task_instruction: str) -> str:
    return (
        "你是 LongHorizon-Harness 的任务规划 Manager。任务尚未开始，只根据下面的原始任务说明，"
        "预测哪些彼此可区分的用户可见结果可能影响任务得分。不要执行任务。"
        "不要查找或假设评分代码、隐藏答案、历史运行、对话记录或外部资料。"
        "将结果与保持不变的约束分开；无法判断时标为不确定。"
        "预测项必须尽量细到一个可独立完成、可独立从界面或文件状态核验的最终结果："
        "如果任务要求两个不同对象分别达到各自目标，或要求两个可分别完成的状态变化，必须拆成不同预测项；"
        "不得把多个对象、多个目标或先后可分别确认的结果合并成一个预测项。"
        "但不要把一次结果拆成点击、选择、拖动等执行动作，也不要把同一对象同一最终状态的描述重复拆分。"
        "先逐项列出原任务中可分别验收的结果，再判断哪些可能影响得分；无法判断的独立结果放入 uncertain_parts。"
        "不要猜具体分值，也不要把每条指令都当成独立计分项。\n\n"
        "只返回 JSON：{\"likely_score_bearing_parts\":[{\"part\":\"...\","
        "\"why_likely_scored\":\"...\",\"observable_completion\":\"...\","
        "\"confidence\":\"high|medium|low\"}],\"preservation_constraints\":[\"...\"],"
        "\"uncertain_parts\":[\"...\"]}\n\n"
        "原始任务说明：\n" + str(task_instruction)
    )


def parse_json_object(raw: str) -> dict[str, Any] | None:
    candidates = [str(raw or "")]
    text = candidates[0]
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{"): text.rfind("}") + 1])
    for candidate in reversed(candidates):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def normalize_score_expectation(parsed: dict[str, Any] | None) -> dict[str, Any]:
    """Assign stable run-local IDs without introducing task-specific labels."""
    parsed = parsed if isinstance(parsed, dict) else {}
    raw_parts = parsed.get("likely_score_bearing_parts")
    parts: list[dict[str, str]] = []
    if isinstance(raw_parts, list):
        for item in raw_parts:
            if not isinstance(item, dict):
                continue
            part = str(item.get("part") or "").strip()
            if not part:
                continue
            confidence = str(item.get("confidence") or "low").lower()
            if confidence not in {"high", "medium", "low"}:
                confidence = "low"
            parts.append({
                "part_id": f"P{len(parts) + 1:02d}",
                "part": part[:800],
                "why_likely_scored": str(item.get("why_likely_scored") or "")[:1200],
                "observable_completion": str(item.get("observable_completion") or "")[:1200],
                "confidence": confidence,
            })
    constraints = parsed.get("preservation_constraints")
    uncertain = parsed.get("uncertain_parts")
    return {
        "schema_version": 1,
        "prediction_source": "manager_task_instruction_only",
        "likely_score_bearing_parts": parts,
        "preservation_constraints": [str(x)[:800] for x in constraints if str(x).strip()][:30]
        if isinstance(constraints, list) else [],
        "uncertain_parts": [str(x)[:800] for x in uncertain if str(x).strip()][:30]
        if isinstance(uncertain, list) else [],
    }


def format_manager_expectation_context(profile: dict[str, Any] | None) -> str:
    if not isinstance(profile, dict) or not profile.get("likely_score_bearing_parts"):
        return ""
    visible_profile = {
        key: profile.get(key)
        for key in (
            "schema_version", "prediction_source", "likely_score_bearing_parts",
            "preservation_constraints", "uncertain_parts",
        )
        if key in profile
    }
    return (
        "任务开始前的盲预测（仅由 Manager 根据原始任务说明形成，不是官方评分规则或已知答案）：\n"
        + json.dumps(visible_profile, ensure_ascii=False, indent=2)
        + "\n规划时必须把每轮当前目标映射到零个或多个 part_id；仅当本轮直接尝试改变该预测结果时，"
        "SUBTASK_PHASE 才标为 score_bearing_attempt。阅读/导航等步骤标为 observation 或 preparation；"
        "检查已做结果标为 verification；保存标为 save；其他情况标为 other。"
        "同一个 part 可以跨多个语义步骤完成，不要求一个 Manager 轮次完成整个 part。"
        "part_id 只是跨轮次关联同一预测结果的标签，不是语义游标的父步骤。"
        "观察、编辑、核验等 Manager 子任务分别建立并审核自己的语义步骤；可以关联同一个 part_id，"
        "但一个步骤通过后就关闭该语义步骤，不要因此把后续不同任务挂到它下面。"
        "不要由 Manager 判断或标记某个预测 part 是否整体完成；这个完成判断由任务监督器结合累计轨迹和当前证据独立作出。"
        "这些字段只帮助监督器知道本轮在处理哪个预测结果以及处于哪类阶段，不用于标记该预测结果整体完成；整体完成由监督器根据累计证据独立判断。"
        "在每轮 Manager 计划中、最终路由行之前另起两行，严格输出：\n"
        "EXPECTED_PART_IDS=[\"P01\"]（无对应项时写 []）\n"
        "SUBTASK_PHASE=observation|preparation|score_bearing_attempt|verification|save|other\n"
        "只引用上面存在的 part_id；不要为了触发复核而把观察步骤说成得分尝试。"
    )


def parse_plan_expectation_mapping(plan_text: str, profile: dict[str, Any] | None) -> dict[str, Any]:
    valid_ids = {
        str(item.get("part_id"))
        for item in (profile or {}).get("likely_score_bearing_parts", [])
        if isinstance(item, dict) and item.get("part_id")
    }
    ids_match = re.search(r"(?im)^\s*EXPECTED_PART_IDS\s*=\s*(\[[^\n]*\])\s*$", plan_text or "")
    ids: list[str] = []
    if ids_match:
        try:
            raw_ids = json.loads(ids_match.group(1))
        except json.JSONDecodeError:
            raw_ids = []
        if isinstance(raw_ids, list):
            ids = list(dict.fromkeys(str(item) for item in raw_ids if str(item) in valid_ids))
    phase_match = re.search(r"(?im)^\s*SUBTASK_PHASE\s*=\s*([a-z_]+)\s*$", plan_text or "")
    phase = phase_match.group(1).lower() if phase_match else "unlabeled"
    allowed = {"observation", "preparation", "score_bearing_attempt", "verification", "save", "other"}
    if phase not in allowed:
        phase = "unlabeled"
    progress_match = re.search(r"(?im)^\s*EXPECTED_PART_PROGRESS\s*=\s*(step|complete)\s*$", plan_text or "")
    part_progress = progress_match.group(1).lower() if progress_match else "unlabeled"
    return {
        "expected_part_ids": ids,
        "subtask_phase": phase,
        "expected_part_progress": part_progress,
        # Part completion is adjudicated by the task supervisor, not Manager.
        # Continue parsing the old field for backward-compatible run analysis,
        # but it is not required for a valid association.
        "mapping_present": bool(ids_match and phase_match),
        "unknown_part_ids_ignored": bool(ids_match and not ids_match.group(1).strip() == "[]" and not ids),
    }


def score_scalar(snapshot: Any) -> float | None:
    """Read a generic aggregate numeric score without inspecting evaluator logic."""
    if isinstance(snapshot, bool):
        return None
    if isinstance(snapshot, (int, float)):
        return float(snapshot)
    if isinstance(snapshot, dict):
        for key in ("score", "normalized_score", "reward"):
            if key in snapshot:
                value = score_scalar(snapshot[key])
                if value is not None:
                    return value
        values = [score_scalar(value) for value in snapshot.values()]
        values = [value for value in values if value is not None]
        return values[0] if len(values) == 1 else None
    return None
