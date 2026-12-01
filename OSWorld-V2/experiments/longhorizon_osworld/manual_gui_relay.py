"""人工中转 GUI 执行器。

该适配器把每次 Executor 请求保存为本地截图和 JSON，等待操作者写入
response.json 后执行一个原子 GUI 动作，再把结果交回 LongHorizon-Harness。
它用于验证 Manager/Auditor 闭环，不伪装成视觉模型。
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sys
import time
import uuid
from pathlib import Path

from PIL import Image
from desktop_env.actions import KEYBOARD_KEYS

from lh_harness.types import EpisodeBudget, EpisodeResult
from lh_harness.auditor_agent import infer_report_status
from lh_harness.role_prompts import MANAGER_NEXT_GUI, parse_role_manager_next_step
from experiments.longhorizon_osworld.codex_relay_backend import CodexRelayBackend
from experiments.longhorizon_osworld.semantic_progress import (
    SemanticProgressLedger,
    bind_codex_approved_substep,
    bind_codex_approved_active_substep,
    extract_current_replan_reason,
    extract_plan_current_goal,
    extract_step_id,
    manager_gui_route_is_invalid,
    reconcile_manager_step,
)
from experiments.longhorizon_osworld.reading_progress import (
    ReadingProgressLedger,
    enforce_reading_completion_review,
    parse_review_control,
    scope_for_step,
    step_context_from_prompt,
)
from experiments.longhorizon_osworld.skill_runtime import (
    build_skill_match_candidates,
    build_skill_match_prompt,
    current_skill_query,
    parse_skill_match_decision,
    render_skill_context,
    retrieve_skill_hints,
)

from experiments.longhorizon_osworld.safe_gui_actions import (
    ActionContractError,
    geometry_violations,
    move_object_safe_start_region,
    parse_contract,
    validate_drag_from_to,
)


def _screenshot_failure_reason(env) -> str:
    controller = getattr(getattr(env, "desktop_env", None), "controller", None)
    diagnostic = getattr(controller, "last_screenshot_diagnostic", None)
    return str(diagnostic or "截图重试后仍不可用")


def _extract_json_object(text: object) -> dict[str, object] | None:
    """Extract a JSON object from a model response, including fenced JSON."""
    raw = str(text or "").strip()
    candidates = [raw]
    if "{" in raw and "}" in raw:
        candidates.append(raw[raw.find("{"):raw.rfind("}") + 1])
    for candidate in reversed(candidates):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _parse_semantic_step_judgment(text: object, expected_step_id: str) -> dict[str, str] | None:
    """Accept only a complete, correctly-bound Codex gate decision."""
    payload = _extract_json_object(text)
    if not isinstance(payload, dict):
        return None
    decision = str(payload.get("decision") or "").strip().upper()
    step_id = str(payload.get("current_step_id") or "").strip()
    reason = str(payload.get("reason") or "").strip()
    if decision not in {"ALLOW_SUBSTEP", "REJECT", "UNCERTAIN"}:
        return None
    if step_id != str(expected_step_id) or not reason:
        return None
    return {"decision": decision, "current_step_id": step_id, "reason": reason[:1000]}


def _manager_gate_evidence(plan_text: str) -> str:
    """Extract only the current plan fields needed for a semantic gate check."""
    labels = ("任务", "验收标准", "边界", "步骤路线", "执行细化说明")
    stop_labels = (
        *labels, "当前执行步骤", "当前步骤ID", "相关审计报告", "相关已审计状态",
        "COVERAGE_SCOPE_ID", "COVERAGE_OBJECT_TYPES", "COVERAGE_COMPLETION",
        "COVERAGE_PRESERVE", "下一步",
    )
    excerpts: list[str] = []
    for label in labels:
        match = re.search(rf"(?ims)^\s*{re.escape(label)}\s*[:：]\s*(.+?)(?=^\s*(?:{'|'.join(map(re.escape, stop_labels))})\s*[:：=]|\Z)", plan_text)
        if match and match.group(1).strip():
            excerpts.append(f"{label}: {match.group(1).strip()[:1600]}")
    return "\n".join(excerpts)[:5000]


def _manager_plan_is_observation_only(text: str) -> bool:
    """Detect a plan that describes discovery but no target modification."""

    raw = str(text or "").lower()
    focus_parts = []
    for heading in ("任务", "当前执行步骤"):
        match = re.search(
            rf"(?ms)^\s*{re.escape(heading)}\s*[:：]\s*(.*?)(?=^\s*(?:验收标准|相关审计报告|相关已审计状态|边界|执行细化说明|下一步)\s*[:：]|\Z)",
            raw,
        )
        if match:
            focus_parts.append(match.group(1))
    focus = "\n".join(focus_parts) or raw
    # Negative constraints such as “不进行修复/不得修改” must not make an
    # observation-only step look actionable.
    focus = focus.split("coverage_scope_id", 1)[0]
    focus = re.sub(r"不得[^\n。；;]*", "", focus)
    focus = re.sub(r"不(?:进行|得|要|可)?\s*(?:修复|修改|移动|调整|处理)", "", focus)
    observation_markers = (
        "定位并审计", "定位并检查", "扫描", "枚举", "候选清单", "视觉审计",
        "仅确认", "只定位", "inspect", "enumerate", "audit", "discover",
    )
    modification_markers = (
        "移动", "拖动", "调整", "修改", "关闭", "删除", "输入", "保存",
        "move", "drag", "adjust", "edit", "close", "delete", "type", "resize",
    )
    return any(marker in focus for marker in observation_markers) and not any(
        marker in focus for marker in modification_markers
    )


def _crop_plan_candidates(
    source: Path,
    output_dir: Path,
    plan: dict[str, object],
) -> list[Path]:
    """Crop model-proposed evidence regions with generic visual context padding."""
    candidates = plan.get("candidates")
    if not isinstance(candidates, list) or not source.exists():
        return []
    try:
        with Image.open(source) as image:
            width, height = image.size
            output_dir.mkdir(parents=True, exist_ok=True)
            paths: list[Path] = []
            for index, item in enumerate(candidates[:8], start=1):
                if not isinstance(item, dict):
                    continue
                bbox = item.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                try:
                    x1, y1, x2, y2 = [float(value) for value in bbox]
                except (TypeError, ValueError):
                    continue
                if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
                    x1, x2 = x1 * width, x2 * width
                    y1, y2 = y1 * height, y2 * height
                if x2 <= x1 or y2 <= y1:
                    continue
                # The crop is evidence context, not an action boundary.  Add
                # proportional padding so surrounding relationships remain visible.
                pad_x = max(12.0, min(width * 0.12, (x2 - x1) * 0.25))
                pad_y = max(12.0, min(height * 0.12, (y2 - y1) * 0.25))
                left = max(0, int(x1 - pad_x))
                top = max(0, int(y1 - pad_y))
                right = min(width, int(x2 + pad_x))
                bottom = min(height, int(y2 + pad_y))
                if right <= left or bottom <= top:
                    continue
                path = output_dir / f"candidate_{index:02d}.png"
                image.crop((left, top, right, bottom)).save(path)
                paths.append(path)
            return paths
    except (OSError, ValueError):
        return []


def _render_candidate_audit(text: str, plan: dict[str, object]) -> tuple[str, dict[str, object] | None]:
    """Render a structured second-stage audit while preserving raw model text."""
    payload = _extract_json_object(text)
    if not payload:
        return text, payload
    rows = payload.get("candidate_results")
    if not isinstance(rows, list):
        rows = payload.get("candidates")
    if not isinstance(rows, list):
        return text, payload
    expected = [
        str(item.get("id"))
        for item in plan.get("candidates", [])
        if isinstance(item, dict) and item.get("id")
    ]
    by_id = {
        str(item.get("id")): item
        for item in rows
        if isinstance(item, dict) and item.get("id")
    }
    lines = ["## 逐候选审计结果"]
    for candidate_id in expected:
        item = by_id.get(candidate_id)
        if item is None:
            lines.append(f"- {candidate_id}: UNKNOWN；第二阶段未返回该候选的独立判断。")
            continue
        status = str(item.get("status") or item.get("result") or "UNKNOWN").upper()
        if status not in {"PASS", "FAIL", "UNKNOWN"}:
            status = "UNKNOWN"
        issue = str(item.get("issue") or item.get("finding") or "无额外问题描述").strip()
        evidence = str(item.get("evidence") or "未提供证据").strip()
        lines.append(f"- {candidate_id}: {status}；{issue}；证据：{evidence}")
    uncovered = str(payload.get("uncovered_scope") or payload.get("coverage_check") or "").strip()
    if uncovered:
        lines.append(f"\n覆盖复核：{uncovered}")
    overall = str(payload.get("overall") or payload.get("summary") or "").strip()
    if overall:
        lines.append(f"\n总体结论：{overall}")
    return "\n".join(lines), payload


def _wrap_visual_audit_for_harness(
    report: str,
    structured: dict[str, object] | None,
) -> str:
    """Add the HOr control header without changing the Skill report.

    The exact visual Skill deliberately returns candidate JSON only.  HOr's
    outer auditor protocol additionally requires three control lines.  Keep
    that protocol translation at the adapter boundary so the Skill prompt and
    its visual evidence remain byte-for-byte unchanged.
    """
    text = str(report or "").strip()
    if not structured:
        return text
    rows = structured.get("candidates")
    if not isinstance(rows, list) or not rows:
        return text
    statuses = {
        str(item.get("result") or item.get("status") or "UNKNOWN").upper()
        for item in rows
        if isinstance(item, dict)
    }
    has_failure = "FAIL" in statuses
    has_unknown = "UNKNOWN" in statuses
    status = "incomplete" if has_failure or has_unknown else "complete"
    integrity = "clean" if all(
        isinstance(item, dict) and str(item.get("evidence") or "").strip()
        for item in rows
    ) else "suspect"
    contract = "unknown" if has_failure or has_unknown else "aligned"
    header = f"状态: {status}\n完整性: {integrity}\n契约审计: {contract}"
    if text.startswith("状态:"):
        return text
    return f"{header}\n\n{text}".strip()


def _round_index_from_prompt(prompt: str, fallback: int) -> int:
    for pattern in (
        r"(?im)^\s*当前任务管理轮次\s*[:=：]\s*(\d+)",
        r"(?im)^\s*Round budget:\s*current=(\d+)",
    ):
        match = re.search(pattern, str(prompt or ""))
        if match:
            return int(match.group(1))
    return max(1, int(fallback))


class ManualPromptRelayAdapter:
    """把任意 HOr 角色的模型请求转成可人工处理的本地中转请求。"""

    def __init__(
        self,
        *,
        workspace: Path,
        role: str,
        poll_seconds: float = 0.5,
        backend: CodexRelayBackend | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.role = role
        self.relay_dir = self.workspace / "manual_relay" / role
        self.poll_seconds = max(0.1, float(poll_seconds))
        self.backend = backend
        self._sequence = 0
        self._semantic_progress_path = self.workspace / "semantic_progress.json"
        self._semantic_route_path = self.workspace / "semantic_route.json"
        self._reading_progress_path = self.workspace / "reading_progress.json"

    def _reading_scope(self, prompt: str) -> tuple[str, str]:
        progress = SemanticProgressLedger.load(self._semantic_progress_path)
        active = progress.active_step()
        if active:
            # Keep content evidence with its parent objective across local
            # child steps so a later child does not lose earlier discoveries.
            return scope_for_step(str(active.get("step_id") or ""), str(active.get("goal") or "")), str(active.get("goal") or "")
        step_id, goal = step_context_from_prompt(prompt)
        if not goal:
            goal = extract_plan_current_goal(prompt)
        return scope_for_step(step_id, goal), goal

    def _reading_context(self, role: str, prompt: str) -> tuple[str, str, str]:
        scope_id, goal = self._reading_scope(prompt)
        ledger = ReadingProgressLedger.load(self._reading_progress_path)
        return scope_id, goal, ledger.render_context(scope_id, role=role)

    @staticmethod
    def _manager_round_number(prompt: str, fallback: int) -> int:
        for pattern in (
            r"(?im)^\s*当前任务管理轮次\s*[:=：]\s*(\d+)",
            r"(?im)^\s*Round budget:\s*current=(\d+)",
        ):
            match = re.search(pattern, str(prompt or ""))
            if match:
                return int(match.group(1))
        return max(1, int(fallback))

    def _inject_semantic_cursor(self, prompt: str) -> str:
        progress = SemanticProgressLedger.load(self._semantic_progress_path)
        return (
            str(prompt).rstrip()
            + "\n\nHarness 持久语义步骤游标（权威进度，不是建议）：\n"
            + progress.manager_context()
            + "\nManager 必须沿用当前未完成步骤；若存在尚未通过审核的活动小步骤，必须继续或修正该小步骤并复用其 ID；"
            "该小步骤须由 Auditor 或监督器独立审核通过后，才可分配新 ID。不得重新发布已审核通过的步骤。"
            "每个新小步骤必须只包含一个执行点：一个明确目标对象/位置上的一项操作及一个可从界面观察的验收结果。"
            "如果原任务涉及多个句子、段落、单元格、文件或记录，必须逐个目标拆分；禁止把‘全部处理’、‘全文完成’等多个目标塞进一个小步骤。"
            "小步骤应写清目标定位、具体动作、预期可见变化和需保持不变的条件；避免‘继续完善’、‘检查一下’等无法直接操作或验收的描述。"
            "Supervisor 每轮只核验当前这个执行点；通过后才由下一轮 Manager 领取下一个未完成点。"
            "如需替换当前未完成步骤，必须输出 REPLACE_CURRENT_STEP: 原因，并保持原步骤 ID；"
            "如需重新打开已完成步骤，必须输出 REOPEN_COMPLETED_STEP: 原因。"
            "GUI 计划必须输出‘当前步骤ID: <游标给出的 ID>’。任务监督器会在派发前独立核对原题、计划和游标；被拒绝的计划不会派发给 Executor，并会要求 Manager 当轮修正。"
        )

    def _reconcile_manager_output(self, text: str, prompt: str) -> tuple[str, dict[str, object] | None]:
        if parse_role_manager_next_step(text) != MANAGER_NEXT_GUI:
            return text, None
        progress = SemanticProgressLedger.load(self._semantic_progress_path)
        round_index = self._manager_round_number(prompt, self._sequence)
        rewritten, proposal = reconcile_manager_step(progress, text, round_index=round_index)
        proposal = dict(proposal)
        if proposal.get("accepted"):
            step = proposal.get("step") or {}
            self._semantic_route_path.write_text(
                json.dumps(
                    {
                        "steps": [{
                            "step_id": str(step.get("step_id") or ""),
                            "goal": str(step.get("goal") or ""),
                            "completion_criteria": "Supervisor independent PASS, integrity clean, and no explicit contract violation",
                        }],
                        "current_index": 0,
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            progress.save(self._semantic_progress_path)
        return rewritten, proposal

    async def _reconcile_manager_output_with_codex(
        self,
        text: str,
        prompt: str,
        *,
        screenshot_path: Path,
        timeout_seconds: float,
        request_id: str,
    ) -> tuple[str, dict[str, object] | None, dict[str, str] | None]:
        """Use Codex to distinguish a valid substep from a cursor regression.

        The local cursor still owns advancement. A changed same-ID goal or the
        next sequential ID can be sent for semantic review as a child step;
        an approved child retains the parent cursor and is routed to Executor
        and Auditor as the local target.
        """
        rewritten, proposal = self._reconcile_manager_output(text, prompt)
        progress = SemanticProgressLedger.load(self._semantic_progress_path)
        active = progress.active_step()
        proposed_goal = extract_plan_current_goal(text)
        requested_id = extract_step_id(text)
        current_substep = active.get("current_substep") if isinstance(active, dict) else None

        # An existing child step is the common continuation path. Always ask
        # Codex whether a same-ID Manager plan still pursues that child goal;
        # do not let a character-similarity threshold accept or reject it.
        if isinstance(current_substep, dict):
            child_id = str(current_substep.get("step_id") or "")
            if requested_id != child_id:
                rejected = manager_gui_route_is_invalid(
                    text,
                    f"当前活动小步骤 ID 是 {child_id}，Manager 输出 {requested_id or '未提供'}；"
                    "步骤编号仍由 Harness 严格校验，必须沿用当前 ID。",
                )
                proposal = dict(proposal or {})
                proposal.update({
                    "accepted": False,
                    "reason": "active_substep_id_mismatch",
                    "step": active,
                    "active_substep": current_substep,
                    "proposed_goal": proposed_goal,
                })
                return rejected, proposal, None
            if self.backend is None:
                # Preserve compatibility for manual relay mode; only the
                # Codex-backed path replaces lexical goal matching.
                return rewritten, proposal, None
            if not proposed_goal:
                rejected = manager_gui_route_is_invalid(
                    text, f"当前小步骤 {child_id} 的计划缺少可解析的当前目标。"
                )
                proposal = dict(proposal or {})
                proposal.update({
                    "accepted": False,
                    "reason": "missing_current_step",
                    "step": active,
                    "active_substep": current_substep,
                })
                return rejected, proposal, None
            judge_prompt = (
                "你是 Harness 的语义步骤续接审核器。判断 Manager 的新表述是否仍在推进或修正同一个未完成小步骤。"
                "必须理解语义，不比较字面相似度；不得因为换了措辞就拒绝。也不得允许跳到父目标之外的后续任务、"
                "已完成目标或无关目标。若证据不足，返回 UNCERTAIN。\n\n"
                f"父级目标：{active.get('goal', '')}\n"
                f"当前未完成小步骤 ID：{child_id}\n"
                f"当前小步骤目标：{current_substep.get('goal', '')}\n"
                f"Manager 本轮计划目标：{proposed_goal}\n\n"
                "Manager 计划中的验收、边界和路线：\n"
                f"{_manager_gate_evidence(text) or '(无额外字段)'}\n\n"
                "若新目标与当前小步骤是同一目标的继续、澄清或合理纠正，且没有越过依赖，返回 ALLOW_SUBSTEP；"
                "若改做其他目标、跳过当前未完成目标或违反边界，返回 REJECT。只返回 JSON："
                '{"decision":"ALLOW_SUBSTEP|REJECT|UNCERTAIN",'
                f'"current_step_id":"{child_id}","reason":"简短说明"}}'
            )
            try:
                result = await self.backend.request(
                    role="semantic_step_judge",
                    prompt=judge_prompt,
                    image_paths=[screenshot_path] if screenshot_path.exists() else [],
                    request_id=f"{request_id}_semantic_cursor",
                    timeout_seconds=max(1.0, float(timeout_seconds)),
                )
                judgment = _parse_semantic_step_judgment(result.get("text"), child_id)
            except Exception as exc:  # noqa: BLE001 - fail closed on judge transport errors
                judgment = {
                    "decision": "UNCERTAIN",
                    "current_step_id": child_id,
                    "reason": f"Codex 语义审核未完成：{type(exc).__name__}: {exc}",
                }
            if judgment is None:
                judgment = {
                    "decision": "UNCERTAIN",
                    "current_step_id": child_id,
                    "reason": "Codex 没有返回可验证的结构化语义判断。",
                }
            if judgment["decision"] == "ALLOW_SUBSTEP":
                accepted_text, accepted = bind_codex_approved_active_substep(
                    progress,
                    text,
                    proposed_goal,
                    requested_id=requested_id,
                    round_index=self._manager_round_number(prompt, self._sequence),
                    reason=judgment["reason"],
                )
                if accepted.get("accepted"):
                    step = accepted.get("step") or {}
                    self._semantic_route_path.write_text(
                        json.dumps(
                            {
                                "steps": [{
                                    "step_id": child_id,
                                    "goal": proposed_goal,
                                    "completion_criteria": "Supervisor independent PASS, integrity clean, and no explicit contract violation",
                                }],
                                "current_index": 0,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ) + "\n",
                        encoding="utf-8",
                    )
                    progress.save(self._semantic_progress_path)
                    accepted["semantic_judgment"] = judgment
                    return accepted_text, accepted, judgment
                return accepted_text, accepted, judgment

            rejected = manager_gui_route_is_invalid(
                text,
                f"Codex 对当前小步骤 {child_id} 的语义判断为 {judgment['decision']}：{judgment['reason']}",
            )
            proposal = dict(proposal or {})
            proposal["accepted"] = False
            proposal["reason"] = "codex_semantic_cursor_rejected"
            proposal["step"] = active
            proposal["active_substep"] = current_substep
            proposal["proposed_goal"] = proposed_goal
            proposal["semantic_judgment"] = judgment
            return rejected, proposal, judgment

        if not isinstance(proposal, dict) or proposal.get("accepted"):
            return rewritten, proposal, None
        if self.backend is None:
            return rewritten, proposal, None

        is_next_child_id = (
            proposal.get("reason") == "active_step_id_mismatch"
            and requested_id == f"S{progress.next_index:04d}"
        )
        is_changed_goal = proposal.get("reason") == "active_step_change_requires_reason"
        if (
            active is None
            or not proposed_goal
            or not (is_next_child_id or is_changed_goal)
            or extract_current_replan_reason(text)
        ):
            return rewritten, proposal, None

        step_id = str(active["step_id"])
        judge_prompt = (
            "你是 Harness 的语义步骤放行审核器。判断 Manager 本轮提出的 GUI 子任务，是否是在推进当前未完成步骤，"
            "而不是判断它能否单独完成整个步骤。不要按文字相似度裁决；理解目标关系和当前界面上下文。\n\n"
            f"当前未完成步骤 ID：{step_id}\n"
            f"当前未完成目标：{active.get('goal', '')}\n"
            f"Manager 本轮提出的子任务：{proposed_goal}\n\n"
            "Manager 计划中的相关验收、边界和步骤信息：\n"
            f"{_manager_gate_evidence(text) or '(无额外字段)'}\n\n"
            "只有在子任务与当前父级目标有清楚的推进关系、未跳到后续目标且不违反边界时，才允许。"
            "合理的前置导航、查找或界面准备可以是有效子任务，即使它本身不能完成整个目标。"
            "如果子任务无关、回退到已完成目标、越过依赖或违反保护约束，拒绝；证据不足则不确定。"
            "若 Manager 提供了新顺序 ID，可把它作为子步骤 ID 记录，但父级游标必须保持不变。返回且只返回 JSON："
            '{"decision":"ALLOW_SUBSTEP|REJECT|UNCERTAIN",'
            f'"current_step_id":"{step_id}","reason":"简短说明"}}'
        )
        try:
            result = await self.backend.request(
                role="semantic_step_judge",
                prompt=judge_prompt,
                image_paths=[screenshot_path] if screenshot_path.exists() else [],
                request_id=f"{request_id}_semantic_gate",
                timeout_seconds=max(1.0, float(timeout_seconds)),
            )
            judgment = _parse_semantic_step_judgment(result.get("text"), step_id)
        except Exception as exc:  # noqa: BLE001 - fail closed, retain transport detail
            judgment = {
                "decision": "UNCERTAIN",
                "current_step_id": step_id,
                "reason": f"Codex 语义审核未完成：{type(exc).__name__}: {exc}",
            }

        if judgment is None:
            judgment = {
                "decision": "UNCERTAIN",
                "current_step_id": step_id,
                "reason": "Codex 语义审核没有返回可验证的结构化结果；为安全起见不放行。",
            }
        if judgment["decision"] == "ALLOW_SUBSTEP":
            accepted_text, accepted = bind_codex_approved_substep(
                progress,
                text,
                proposed_goal,
                requested_id=step_id,
                proposed_step_id=requested_id if is_next_child_id else "",
                round_index=self._manager_round_number(prompt, self._sequence),
                reason=judgment["reason"],
            )
            if accepted.get("accepted"):
                accepted["manager_step_id_inferred"] = not bool(requested_id)
                step = accepted.get("step") or {}
                self._semantic_route_path.write_text(
                    json.dumps(
                        {
                            "steps": [{
                                "step_id": str(step.get("step_id") or ""),
                                "goal": str((step.get("current_substep") or {}).get("goal") or step.get("goal") or ""),
                                "completion_criteria": "Supervisor independent PASS, integrity clean, and no explicit contract violation",
                            }],
                            "current_index": 0,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )
                progress.save(self._semantic_progress_path)
                accepted["semantic_judgment"] = judgment
                return accepted_text, accepted, judgment
            return accepted_text, accepted, judgment

        proposal = dict(proposal)
        proposal["semantic_judgment"] = judgment
        rewritten = rewritten.rstrip() + (
            "\nSEMANTIC_STEP_JUDGE=" + judgment["decision"]
            + "\nCodex 语义审核意见：" + judgment["reason"]
        )
        return rewritten, proposal, judgment

    def _auditor_image_evidence(self, current: Path | None) -> list[Path]:
        """Attach the current view and the latest Executor after-images.

        The prompt contains paths for audit traceability, but paths alone are
        not visual input to Codex.  Attach the actual images here.  The latest
        action episode is selected generically from the append-only evidence;
        no task-specific object or page is assumed.
        """
        paths: list[Path] = [current] if current and current.exists() else []
        if self.role not in {"gui_auditor", "auditor", "subtask_scorer"}:
            return paths
        events_path = self.workspace / "action_evidence" / "events.jsonl"
        if not events_path.exists():
            return paths
        rows: list[dict[str, object]] = []
        try:
            for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and item.get("episode_request_id"):
                    rows.append(item)
        except OSError:
            return paths
        if not rows:
            return paths
        latest = rows[-1].get("episode_request_id")
        after_images: list[Path] = []
        for item in rows:
            if item.get("episode_request_id") != latest or not item.get("action"):
                continue
            after = item.get("after")
            image_path = after.get("path") if isinstance(after, dict) else None
            if image_path:
                candidate = Path(str(image_path))
                if candidate.exists() and candidate not in after_images:
                    after_images.append(candidate)
        # Keep every after-image for normal episodes, with a bounded fallback
        # for unusually long episodes so the audit prompt stays usable.
        if len(after_images) > 24:
            after_images = after_images[:2] + after_images[-22:]
        for image_path in after_images:
            if image_path not in paths:
                paths.append(image_path)
        return paths

    async def _run_skill_adapted_auditor(
        self,
        *,
        prompt: str,
        effective_prompt: str,
        skill_hints: list[dict[str, object]],
        image_paths: list[Path],
        screenshot_path: Path,
        request_dir: Path,
        request_id: str,
        budget: EpisodeBudget,
    ) -> tuple[dict[str, object], dict[str, object], str, list[Path]] | None:
        """Run the experimental two-request Skill plan/evidence loop."""
        if self.role != "gui_auditor" or not image_paths or not screenshot_path.exists():
            return None
        started = time.monotonic()
        exact_prompts = {}
        if skill_hints and isinstance(skill_hints[0].get("exact_prompts"), dict):
            exact_prompts = skill_hints[0]["exact_prompts"]
        plan_prompt = str(exact_prompts.get("stage1") or "").strip()
        final_prompt = str(exact_prompts.get("stage2") or "").strip()
        if not plan_prompt or not final_prompt:
            return None
        remaining = max(1.0, float(budget.max_duration_seconds) - (time.monotonic() - started))
        plan_result = await self.backend.request(
            role=self.role,
            prompt=plan_prompt,
            image_paths=image_paths,
            request_id=f"{request_id}_plan",
            timeout_seconds=remaining,
        )
        plan = _extract_json_object(plan_result.get("text"))
        if not plan:
            return None
        crops = _crop_plan_candidates(
            screenshot_path,
            request_dir / "planned_evidence",
            plan,
        )
        evidence_paths = list(image_paths)
        for crop in crops:
            if crop not in evidence_paths:
                evidence_paths.append(crop)
        remaining = max(1.0, float(budget.max_duration_seconds) - (time.monotonic() - started))
        final_result = await self.backend.request(
            role=self.role,
            prompt=final_prompt,
            image_paths=evidence_paths,
            request_id=f"{request_id}_final",
            timeout_seconds=remaining,
        )
        rendered_text, structured_audit = _render_candidate_audit(
            str(final_result.get("text") or "").strip(), plan
        )
        rendered_text = _wrap_visual_audit_for_harness(rendered_text, structured_audit)
        final_result = dict(final_result)
        final_result["text"] = rendered_text
        metrics = {
            "plan": plan_result,
            "final": final_result,
            "stage_count": 2,
            "planned_crop_count": len(crops),
            "structured_audit": structured_audit,
        }
        return metrics, plan, rendered_text, crops

    async def run_episode(
        self,
        prompt: str,
        env,
        budget: EpisodeBudget,
        live_trajectory_path: str | None = None,
    ) -> EpisodeResult:
        self._sequence += 1
        request_id = f"request_{self._sequence:04d}_{uuid.uuid4().hex[:8]}"
        request_dir = self.relay_dir / request_id
        request_dir.mkdir(parents=True, exist_ok=True)
        request_path = request_dir / "request.json"
        response_path = request_dir / "response.json"
        screenshot_path = request_dir / "screen.png"
        screenshot = b""
        if hasattr(env, "screenshot"):
            try:
                screenshot = bytes(await env.screenshot() or b"")
                if screenshot:
                    screenshot_path.write_bytes(screenshot)
            except Exception:
                screenshot = b""
        if not screenshot:
            reason = _screenshot_failure_reason(env)
            return EpisodeResult(
                status="error",
                error=f"GUI 截图不可用；本轮未请求模型、未执行 GUI 动作。原因：{reason}",
                metadata={
                    "codex_relay": True,
                    "role": self.role,
                    "request_id": request_id,
                    "screenshot_unavailable": True,
                    "screenshot_diagnostic": reason,
                },
            )
        skill_query = ""
        if self.role in {"gui_executor", "gui_auditor"}:
            skill_query = current_skill_query(prompt, role=self.role)
            skill_hints, skill_stats = retrieve_skill_hints(
                self.workspace, skill_query, role=self.role, limit=4
            )
        else:
            skill_hints, skill_stats = [], {
                "role": self.role, "matched": False, "fallback": True,
            }
        mmskills_hints: list[dict[str, object]] = []
        mmskills_root: Path | None = None
        if self.role in {"gui_executor", "gui_auditor"}:
            from experiments.longhorizon_osworld.third_party_skill_adapter import retrieve_mmskills

            default_mmskills_root = Path(__file__).resolve().parents[2] / "third_party/MMSkills/skills_library"
            mmskills_root = Path(os.environ.get("OSWORLD_MMSKILLS_DIR") or default_mmskills_root)
            mmskills_hints = retrieve_mmskills(
                mmskills_root,
                skill_query,
                limit=8,
            )
            skill_stats["mmskills"] = {
                "matched": bool(mmskills_hints),
                "count": len(mmskills_hints),
                "skill_names": [item.get("name", "") for item in mmskills_hints],
                "scores": [item.get("score", 0) for item in mmskills_hints],
                "matched_required_any": [item.get("matched_required_any", []) for item in mmskills_hints],
                "library": str(mmskills_root),
            }

        # Rule retrieval is only the candidate-generation stage. When the
        # persistent Codex backend is active, an isolated skill_matcher thread
        # semantically reranks the bounded candidate pool before anything is
        # injected into the Executor/Auditor prompt. On matcher failure, fail
        # closed (no Skill injection) rather than reverting to a noisy Top-1.
        match_candidates, candidate_payloads = build_skill_match_candidates(
            skill_hints,
            mmskills_hints,
            limit=12,
        )
        matcher_stats: dict[str, object] = {
            "status": "skipped_no_candidates" if not match_candidates else "pending",
            "candidate_count": len(match_candidates),
            "candidates": [
                {
                    "candidate_id": item["candidate_id"],
                    "name": item["name"],
                    "source": item["source"],
                    "rule_score": (
                        candidate_payloads[item["candidate_id"]]["payload"].get("retrieval_score")
                        or candidate_payloads[item["candidate_id"]]["payload"].get("score")
                    ),
                }
                for item in match_candidates
            ],
        }
        if self.role in {"gui_executor", "gui_auditor"} and match_candidates:
            if self.backend is not None:
                # Keep the semantic decision focused on the current subtask;
                # action-history lines are useful for Auditor evidence but can
                # otherwise make navigation words dominate Skill selection.
                match_context = skill_query.split("ACTION_SUCCESS:", 1)[0].strip()
                matcher_prompt = build_skill_match_prompt(
                    role=self.role,
                    task_context=match_context,
                    candidates=match_candidates,
                )
                try:
                    matcher_result = await self.backend.request(
                        role="skill_matcher",
                        prompt=matcher_prompt,
                        image_paths=[screenshot_path] if screenshot_path.exists() else [],
                        request_id=f"{request_id}_skill_match",
                        timeout_seconds=budget.max_duration_seconds,
                    )
                    decision = parse_skill_match_decision(
                        str(matcher_result.get("text") or ""),
                        {str(item["candidate_id"]) for item in match_candidates},
                    )
                    selected_id = decision.get("selected_candidate_id") if decision else None
                    selected = candidate_payloads.get(str(selected_id)) if selected_id else None
                    if selected:
                        if selected["source"] == "workspace":
                            skill_hints = [selected["payload"]]
                            mmskills_hints = []
                        else:
                            skill_hints = []
                            mmskills_hints = [selected["payload"]]
                        matcher_stats.update({
                            "status": "selected",
                            "selected_candidate_id": selected_id,
                            "selected_name": next(
                                item["name"] for item in match_candidates
                                if item["candidate_id"] == selected_id
                            ),
                            "confidence": decision.get("confidence"),
                            "reason": decision.get("reason"),
                        })
                    elif decision is not None:
                        skill_hints = []
                        mmskills_hints = []
                        matcher_stats.update({
                            "status": "none_applicable",
                            "confidence": decision.get("confidence"),
                            "reason": decision.get("reason"),
                        })
                    else:
                        skill_hints = []
                        mmskills_hints = []
                        matcher_stats["status"] = "invalid_response_no_injection"
                    matcher_stats["relay_metrics"] = {
                        key: matcher_result.get(key)
                        for key in ("request_id", "latency_ms", "model_generation_ms", "status")
                    }
                except Exception as exc:  # noqa: BLE001 - fail closed on reranker faults
                    skill_hints = []
                    mmskills_hints = []
                    matcher_stats.update({
                        "status": "error_no_injection",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
            else:
                # Manual relay has no independent Codex matcher to make the
                # second-stage decision, so do not silently choose rule Top-1.
                skill_hints = []
                mmskills_hints = []
                matcher_stats["status"] = "skipped_no_codex_backend_no_injection"
        if self.role in {"gui_executor", "gui_auditor"}:
            skill_stats["semantic_reranker"] = matcher_stats

        # A selected third-party Skill replaces its linked first-party runtime
        # entry, but only when the selected package actually declares an ID.
        if mmskills_hints:
            replaced_skill_ids = {
                str((item.get("metadata") or {}).get("runtime_skill_id") or "")
                for item in mmskills_hints
                if isinstance(item.get("metadata"), dict)
                and str((item.get("metadata") or {}).get("runtime_skill_id") or "").strip()
            }
            if replaced_skill_ids:
                skill_hints = [
                    item for item in skill_hints
                    if str(item.get("skill_id") or "") not in replaced_skill_ids
                ]
                if isinstance(skill_stats.get("mmskills"), dict):
                    skill_stats["mmskills"]["replaced_legacy_skill_ids"] = sorted(replaced_skill_ids)
        skill_context = render_skill_context(skill_hints, role=self.role)
        effective_prompt = prompt + ("\n\n" + skill_context if skill_context else "")
        if mmskills_hints:
            effective_prompt += (
                "\n\n当前子任务匹配到的 MMSkills 能力参考（只注入本轮命中的 Skill；结合当前截图和验收条件使用，不是固定脚本）：\n"
                + json.dumps(mmskills_hints, ensure_ascii=False, indent=2)
                + "\n只采用与当前子任务相关的检查思路，不得照搬其他应用、对象或示例状态。"
            )
        if self.role == "manager":
            effective_prompt = self._inject_semantic_cursor(effective_prompt)
        elif self.role == "gui_auditor":
            progress = SemanticProgressLedger.load(self._semantic_progress_path)
            active = progress.active_step()
            if active:
                current_substep = active.get("current_substep")
                if isinstance(current_substep, dict):
                    effective_prompt += (
                        "\n\n本轮验收对象是父级目标中的一个小步骤：\n"
                        f"父级语义目标 {active['step_id']}：{active.get('goal', '')}\n"
                        f"本轮小步骤 {current_substep.get('step_id')}：{current_substep.get('goal', '')}\n"
                        "只判断本轮小步骤是否完成，并在报告中明确写："
                        f"当前步骤验收：PASS|FAIL|UNKNOWN（步骤 ID：{current_substep.get('step_id')}）。\n"
                        "小步骤 PASS 只记录该局部进展；父级目标和所属预测项仍保持未完成，不能据此报告父级整体完成。"
                        "请结合本轮动作与截图审计，不要把其他轮次或其他小步骤的目标当成本轮验收对象。"
                    )
                else:
                    effective_prompt += (
                        "\n\n本轮待审计的持久语义步骤："
                        f"{active['step_id']} — {active.get('goal', '')}\n"
                        f"请在报告中明确写：当前步骤验收：PASS|FAIL|UNKNOWN（步骤 ID：{active['step_id']}）。"
                        "Auditor 只报告本步骤的证据和判断；游标是否推进由运行级监督器结合目标、动作和截图独立决定。"
                    )
        reading_scope_id, reading_goal, reading_context = self._reading_context(self.role, prompt)
        reading_summary = ReadingProgressLedger.load(self._reading_progress_path).summary(reading_scope_id)
        has_reading_records = bool(reading_summary.get("observation_count", 0))
        has_content_coverage = bool(reading_summary.get("content_coverage_active", False))
        if reading_context and self.role in {"manager", "gui_auditor"}:
            effective_prompt += "\n\n" + reading_context
            if self.role == "gui_auditor" and has_content_coverage:
                effective_prompt += (
                    "\n在不改变现有审计协议控制头的前提下，报告末尾附加一行机器可读复核：\n"
                    'READING_PROGRESS_REVIEW: {"decision":"COMPLETE|INCOMPLETE|UNCERTAIN|NOT_APPLICABLE",'
                    '"confirmed_ids":["..."],"rejected_ids":["..."],"remaining_gaps":["..."],"reason":"..."}\n'
                    "只确认有截图/动作证据支持的记录；缺少该类阅读目标时填 NOT_APPLICABLE。"
                )
        if self.backend is not None:
            try:
                image_paths = self._auditor_image_evidence(screenshot_path if screenshot else None)
                if self.role == "gui_auditor" and has_reading_records:
                    ledger = ReadingProgressLedger.load(self._reading_progress_path)
                    for raw_path in ledger.evidence_paths(reading_scope_id, limit=6):
                        candidate = Path(raw_path)
                        if not candidate.is_absolute():
                            candidate = self.workspace / candidate
                        if candidate.is_file() and candidate not in image_paths:
                            image_paths.append(candidate)
                    image_paths = image_paths[-30:]
                adapted = None
                if self.role == "gui_auditor" and skill_hints:
                    adapted = await self._run_skill_adapted_auditor(
                        prompt=prompt,
                        effective_prompt=effective_prompt,
                        skill_hints=skill_hints,
                        image_paths=image_paths,
                        screenshot_path=screenshot_path,
                        request_dir=request_dir,
                        request_id=request_id,
                        budget=budget,
                    )
                if adapted is not None:
                    metrics, plan, text, crops = adapted
                    result = metrics["final"]
                    relay_metrics = metrics
                else:
                    result = await self.backend.request(
                        role=self.role,
                        prompt=effective_prompt,
                        image_paths=image_paths,
                        request_id=request_id,
                        timeout_seconds=budget.max_duration_seconds,
                    )
                    plan, crops, relay_metrics = None, [], result
            except Exception as exc:  # noqa: BLE001 - preserve provider diagnostics
                return EpisodeResult(status="error", error=f"Codex Relay 失败：{exc}", metadata={"codex_relay": True, "role": self.role, "request_id": request_id})
            text = str(result.get("text") or "").strip()
            if not text:
                return EpisodeResult(status="error", error="Codex Relay 未返回角色文本", metadata={"codex_relay": True, "role": self.role, "request_id": request_id})
            manager_refinement = None
            semantic_step_judgment = None
            if self.role == "manager" and _manager_plan_is_observation_only(text):
                # Give Manager a second visual-planning pass. The Executor is
                # never used as a discovery scanner; if the evidence is still
                # insufficient, the Manager must say so explicitly.
                refinement_prompt = (
                    effective_prompt
                    + "\n\n上一版计划主要是观察/枚举任务，不能直接交给 Executor。"
                    + "请基于当前截图由 Manager 自己完成必要的视觉判断。"
                    + "如果已经能定位问题，请只输出一个明确、可执行、可独立验收的修改目标，"
                    + "包含目标对象、预期状态、允许变化和保持不变约束。"
                    + "如果只是目标视图尚未显示，请给出一个具体的切页、打开、展开、滚动或缩放前置动作，"
                    + "以目标区域清晰显示为完成条件，使用 `下一步: GUI任务`；取得截图后由 Manager/Auditor 诊断。"
                    + "只有证据无法通过已知允许操作取得时才输出 `下一步: 阻塞`。MANAGER_REVIEW_REQUIRED 不是有效路由。"
                    + "不要把扫描、枚举、对照或候选发现安排给 Executor。"
                )
                try:
                    refinement_result = await self.backend.request(
                        role="manager",
                        prompt=refinement_prompt,
                        image_paths=[screenshot_path] if screenshot_path.exists() else [],
                        request_id=f"{request_id}_refine",
                        timeout_seconds=max(1.0, float(budget.max_duration_seconds)),
                    )
                    refined_text = str(refinement_result.get("text") or "").strip()
                    if refined_text:
                        manager_refinement = {
                            "initial_text": text,
                            "refined_text": refined_text,
                            "relay_metrics": refinement_result,
                        }
                        text = refined_text
                except Exception as exc:  # noqa: BLE001 - preserve original Manager output
                    manager_refinement = {
                        "initial_text": text,
                        "refinement_error": f"{type(exc).__name__}: {exc}",
                    }
            semantic_progress_gate = None
            semantic_progress_audit = None
            if self.role == "manager":
                text, semantic_progress_gate, semantic_step_judgment = (
                    await self._reconcile_manager_output_with_codex(
                        text,
                        prompt,
                        screenshot_path=screenshot_path,
                        timeout_seconds=budget.max_duration_seconds,
                        request_id=request_id,
                    )
                )
            elif self.role == "gui_auditor":
                review = parse_review_control(text) or {}
                original_auditor_text = text
                required_coverage_ids = [
                    str(item.get("observation_id") or "")
                    for item in reading_summary.get("observations", [])
                    if isinstance(item, dict)
                    and str(item.get("coverage_status") or "") in {"covered", "partial", "uncertain"}
                ]
                text = enforce_reading_completion_review(
                    text,
                    content_coverage_active=has_content_coverage,
                    report_is_complete=infer_report_status(text) == "complete",
                    review_decision=str(review.get("decision") or ""),
                    required_coverage_ids=required_coverage_ids,
                    confirmed_ids=review.get("confirmed_ids", []) if isinstance(review.get("confirmed_ids"), list) else [],
                    remaining_gaps=review.get("remaining_gaps", []) if isinstance(review.get("remaining_gaps"), list) else [],
                )
                reading_completion_blocked = text != original_auditor_text
                if reading_completion_blocked:
                    review = dict(review)
                    review["decision"] = "INCOMPLETE"
                    review["reason"] = (
                        str(review.get("reason") or "")
                        + " 累计覆盖项未全部确认或仍有缺口，完成报告未被采纳。"
                    ).strip()
                # Auditor output is evidence only. The run-level task
                # supervisor owns the final semantic cursor verdict.
                semantic_progress_audit = {
                    "authority": "task_run_supervisor_pending",
                    "cursor_advanced": False,
                }
                if has_reading_records:
                    decision = str(review.get("decision") or "UNCERTAIN").upper()
                    ledger = ReadingProgressLedger.load(self._reading_progress_path)
                    ledger.record_review(
                        scope_id=reading_scope_id,
                        goal=reading_goal,
                        round_index=self._manager_round_number(prompt, self._sequence),
                        role="gui_auditor",
                        decision=decision,
                        confirmed_ids=review.get("confirmed_ids", []) if isinstance(review.get("confirmed_ids"), list) else [],
                        rejected_ids=review.get("rejected_ids", []) if isinstance(review.get("rejected_ids"), list) else [],
                        remaining_gaps=review.get("remaining_gaps", []) if isinstance(review.get("remaining_gaps"), list) else [],
                        reason=str(review.get("reason") or ("Auditor 未返回阅读账本复核字段" if not review else "")),
                        evidence_refs=[str(path) for path in image_paths if path.is_file()],
                    )
                    ledger.save(self._reading_progress_path)
            return EpisodeResult(
                status="done",
                actions_log=json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": text}}, ensure_ascii=False),
                metadata={"codex_relay": True, "role": self.role, "assistant_visible_output": text, "request_id": request_id, "screenshot": str(screenshot_path) if screenshot else None, "relay_metrics": relay_metrics, "skill_usage": skill_stats, "skill_adapted_plan": plan, "skill_planned_crops": [str(path) for path in crops], "manager_refinement": manager_refinement, "semantic_progress_gate": semantic_progress_gate, "semantic_step_judgment": semantic_step_judgment, "semantic_progress_audit": semantic_progress_audit},
            )

        request_path.write_text(
            json.dumps(
                {
                    "request_id": request_id,
                    "role": self.role,
                    "prompt": effective_prompt,
                    "screenshot": str(screenshot_path) if screenshot else None,
                    "response": str(response_path),
                    "response_schema": {"text": "该角色的完整可见回答，必须符合 HOr 角色协议"},
                    "skill_usage": skill_stats,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[MANUAL_RELAY_WAITING] role={self.role} request={request_path} response={response_path}",
            flush=True,
        )
        deadline = time.monotonic() + max(1.0, float(budget.max_duration_seconds))
        response: dict[str, object] | None = None
        while time.monotonic() < deadline:
            if response_path.exists():
                try:
                    candidate = json.loads(response_path.read_text(encoding="utf-8"))
                    if isinstance(candidate, dict):
                        response = candidate
                        break
                except (OSError, json.JSONDecodeError):
                    pass
            await asyncio.sleep(self.poll_seconds)
        if response is None:
            return EpisodeResult(
                status="timeout",
                error=f"人工中转超时，等待文件：{response_path}",
                metadata={"manual_relay": True, "role": self.role, "request": str(request_path), "skill_usage": skill_stats},
            )
        text = str(response.get("text") or response.get("content") or "").strip()
        if not text:
            return EpisodeResult(
                status="error",
                error=f"人工中转 response.json 缺少 text：{response_path}",
                metadata={"manual_relay": True, "role": self.role, "request": str(request_path)},
            )
        return EpisodeResult(
            status="done",
            actions_log=json.dumps(
                {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
                ensure_ascii=False,
            ),
            metadata={
                "manual_relay": True,
                "role": self.role,
                "assistant_visible_output": text,
                "request": str(request_path),
                "screenshot": str(screenshot_path) if screenshot else None,
                "skill_usage": skill_stats,
            },
        )


class ManualGUIExecutorAdapter:
    def __init__(
        self,
        *,
        workspace: Path,
        poll_seconds: float = 0.5,
        backend: CodexRelayBackend | None = None,
        max_steps: int = 60,
        executor_session_actions: int = 8,
        enable_action_batches: bool = False,
        max_batch_actions: int | None = None,
        relay_recovery_attempts: int = 2,
        disable_action_loop_timeout: bool = False,
        operator_guidance: bool = False,
        action_checkpoint_interval: int = 0,
        action_checkpoint_time_seconds: int = 0,
        action_checkpoint_callback=None,
        three_role_mode: bool = False,
    ) -> None:
        self.workspace = workspace.resolve()
        self.relay_dir = self.workspace / "manual_relay"
        self.poll_seconds = max(0.1, float(poll_seconds))
        self.backend = backend
        self.max_steps = max(1, int(max_steps))
        # Rotate before a long Executor conversation reaches the known
        # app-server read-stall range. The semantic step continues in a new
        # role thread with a compact continuation prompt.
        self.executor_session_actions = max(1, int(executor_session_actions))
        self.enable_action_batches = bool(enable_action_batches)
        # Batch length is chosen by the model. Keep the old keyword accepted
        # for callers, but do not impose a per-batch cap; the remaining
        # per-episode action budget is still enforced below.
        self.relay_recovery_attempts = max(0, int(relay_recovery_attempts))
        self.disable_action_loop_timeout = bool(disable_action_loop_timeout)
        self.operator_guidance = bool(operator_guidance)
        self.three_role_mode = bool(three_role_mode)
        self.action_checkpoint_interval = max(0, int(action_checkpoint_interval))
        self.action_checkpoint_time_seconds = max(0, int(action_checkpoint_time_seconds))
        self.action_checkpoint_callback = action_checkpoint_callback
        self._executed_gui_action_count = 0
        self._next_action_checkpoint = self.action_checkpoint_interval or 0
        self._last_confirmed_checkpoint_monotonic = time.monotonic()
        self._last_checkpoint_attempt_monotonic = time.monotonic() - 300.0
        self._sequence = 0
        self._reading_progress_path = self.workspace / "reading_progress.json"
        self._action_verifier_semantic_step_id: str | None = None
        self._action_advice_supervisor_semantic_step_id: str | None = None
        self._action_feedback_guard_semantic_step_id: str | None = None

    def _action_loop_request_timeout(self, remaining_seconds: float) -> float:
        """Return zero for an explicitly unbounded action-loop request."""
        if self.disable_action_loop_timeout:
            return 0.0
        return max(1.0, float(remaining_seconds))

    @staticmethod
    def _batch_number(parameters: dict[str, object], key: str) -> float:
        value = parameters.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"批次参数 {key} 必须是有限数字")
        return float(value)

    def _compile_action_batch(
        self, actions: list[dict[str, object]]
    ) -> tuple[str, list[dict[str, object]]]:
        """Validate a full action batch and compile it into one safe GUI script.

        Only known PyAutoGUI operations and JSON values are compiled. The
        model cannot provide Python source. This makes validation all-or-none
        before the single VM request is sent.
        """
        code = [
            "import json as _osw_json",
            "import time as _osw_time",
            "import pyautogui",
            "pyautogui.FAILSAFE = False",
            "_osw_completed = []",
            "_osw_current = 0",
            "try:",
        ]
        execution_details: list[dict[str, object]] = []
        aliases = {
            "plus": "+", "minus": "-", "equal": "=", "equals": "=",
            "spacebar": " ", "control": "ctrl",
        }

        def literal(value: object) -> str:
            return repr(value)

        def point(parameters: dict[str, object], x_key: str, y_key: str) -> tuple[str, str]:
            return (
                repr(self._batch_number(parameters, x_key)),
                repr(self._batch_number(parameters, y_key)),
            )

        for index, item in enumerate(actions, start=1):
            action_type = str(item.get("action_type") or "").upper()
            parameters = item.get("parameters")
            if not isinstance(parameters, dict):
                raise ValueError(f"批次第 {index} 项 parameters 必须是对象")
            lines: list[str] = [f"    _osw_current = {index}"]
            details: dict[str, object] = {"batch_index": index}

            if action_type in {"CLICK", "DOUBLE_CLICK", "RIGHT_CLICK"}:
                if ("x" in parameters) != ("y" in parameters):
                    raise ValueError(f"批次第 {index} 项必须同时提供 x 和 y")
                coords = ""
                if "x" in parameters:
                    x, y = point(parameters, "x", "y")
                    coords = f"x={x}, y={y}"
                if action_type == "CLICK":
                    button = str(parameters.get("button", "left")).lower()
                    if button not in {"left", "middle", "right"}:
                        raise ValueError(f"批次第 {index} 项 CLICK button 无效")
                    clicks = parameters.get("num_clicks", 1)
                    if isinstance(clicks, bool) or not isinstance(clicks, int) or clicks < 1 or clicks > 10:
                        raise ValueError(f"批次第 {index} 项 num_clicks 必须为 1 到 10 的整数")
                    args = ", ".join(value for value in (f"button={literal(button)}", coords, f"clicks={clicks}") if value)
                    lines.append(f"    pyautogui.click({args})")
                else:
                    method = "doubleClick" if action_type == "DOUBLE_CLICK" else "rightClick"
                    lines.append(f"    pyautogui.{method}({coords})")

            elif action_type == "MOVE_TO":
                x, y = point(parameters, "x", "y")
                lines.append(f"    pyautogui.moveTo({x}, {y}, duration=0.2)")

            elif action_type == "TYPING":
                value = parameters.get("text")
                if not isinstance(value, str):
                    raise ValueError(f"批次第 {index} 项 TYPING.text 必须是字符串")
                lines.append(f"    pyautogui.typewrite({literal(value)})")

            elif action_type in {"PRESS", "HOTKEY"}:
                if action_type == "PRESS":
                    raw_key = parameters.get("key")
                    if not isinstance(raw_key, str) or not raw_key.strip():
                        raise ValueError(f"批次第 {index} 项 PRESS.key 必须是非空字符串")
                    raw_keys = raw_key.lower().split("+") if "+" in raw_key and raw_key != "+" else [raw_key.lower()]
                else:
                    raw_keys = parameters.get("keys")
                    if not isinstance(raw_keys, list) or not raw_keys:
                        raise ValueError(f"批次第 {index} 项 HOTKEY.keys 必须是非空数组")
                    if not all(isinstance(key, str) for key in raw_keys):
                        raise ValueError(f"批次第 {index} 项 HOTKEY.keys 只能包含字符串")
                    raw_keys = [key.lower() for key in raw_keys]
                keys = [aliases.get(key.strip(), key.strip()) for key in raw_keys]
                if not keys or any(key not in KEYBOARD_KEYS for key in keys):
                    raise ValueError(f"批次第 {index} 项包含无效键名")
                if len(keys) == 1:
                    lines.append(f"    pyautogui.press({literal(keys[0])})")
                else:
                    lines.append("    pyautogui.hotkey(" + ", ".join(literal(key) for key in keys) + ")")

            elif action_type == "SCROLL":
                emitted = False
                for axis in ("dx", "dy"):
                    if axis in parameters:
                        amount = self._batch_number(parameters, axis)
                        method = "hscroll" if axis == "dx" else "vscroll"
                        lines.append(f"    pyautogui.{method}({int(amount)})")
                        emitted = True
                if not emitted:
                    raise ValueError(f"批次第 {index} 项 SCROLL 至少需要 dx 或 dy")

            elif action_type in {"DRAG_FROM_TO", "DRAG_TO", "SCROLL_PIXELS"}:
                if action_type == "DRAG_FROM_TO":
                    sx, sy = point(parameters, "start_x", "start_y")
                    ex, ey = point(parameters, "end_x", "end_y")
                elif action_type == "DRAG_TO":
                    ex, ey = point(parameters, "x", "y")
                    sx = sy = None
                else:
                    start_x = self._batch_number(parameters, "start_x")
                    start_y = self._batch_number(parameters, "start_y")
                    delta_x = float(parameters.get("content_scroll_delta_x_px", parameters.get("content_delta_x_px", parameters.get("delta_x_px", 0))) or 0)
                    delta_y = float(parameters.get("content_scroll_delta_y_px", parameters.get("content_delta_y_px", parameters.get("delta_y_px", 0))) or 0)
                    if not math.isfinite(delta_x) or not math.isfinite(delta_y) or (delta_x == 0 and delta_y == 0):
                        raise ValueError(f"批次第 {index} 项 SCROLL_PIXELS 位移无效")
                    thumb_dx = thumb_dy = 0.0
                    if delta_y:
                        thumb_dy, details_y = self._content_scroll_thumb_delta(
                            delta_y,
                            self._batch_number(parameters, "viewport_height_px"),
                            self._batch_number(parameters, "thumb_height_px"),
                        )
                        details["vertical"] = details_y
                    if delta_x:
                        thumb_dx, details_x = self._content_scroll_thumb_delta(
                            delta_x,
                            self._batch_number(parameters, "viewport_width_px"),
                            self._batch_number(parameters, "thumb_width_px"),
                        )
                        details["horizontal"] = details_x
                    sx, sy = repr(start_x), repr(start_y)
                    ex, ey = repr(start_x + thumb_dx), repr(start_y + thumb_dy)
                    details.update({"thumb_delta_x_px": thumb_dx, "thumb_delta_y_px": thumb_dy})
                if sx is not None:
                    lines.append(f"    pyautogui.moveTo({sx}, {sy}, duration=0.15)")
                lines.extend([
                    f"    pyautogui.moveTo({ex}, {ey}, duration=0.15)" if action_type == "DRAG_TO" else "    try:",
                ])
                if action_type == "DRAG_TO":
                    lines.append("    pyautogui.dragTo(" + f"{ex}, {ey}, duration=1.0, button='left', mouseDownUp=True)")
                else:
                    lines.extend([
                        f"        pyautogui.dragTo({ex}, {ey}, duration=1.0, button='left', mouseDownUp=True)",
                        "    finally:",
                        "        pyautogui.mouseUp(button='left')",
                    ])

            elif action_type == "WAIT":
                wait_seconds = parameters.get("duration_s", parameters.get("seconds"))
                if wait_seconds is None:
                    wait_ms = parameters.get("duration_ms", parameters.get("milliseconds", 800))
                    if isinstance(wait_ms, bool) or not isinstance(wait_ms, (int, float)) or not math.isfinite(float(wait_ms)):
                        raise ValueError(f"批次第 {index} 项 WAIT 时间无效")
                    wait_seconds = float(wait_ms) / 1000.0
                if isinstance(wait_seconds, bool) or not isinstance(wait_seconds, (int, float)) or not math.isfinite(float(wait_seconds)):
                    raise ValueError(f"批次第 {index} 项 WAIT 时间无效")
                lines.append(f"    _osw_time.sleep({min(5.0, max(0.0, float(wait_seconds)))!r})")

            else:
                raise ValueError(f"批次第 {index} 项动作类型不支持: {action_type}")

            code.extend(lines)
            code.append(f"    _osw_completed.append({index})")
            execution_details.append(details)

        code.extend([
            "except Exception as _osw_exc:",
            "    print('__OSWORLD_BATCH_RESULT__' + _osw_json.dumps({'completed': _osw_completed, 'failed_index': _osw_current, 'error': str(_osw_exc)}))",
            "    raise",
            "else:",
            "    print('__OSWORLD_BATCH_RESULT__' + _osw_json.dumps({'completed': _osw_completed, 'failed_index': None, 'error': None}))",
        ])
        return "\n".join(code) + "\n", execution_details

    def _execute_action_batch(
        self, controller, actions: list[dict[str, object]]
    ) -> tuple[list[dict[str, object]], list[dict[str, object]], str | None]:
        """Execute the prevalidated batch with exactly one VM /execute request."""
        try:
            script, action_details = self._compile_action_batch(actions)
        except Exception as exc:
            error = f"批次预检失败，未执行任何动作：{type(exc).__name__}: {exc}"
            return ([{"batch_index": index, "action": action, "action_result": "ACTION_FAILED", "execution_error": error}
                     for index, action in enumerate(actions, start=1)], [], error)

        try:
            result = controller.run_python_script(script, timeout=90)
        except Exception as exc:  # noqa: BLE001
            result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        output = str(result.get("output") or "") if isinstance(result, dict) else ""
        status = str(result.get("status") or "error") if isinstance(result, dict) else "error"
        marker = next((line for line in reversed(output.splitlines()) if line.startswith("__OSWORLD_BATCH_RESULT__")), "")
        progress: dict[str, object] = {}
        if marker:
            try:
                progress = json.loads(marker.removeprefix("__OSWORLD_BATCH_RESULT__"))
            except json.JSONDecodeError:
                progress = {}
        completed_raw = progress.get("completed", [])
        completed = {
            int(value)
            for value in (completed_raw if isinstance(completed_raw, list) else [])
            if str(value).isdigit()
        }
        failed_index = progress.get("failed_index")
        error = None
        if status != "success" or progress.get("error"):
            result_error = ""
            if isinstance(result, dict):
                result_error = str(result.get("error") or result.get("message") or "")
            error = str(progress.get("error") or result_error or "批次 VM 调用失败，具体完成位置未知")
        elif len(completed) != len(actions):
            error = "VM 未返回完整批次完成标记"

        results: list[dict[str, object]] = []
        for index, action in enumerate(actions, start=1):
            if index in completed:
                action_status = "ACTION_SUCCESS"
                action_error = None
            elif failed_index is not None and str(failed_index).isdigit() and index == int(failed_index):
                action_status = "ACTION_FAILED"
                action_error = error
            else:
                action_status = "NOT_EXECUTED" if error else "ACTION_SUCCESS"
                action_error = error if error else None
            results.append({
                "batch_index": index,
                "action": action,
                "action_result": action_status,
                "execution_error": action_error,
                "execution_details": action_details[index - 1] if index <= len(action_details) else None,
            })
        details = [dict(item) for item in results]
        return results, details, error

    @staticmethod
    def _json_object(text: object) -> dict[str, object] | None:
        """Extract the last JSON object from a verifier's short response."""
        raw = str(text or "").strip()
        candidates = [raw]
        if "{" in raw and "}" in raw:
            candidates.append(raw[raw.find("{"):raw.rfind("}") + 1])
        for candidate in reversed(candidates):
            try:
                value = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
        return None

    @staticmethod
    def _extract_semantic_step_id(prompt: str) -> str:
        raw = str(prompt or "")
        # A child step is a fresh execution/audit boundary even though its
        # durable parent cursor remains active. Rotate live judging sessions
        # at the child boundary so advice from a previous child cannot leak.
        match = re.search(r"(?im)^\s*(?:本轮小步骤 ID|当前小步骤 ID)\s*[:：]\s*([^\s]+)", raw)
        if match:
            return match.group(1)
        match = re.search(r"(?im)^\s*持久语义步骤 ID\s*[:：]\s*([^\s]+)", raw)
        return match.group(1) if match else "unknown"

    async def _ensure_action_verifier_step_context(
        self,
        semantic_step_id: str,
        step_index: int,
        recovery_events: list[dict[str, object]],
    ) -> None:
        """Drop verifier conversation state whenever the assigned step changes."""
        current_id = str(semantic_step_id or "unknown")
        if self._action_verifier_semantic_step_id == current_id:
            return
        if self.backend is not None:
            await self.backend.rotate_role_session("action_verifier")
        self._action_verifier_semantic_step_id = current_id
        recovery_events.append(
            {
                "type": "action_verifier_step_context_rotation",
                "step": step_index,
                "semantic_step_id": current_id,
                "restart_process": False,
            }
        )

    async def _ensure_action_advice_supervisor_step_context(
        self,
        semantic_step_id: str,
        step_index: int,
        recovery_events: list[dict[str, object]],
    ) -> None:
        """Keep the live advice gate isolated at each Manager task boundary."""
        current_id = str(semantic_step_id or "unknown")
        if self._action_advice_supervisor_semantic_step_id == current_id:
            return
        if self.backend is not None:
            await self.backend.rotate_role_session("action_advice_supervisor")
        self._action_advice_supervisor_semantic_step_id = current_id
        recovery_events.append(
            {
                "type": "action_advice_supervisor_step_context_rotation",
                "step": step_index,
                "semantic_step_id": current_id,
                "restart_process": False,
            }
        )

    async def _ensure_action_feedback_guard_step_context(
        self,
        semantic_step_id: str,
        step_index: int,
        recovery_events: list[dict[str, object]],
    ) -> None:
        current_id = str(semantic_step_id or "unknown")
        if self._action_feedback_guard_semantic_step_id == current_id:
            return
        if self._action_feedback_guard_semantic_step_id is not None and self.backend is not None:
            await self.backend.rotate_role_session("action_feedback_guard")
            recovery_events.append(
                {
                    "type": "action_feedback_guard_step_context_rotation",
                    "step": step_index,
                    "semantic_step_id": current_id,
                    "restart_process": False,
                }
            )
        self._action_feedback_guard_semantic_step_id = current_id

    @staticmethod
    def _action_feedback_guard_prompt(
        manager_task_contract: str,
        previous_action: dict[str, object],
        previous_feedback: dict[str, object],
        proposed_action: dict[str, object],
    ) -> str:
        return (
            "你是 GUI 动作的执行前反馈一致性检查器。桌面尚未执行本次候选动作。"
            "只判断 Executor 的候选动作是否回应上一动作审核器和监督器给出的纠正意见；"
            "不要替 Executor 规划整项任务，也不要提出与当前子任务无关的操作。\n\n"
            f"当前 Manager 任务契约：\n{manager_task_contract}\n\n"
            f"上一项已执行动作：\n{json.dumps(previous_action, ensure_ascii=False)}\n\n"
            f"上一动作的审核与纠正意见：\n{json.dumps(previous_feedback, ensure_ascii=False)}\n\n"
            f"Executor 当前准备执行的动作：\n{json.dumps(proposed_action, ensure_ascii=False)}\n\n"
            "如果上一反馈包含 recommended_next_action，候选动作必须采用其中的动作类型和数值参数；若截图证明该动作不可行，"
            "才可 REVISE，并给出替代动作的完整数值参数，不能退回‘小幅调整’等模糊措辞。"
            "结合附带的当前截图判断：候选动作是否仍在完成同一目标；是否处理 remaining_gap/next_strategy；"
            "是否重复 avoid_repeat 明确禁止的动作，或明显重复上一项失败/越界做法。"
            "需要报告任务指定的目标对象、当前实际选中/改变的对象和可见证据，并判断身份差异是否影响本次动作。"
            "涉及多个相似对象时，先判断任务验收条件是否真的要求区分它们；对象身份不确定本身不是拒绝动作的理由。"
            "若任务只要求达到某种可见状态，且候选动作风险可控，就允许推进目标的动作，再用动作后截图核验实际变化；"
            "若任务明确要求保留/修改其中某个特定对象，身份才影响验收。此时优先允许不破坏状态的选择/查看，"
            "或可撤销、范围有限且能在动作后核验并恢复的探测动作。只有候选动作可能造成不可恢复的边界违反时才 REVISE。"
            "不要仅因无法说出对象名称、编号或它是原件/副本而阻止一个有效且可控的下一步。"
            "不得反复要求‘再找证据’、重复无变化的查看或等待；若上一种取证方式无效，必须给出不同且可执行的推进办法。"
            "不要依赖某个特定应用或固定面板；只能根据任务约束、候选动作风险及截图中实际可见内容判断。"
            "若候选动作与纠正意见实质一致，返回 ALLOW。若明显重复无效动作、违背明确纠正方向、"
            "或转向无关目标，返回 REVISE，并用简短自然语言说明冲突及需要怎样调整。"
            "若仍有不确定性，只有当它影响任务约束或动作安全时才要求补证；否则允许可控动作并要求动作后核验。"
            "若必须补证，指导必须指出一种不同于已失败方式、具体可执行且不会形成空转的办法；不能只说‘再检查’。"
            "只返回 JSON："
            '{"decision":"ALLOW|REVISE","reason":"简短说明候选动作是否回应纠正意见",'
            '"guidance":"REVISE 时给 Executor 的具体改动提示；ALLOW 时可为空"}'
        )

    async def _gate_next_action_after_feedback(
        self,
        *,
        manager_task_contract: str,
        previous_action: dict[str, object],
        previous_feedback: dict[str, object],
        proposed_action: dict[str, object],
        screenshot_paths: list[Path],
        request_id: str,
        step_index: int,
        remaining_seconds: float,
        recovery_events: list[dict[str, object]],
    ) -> dict[str, object]:
        if self.backend is None:
            return {
                "decision": "BLOCK",
                "reason": "缺少执行前反馈检查器，不能确认候选动作是否遵循纠正意见",
                "guidance": "",
            }
        semantic_step_id = str(previous_feedback.get("semantic_step_id") or "unknown")
        await self._ensure_action_feedback_guard_step_context(
            semantic_step_id, step_index, recovery_events
        )
        prompt = self._action_feedback_guard_prompt(
            manager_task_contract,
            previous_action,
            previous_feedback,
            proposed_action,
        )
        try:
            result = await self.backend.request(
                role="action_feedback_guard",
                prompt=prompt,
                image_paths=[path for path in screenshot_paths if path.is_file()],
                request_id=f"{request_id}_p{step_index:03d}",
                timeout_seconds=self._action_loop_request_timeout(remaining_seconds),
            )
            payload = self._json_object(result.get("text")) or {}
            decision = str(payload.get("decision") or "").strip().upper()
            reason = str(payload.get("reason") or "").strip()
            guidance = str(payload.get("guidance") or "").strip()
            if decision in {"ALLOW", "REVISE"} and reason and (decision != "REVISE" or guidance):
                return {"decision": decision, "reason": reason, "guidance": guidance}
            return {
                "decision": "BLOCK",
                "reason": "执行前反馈检查器未返回有效决策，按 fail-closed 阻止本动作",
                "guidance": guidance,
                "raw_response": str(result.get("text") or "")[:3000],
            }
        except Exception as exc:  # noqa: BLE001 - never execute an unchecked corrective action
            return {
                "decision": "BLOCK",
                "reason": f"执行前反馈检查失败，按 fail-closed 阻止本动作：{type(exc).__name__}: {exc}",
                "guidance": "",
            }

    @staticmethod
    def _action_advice_supervisor_prompt(
        manager_task_contract: str,
        action: dict[str, object],
        action_result: str,
        execution_error: str | None,
        verifier_feedback: dict[str, object],
    ) -> str:
        """Ask a fresh high-level role to gate verifier feedback before reuse."""
        verifier_decision = str(verifier_feedback.get("decision") or "").strip().upper()
        if verifier_decision == "UNCERTAIN":
            decision_instructions = (
            "动作判断器给出了 UNCERTAIN。你必须独立查看前后截图并判断当前任务目标是否已经达到："
            "只有截图明确证明目标完成时才返回 COMPLETE；否则返回 CONTINUE，并给 Executor 一条具体、"
            "安全且能继续当前子任务的指导。对象身份不确定不自动等于不能行动：先判断任务是否要求"
            "区分该对象；若不要求，指导推进可见目标状态并在动作后核验。若任务确实区分/保护特定对象，"
            "选择不会造成不可恢复违反的查看或可撤销探测；前一种办法无效时必须换一种具体办法。不得原样转发 UNCERTAIN，不得只说‘再检查’或"
            "‘继续尝试’，不得把该问题交给 Auditor。只有存在明确安全风险或任务边界冲突时才可 BLOCK。"
            )
        else:
            decision_instructions = (
                "如果原反馈与当前任务一致，返回 ALLOW 并原样确认其 decision/guidance。"
                "如果不一致但依据截图和任务能明确纠正，返回 CORRECT，并给出纠正后的 decision 和具体指导。"
                "如果无法可靠判断，返回 CORRECT + CONTINUE，指导 Executor 获取能判清目标状态的新证据；"
                "不得把 UNCERTAIN 作为结束当前执行循环的决定。"
            )
        return (
            "你是动作建议的实时监督门。请只依据本条消息中的当前 Manager 任务契约、"
            "动作前后截图、宿主动作结果和动作判断器反馈进行复核。不得读取或沿用旧任务、"
            "旧边界或其他轮次的反馈。\n\n"
            f"当前 Manager 任务契约：\n{manager_task_contract}\n\n"
            f"刚执行的动作：{json.dumps(action, ensure_ascii=False)}\n"
            f"宿主结果：{action_result}；执行错误：{execution_error or '无'}\n"
            f"动作判断器反馈：\n{json.dumps(verifier_feedback, ensure_ascii=False)}\n\n"
            "判断动作判断器是否识别了当前任务中的正确对象、是否正确判断进展，且建议是否遵守边界。"
            "涉及界面对象时，报告任务要求的目标对象、当前实际对象及截图证据；同时区分‘当前选中了什么’与‘任务是否要求该对象必须具有某种身份’。"
            "不能因身份不确定就自动阻止进展：先看任务约束与候选动作风险。若验收依赖特定对象，给出具体、"
            "不重复且可执行的识别或可撤销探测办法；若动作本身能安全推进可见目标状态，则允许继续并在动作后核验。"
            "只有证据表明会造成不可恢复的错误对象修改或明确违反保护约束时才阻止。"
            "这些要求适用于任何应用和对象，不得假设固定的窗口、面板、对象名称或操作方式。"
            "当审核的建议涉及滚动且原反馈指出滚动过量/不足时，优先使用 SCROLL_PIXELS。先从当前截图估算目标内容还差多少屏幕像素，再给出内容位移量；"
            "同时估算可视区域高度与滚动条滑块高度，让执行层换算滑块位移。不要直接猜滑块该拖多少像素，也不要把屏幕像素写成滚轮刻度。"
            "只有滚动条不可用时才建议旧 SCROLL，并明确其数值是滚轮刻度。"
            f"{decision_instructions}"
            "被 BLOCK 的动作建议绝不能交给 Executor。"
            "decision 只能是 CONTINUE、COMPLETE、UNCERTAIN。只返回 JSON："
            '{"gate":"ALLOW|CORRECT|BLOCK","decision":"CONTINUE|COMPLETE|UNCERTAIN",'
            '"target_identity":"任务要求操作的对象；不涉及对象时写 NOT_APPLICABLE",'
            '"observed_object":"截图实际显示被选中或变化的对象；无法判断时说明",'
            '"identity_status":"MATCH|MISMATCH|UNCERTAIN|NOT_APPLICABLE",'
            '"identity_evidence":"支持对象判断的截图可见证据",'
            '"guidance":"给 Executor 的当前任务指导；BLOCK 时留空", '
            '"recommended_next_action":{"action_type":"SCROLL_PIXELS","parameters":{"start_x":"number","start_y":"number","content_scroll_delta_y_px":"number","viewport_height_px":"number","thumb_height_px":"number","content_scroll_delta_x_px":"number","viewport_width_px":"number","thumb_width_px":"number"},"reason":"根据当前可见范围与目标位置估算阅读位置推进量；视口/滑块尺寸取自截图"}, '
            '"reason":"依据当前任务和截图说明"}'
        )

    @staticmethod
    def _direct_action_supervisor_prompt(
        manager_task_contract: str,
        action: dict[str, object],
        action_result: str,
        execution_error: str | None,
        previous_feedback: dict[str, object] | None,
        action_execution_details: dict[str, object] | None = None,
        reading_context: str = "",
    ) -> str:
        """Prompt the supervisor to own corrective action review directly.

        This is used after a step has entered correction mode. The action
        verifier and preflight action guard are intentionally absent from this
        path: Executor proposes one action, then this supervisor independently
        compares the before/after screenshots and either continues, completes,
        or hands the unresolved step back to Manager.
        """
        prompt = (
            "你是当前 GUI 子任务的直接实时监督者。纠错阶段只有 Executor 与你参与："
            "不要调用、转述或等待动作判断器，也不要把判断交给 Auditor。"
            "依据当前 Manager 任务、动作前后截图、宿主结果、上一条监督反馈和跨批次阅读记录作判断；"
            "不得改变任务目标或沿用其他轮次的边界。\n\n"
            f"当前 Manager 任务契约：\n{manager_task_contract}\n\n"
            f"Executor 刚提交的动作或控制请求：{json.dumps(action, ensure_ascii=False)}\n"
            f"宿主结果：{action_result}；执行错误：{execution_error or '无'}\n"
            f"像素滚动的实际换算（若非滚动则为空）：{json.dumps(action_execution_details or {}, ensure_ascii=False)}\n"
            f"上一条监督反馈（仅作上一状态的判断依据，不是不可更改的命令）：{json.dumps(previous_feedback or {}, ensure_ascii=False)}\n\n"
            "独立比较两张截图。说明实际目标对象和实际改变对象、动作是否落实、可见进展、剩余缺口。"
            "新截图优先于旧反馈；如果本次动作改变了状态，必须按新状态重新判断，并可纠正自己上一条指导。"
            "不要只因为上一条说过暂停就自动要求重规划；若新证据支持一个可逆且明确的恢复动作，应给出该动作并说明核验方式。"
            "若目标已满足，返回 COMPLETE。若未满足且能依据证据给出安全、具体、不同于无效尝试的下一步，返回 CONTINUE 并明确告诉 Executor 做什么、改哪里、改多少或如何取证。"
            "若 Executor 请求停止，不能把 STOP 当作 GUI 动作执行；判断是否能给出有依据的下一步，能则返回 CONTINUE，不能则返回 REPLAN。"
            "如果证据不足以安全地产生具体下一步，或同类动作反复无进展，返回 REPLAN，交 Manager 重规划；不要要求 Executor 无限重复，也不要让它把停止请求改写成无意义动作。"
            "每条 CONTINUE 指导必须对应当前唯一子任务，并说明改后如何从截图核验；不要给后续子步骤的操作。"
            "只返回 JSON："
            '{"decision":"CONTINUE|COMPLETE|REPLAN","target_status":"FAIL|PASS|UNCERTAIN",'
            '"quality":"EFFECTIVE|REDUNDANT|LOW_PROGRESS|FAILED",'
            '"target_identity":"当前目标对象；不涉及对象时写 NOT_APPLICABLE",'
            '"observed_object":"截图中实际选中或发生变化的对象",'
            '"identity_status":"MATCH|MISMATCH|UNCERTAIN|NOT_APPLICABLE",'
            '"identity_evidence":"支持对象判断的截图证据",'
            '"guidance":"CONTINUE 时给 Executor 的具体下一步；COMPLETE/REPLAN 时说明结论",'
            '"observed_change":"动作前后截图显示的变化",'
            '"remaining_gap":"当前子任务剩余缺口",'
            '"next_strategy":"当前子任务下一策略或交回 Manager 的原因",'
            '"avoid_repeat":"不能重复的无效动作",'
            '"recommended_next_action":null,"reason":"依据当前任务和截图说明",'
            '"task_relevant_notes":[],"coverage_updates":[]} '
        )
        if reading_context.strip():
            prompt += (
                "\n\n跨批次阅读记录（只作为历史记录，不是真值；请结合当前动作前后截图核验）：\n"
                + reading_context.strip()
            )
        return prompt

    async def _gate_action_verifier_feedback(
        self,
        *,
        manager_task_contract: str,
        action: dict[str, object],
        action_result: str,
        execution_error: str | None,
        verifier_feedback: dict[str, object],
        before_path: Path,
        after_path: Path,
        request_id: str,
        step_index: int,
        remaining_seconds: float,
        recovery_events: list[dict[str, object]],
    ) -> dict[str, object]:
        """Fail-closed live review; only approved advice can reach Executor."""
        semantic_step_id = str(verifier_feedback.get("semantic_step_id") or "unknown")
        await self._ensure_action_advice_supervisor_step_context(
            semantic_step_id, step_index, recovery_events
        )
        prompt = self._action_advice_supervisor_prompt(
            manager_task_contract, action, action_result, execution_error, verifier_feedback
        )
        try:
            result = await self.backend.request(
                role="action_advice_supervisor",
                prompt=prompt,
                image_paths=[before_path, after_path],
                request_id=f"{request_id}_g{step_index:03d}",
                timeout_seconds=self._action_loop_request_timeout(remaining_seconds),
            )
            payload = self._json_object(result.get("text")) or {}
            gate = str(payload.get("gate") or "").strip().upper()
            decision = str(payload.get("decision") or "").strip().upper()
            guidance = str(payload.get("guidance") or "").strip()
            reason = str(payload.get("reason") or "").strip()
            corrected_action = payload.get("recommended_next_action")
            verifier_decision = str(verifier_feedback.get("decision") or "").strip().upper()
            if (
                gate == "ALLOW"
                and verifier_decision != "UNCERTAIN"
                and decision == verifier_decision
                and guidance
                and reason
            ):
                approved = {
                    **verifier_feedback,
                    "decision": decision,
                    "guidance": guidance,
                    **{
                        key: payload[key]
                        for key in ("target_identity", "observed_object", "identity_status", "identity_evidence")
                        if payload.get(key)
                    },
                    **({"recommended_next_action": corrected_action} if isinstance(corrected_action, dict) else {}),
                }
                return {"gate": gate, "approved": True, "feedback": approved, "reason": reason}
            if gate == "CORRECT" and decision in {"CONTINUE", "COMPLETE"} and guidance and reason:
                corrected_target_status = "FAIL" if decision == "CONTINUE" else "PASS"
                approved = {
                    **verifier_feedback,
                    "target_status": corrected_target_status,
                    "decision": decision,
                    "guidance": guidance,
                    "reason": f"监督器纠正：{reason}",
                    **{
                        key: payload[key]
                        for key in ("target_identity", "observed_object", "identity_status", "identity_evidence")
                        if payload.get(key)
                    },
                }
                return {"gate": gate, "approved": True, "feedback": approved, "reason": reason}
            if verifier_decision == "UNCERTAIN":
                # Do not let the supervisor pass an unresolved action judgment
                # through as terminal. Ask it once more for a concrete
                # same-subtask continuation or an evidence-backed completion.
                retry = await self.backend.request(
                    role="action_advice_supervisor",
                    prompt=(
                        prompt
                        + "\n\n你的上一答复没有解除 UNCERTAIN。请重新依据当前任务和两张截图作出监督判断："
                        + "明确完成才返回 COMPLETE；否则必须返回 CORRECT + CONTINUE，并写出 Executor 下一步"
                        + "可执行的具体动作或取证方式。不能把 UNCERTAIN、普通 BLOCK 或 Auditor 重审作为不确定状态的处理结果。"
                    ),
                    image_paths=[before_path, after_path],
                    request_id=f"{request_id}_g{step_index:03d}_resolve_uncertain",
                    timeout_seconds=self._action_loop_request_timeout(remaining_seconds),
                )
                payload = self._json_object(retry.get("text")) or {}
                gate = str(payload.get("gate") or "").strip().upper()
                decision = str(payload.get("decision") or "").strip().upper()
                guidance = str(payload.get("guidance") or "").strip()
                reason = str(payload.get("reason") or "").strip()
                corrected_action = payload.get("recommended_next_action")
                if gate == "CORRECT" and decision in {"CONTINUE", "COMPLETE"} and guidance and reason:
                    corrected_target_status = "FAIL" if decision == "CONTINUE" else "PASS"
                    approved = {
                        **verifier_feedback,
                        "target_status": corrected_target_status,
                        "decision": decision,
                        "guidance": guidance,
                        "reason": f"监督器纠正未确定结果：{reason}",
                        **({"recommended_next_action": corrected_action} if isinstance(corrected_action, dict) else {}),
                    }
                    return {"gate": gate, "approved": True, "feedback": approved, "reason": reason}
            if gate == "BLOCK":
                return {"gate": gate, "approved": False, "feedback": None, "reason": reason or "监督器阻止了未能确认的动作建议"}
            return {
                "gate": "BLOCK",
                "approved": False,
                "feedback": None,
                "reason": "监督器返回格式无效或 ALLOW 未确认原判定；按 fail-closed 阻止建议",
                "raw_response": str(result.get("text") or "")[:4000],
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "gate": "BLOCK",
                "approved": False,
                "feedback": None,
                "reason": f"监督器调用失败；按 fail-closed 阻止建议：{type(exc).__name__}: {exc}",
            }

    @staticmethod
    def _compact_action_history(action_records: list[dict[str, object]], limit: int = 6) -> str:
        """Build restart-safe evidence without replaying the whole thread."""

        recent = action_records[-limit:]
        if not recent:
            return "尚无已执行动作。"
        lines = []
        for record in recent:
            action = record.get("action") or {}
            if not isinstance(action, dict):
                action = {}
            verifier = record.get("semantic_verifier") or {}
            if not isinstance(verifier, dict):
                verifier = {}
            lines.append(
                f"- 第{record.get('episode_step')}步: {action.get('action_type', 'UNKNOWN')}; "
                f"宿主结果={record.get('action_result')}; "
                f"语义质量={verifier.get('quality', 'UNKNOWN')}; "
                f"判断={verifier.get('decision', 'UNKNOWN')}"
            )
        return "\n".join(lines)

    @staticmethod
    def _prompt_section(prompt: str, heading: str) -> str:
        """Extract one Manager section without importing later audit sections."""

        headings = (
            "当前任务状态", "任务契约", "依赖判断", "任务", "验收标准",
            "相关审计报告", "相关已审计状态", "边界", "当前执行步骤", "当前步骤ID",
            "当前步骤验收标准", "Current step acceptance", "执行细化说明", "下一步",
        )
        stop = "|".join(re.escape(item) for item in headings)
        pattern = rf"(?ms)^\s*{re.escape(heading)}\s*:\s*(.*?)(?=^\s*(?:{stop})\s*:|\Z)"
        match = re.search(pattern, prompt)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _assigned_semantic_step(prompt: str) -> str:
        """Read the canonical current-step block, not similarly named history."""
        patterns = (
            r"(?ims)^\s*分配的 GUI/视觉 当前语义步骤[^\n]*:\s*\n(.*?)(?=^\s*current_step_source\s*=)",
            r"(?ims)^\s*Assigned GUI/visual current semantic step[^\n]*:\s*\n(.*?)(?=^\s*current_step_source\s*=)",
            r"(?ims)^\s*当前执行步骤——只能执行这一项:\s*\n(.*?)(?=^\s*current_step_source\s*=)",
            r"(?ims)^\s*Current step — the only step you may execute:\s*\n(.*?)(?=^\s*current_step_source\s*=)",
        )
        for pattern in patterns:
            match = re.search(pattern, str(prompt or ""))
            if match:
                return match.group(1).strip()
        return ""

    @classmethod
    def _build_executor_target_contract(cls, prompt: str) -> str:
        """Build the downstream target from the explicit current-task block only."""
        source = str(prompt or "")
        canonical = re.search(
            r"(?ims)^\s*CURRENT_MANAGER_TASK_CONTRACT_BEGIN\s*\n(.*?)^\s*CURRENT_MANAGER_TASK_CONTRACT_END\s*$",
            source,
        )
        if canonical:
            block = canonical.group(1)

            def field(labels: tuple[str, ...], stops: tuple[str, ...]) -> str:
                label_pattern = "|".join(re.escape(label) for label in labels)
                stop_pattern = "|".join(re.escape(label) for label in stops)
                match = re.search(
                    rf"(?ims)^\s*(?:{label_pattern})\s*[:：]\s*(.+?)(?=^\s*(?:{stop_pattern})\s*[:：]|\Z)",
                    block,
                )
                return match.group(1).strip() if match else ""

            task = field(("任务", "Task"), ("执行步骤", "Execution step", "验收标准", "Acceptance", "边界", "Boundary", "语义步骤 ID", "Semantic step ID"))
            execution_step = field(("执行步骤", "Execution step"), ("验收标准", "Acceptance", "边界", "Boundary", "语义步骤 ID", "Semantic step ID"))
            child_match = re.search(r"(?im)^\s*(?:本轮小步骤 ID|当前小步骤 ID)\s*[:：]\s*([^\s]+)", block)
            step_match = re.search(r"(?im)^\s*(?:语义步骤 ID|Semantic step ID)\s*[:：]\s*([^\s]+)", block)
            semantic_step_id = (child_match or step_match).group(1).strip() if (child_match or step_match) else "unknown"
        else:
            # An unmarked full prompt can contain Manager history, audit
            # quotations and a second route description. Do not guess which
            # field is current; only the host-generated sentinel is trusted.
            task = ""
            execution_step = ""
            semantic_step_id = "unknown"

        task = task or "Manager 未提供可识别的当前任务；不要执行修改，报告协议错误。"
        execution_step = execution_step or task
        supervisor_feedback_match = re.search(
            r"(?ims)^【监督器直接反馈给 Executor 与动作判断器】\s*\n(.*?)(?=^\s*$|\Z)",
            source,
        )
        supervisor_feedback = supervisor_feedback_match.group(1).strip() if supervisor_feedback_match else ""
        feedback_line = (
            f"\n监督器本轮纠错要求（仅修正当前任务的执行判断，不得改变任务目标）：{supervisor_feedback}"
            if supervisor_feedback else ""
        )
        return (
            "当前 Manager 任务与执行细化（任务定义目标；步骤只能细化如何完成该目标）：\n"
            f"持久语义步骤 ID：{semantic_step_id}\n"
            f"任务：{task}\n"
            f"当前执行步骤：{execution_step}\n"
            "通用保护：只操作任务明确指定的对象；不改动任何非目标对象，也不保存，除非当前任务明确要求。\n"
            f"{feedback_line}\n"
            "执行步骤不得改变任务中的对象、目标状态或验收结果；若步骤与任务冲突，只能拒绝该步骤并报告冲突。"
            "如任务本身有歧义或信息不足，暂停并说明缺口；不得从旧轮次或其他计划字段补造目标。"
        )

    async def _validate_manager_execution_step(
        self,
        manager_task_contract: str,
        *,
        request_id: str,
        timeout_seconds: float,
    ) -> dict[str, object]:
        """Check the Manager's operational step remains subordinate to its task."""
        task_match = re.search(r"(?im)^\s*任务\s*[:：]\s*(.+)$", manager_task_contract)
        # Execution steps are often formatted as a multi-line block, with an
        # ID on the heading line and the actual instruction on the next line.
        # A single-line ``(.+)$`` silently captured only that ID and caused
        # the semantic gate to reject a valid, actionable step.
        step_match = re.search(
            r"(?ims)^\s*当前执行步骤\s*[:：]\s*(.*?)(?=^\s*(?:通用保护|监督器本轮纠错要求)[^\n]*[:：]|\Z)",
            manager_task_contract,
        )
        task = task_match.group(1).strip() if task_match else ""
        step = step_match.group(1).strip() if step_match else ""
        if not task or not step:
            return {"allowed": False, "decision": "UNCERTAIN", "reason": "任务或执行步骤缺失"}
        normalize = lambda value: re.sub(r"\s+", "", value).strip("。；;，, ").lower()
        if normalize(task) == normalize(step):
            return {"allowed": True, "decision": "ALLOW_SUBSTEP", "reason": "执行步骤与任务一致，无需另行细化", "checked": False}
        if self.backend is None:
            return {"allowed": False, "decision": "UNCERTAIN", "reason": "缺少语义门控模型，不能验证执行步骤与任务的关系", "checked": True}
        step_id_match = re.search(r"(?im)^\s*持久语义步骤 ID\s*[:：]\s*([^\s]+)", manager_task_contract)
        step_id = step_id_match.group(1).strip() if step_id_match else "unknown"
        gate_prompt = (
            "你是 Manager 执行步骤一致性审核器。判断‘当前执行步骤’是否是‘Manager 当前任务’的具体细化，"
            "而不是换成无关或相反的另一个任务。任务是唯一目标来源；步骤可以说明打开应用、切页、缩放、"
            "定位对象或执行局部操作，只要这些动作服务于该任务即可。若任务本身已经具体，执行步骤可以与任务相同；"
            "不得把目标对象或预期结果换掉。\n\n"
            f"Manager 当前任务：{task}\n"
            f"当前执行步骤：{step}\n"
            "只有当步骤确实服务于该任务时才返回 ALLOW_SUBSTEP；若目标无关、对象被替换、或步骤与任务相反，返回 REJECT；"
            "证据不足返回 UNCERTAIN。只返回 JSON："
            '{"decision":"ALLOW_SUBSTEP|REJECT|UNCERTAIN",'
            f'"current_step_id":"{step_id}","reason":"简短说明任务与步骤的关系"}}'
        )
        try:
            await self.backend.rotate_role_session("semantic_step_judge")
            result = await self.backend.request(
                role="semantic_step_judge",
                prompt=gate_prompt,
                request_id=f"{request_id}_task_step_gate",
            timeout_seconds=self._action_loop_request_timeout(timeout_seconds),
            )
            judgment = _parse_semantic_step_judgment(result.get("text"), step_id)
            if judgment is None:
                return {"allowed": False, "decision": "UNCERTAIN", "reason": "步骤一致性审核未返回有效 JSON", "checked": True}
            return {
                "allowed": judgment["decision"] == "ALLOW_SUBSTEP",
                "decision": judgment["decision"],
                "reason": judgment["reason"],
                "checked": True,
            }
        except Exception as exc:  # noqa: BLE001 - reject unvalidated routes
            return {
                "allowed": False,
                "decision": "UNCERTAIN",
                "reason": f"步骤一致性审核失败：{type(exc).__name__}: {exc}",
                "checked": True,
            }

    async def _run_codex_loop(self, prompt: str, env, budget: EpisodeBudget, request_id: str) -> EpisodeResult:
        """Run the Codex Executor loop until the current semantic step ends.

        This is intentionally generic: the Manager supplies the semantic step,
        Codex supplies actions, and the independent verifier only decides
        whether the local step should continue.  The Auditor is called by HOr
        after this method returns.
        """
        started = time.monotonic()
        action_records: list[dict[str, object]] = []
        task_relevant_notes: list[str] = []
        recovery_events: list[dict[str, object]] = []
        events_path = self.workspace / "action_evidence" / "events.jsonl"
        events_path.parent.mkdir(parents=True, exist_ok=True)
        if self.operator_guidance:
            manager_task_contract = (
                "人工指导模式原始任务：\n" + str(prompt or "").strip()
            )
        else:
            manager_task_contract = self._build_executor_target_contract(prompt)
        active_progress = SemanticProgressLedger.load(self.workspace / "semantic_progress.json").active_step()
        reading_step_id = str((active_progress or {}).get("step_id") or self._extract_semantic_step_id(prompt))
        reading_goal = str((active_progress or {}).get("goal") or manager_task_contract)
        reading_scope_id = scope_for_step(reading_step_id, reading_goal)
        reading_ledger = ReadingProgressLedger.load(self._reading_progress_path)
        reading_context = reading_ledger.render_context(reading_scope_id, role="gui_executor")
        round_index = _round_index_from_prompt(prompt, self._sequence)
        execution_step_gate = (
            {"allowed": True, "decision": "OPERATOR_DIRECT", "reason": "操作员是唯一任务规划来源", "checked": False}
            if self.operator_guidance
            else await self._validate_manager_execution_step(
                manager_task_contract,
                request_id=request_id,
                timeout_seconds=self._action_loop_request_timeout(float(budget.max_duration_seconds)),
            )
        )
        if not execution_step_gate.get("allowed"):
            reason = str(execution_step_gate.get("reason") or "执行步骤未通过当前任务一致性检查")
            visible = f"Manager 的当前执行步骤未放行，尚未执行 GUI 动作：{reason}"
            events_path = self.workspace / "action_evidence" / "events.jsonl"
            events_path.parent.mkdir(parents=True, exist_ok=True)
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "event": "manager_execution_step_gate",
                    "episode_request_id": request_id,
                    "manager_task_contract": manager_task_contract,
                    **execution_step_gate,
                }, ensure_ascii=False) + "\n")
            return EpisodeResult(
                status="done",
                actions_log=json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": visible}}, ensure_ascii=False),
                metadata={
                    "manual_relay": True,
                    "codex_relay": True,
                    "assistant_visible_output": visible,
                    "request": str(self.relay_dir / request_id),
                    "role": "gui_executor",
                    "action_count": 0,
                    "stop_reason": "manager_execution_step_rejected",
                    "current_manager_task_contract": manager_task_contract,
                    "manager_execution_step_gate": execution_step_gate,
                },
            )
        skill_query = current_skill_query(manager_task_contract, role="gui_executor")
        skill_hints, skill_stats = retrieve_skill_hints(
            self.workspace, skill_query, role="gui_executor", limit=4
        )
        from experiments.longhorizon_osworld.third_party_skill_adapter import retrieve_mmskills

        default_mmskills_root = Path(__file__).resolve().parents[2] / "third_party/MMSkills/skills_library"
        mmskills_root = Path(os.environ.get("OSWORLD_MMSKILLS_DIR") or default_mmskills_root)
        mmskills_hints = retrieve_mmskills(mmskills_root, skill_query, limit=8)
        skill_stats["mmskills"] = {
            "matched": bool(mmskills_hints),
            "count": len(mmskills_hints),
            "skill_names": [item.get("name", "") for item in mmskills_hints],
            "scores": [item.get("score", 0) for item in mmskills_hints],
            "matched_required_any": [item.get("matched_required_any", []) for item in mmskills_hints],
            "library": str(mmskills_root),
        }
        match_candidates, candidate_payloads = build_skill_match_candidates(
            skill_hints, mmskills_hints, limit=12
        )
        first_step_dir = self.relay_dir / request_id / "action_001"
        first_step_dir.mkdir(parents=True, exist_ok=True)
        first_before_path = first_step_dir / "screen_before.png"
        first_before = bytes(await env.screenshot() or b"")
        if not first_before:
            reason = _screenshot_failure_reason(env)
            return EpisodeResult(
                status="error",
                error=f"Executor 没有获得可读桌面截图；本轮未请求动作、未执行 GUI 动作。原因：{reason}",
                metadata={
                    "manual_relay": True,
                    "codex_relay": True,
                    "role": "gui_executor",
                    "request_id": request_id,
                    "action_count": 0,
                    "screenshot_unavailable": True,
                    "screenshot_diagnostic": reason,
                },
            )
        if first_before:
            first_before_path.write_bytes(first_before)
        matcher_stats: dict[str, object] = {
            "status": "skipped_no_candidates" if not match_candidates else "pending",
            "candidate_count": len(match_candidates),
            "candidates": [
                {
                    "candidate_id": item["candidate_id"],
                    "name": item["name"],
                    "source": item["source"],
                    "rule_score": (
                        candidate_payloads[item["candidate_id"]]["payload"].get("retrieval_score")
                        or candidate_payloads[item["candidate_id"]]["payload"].get("score")
                    ),
                }
                for item in match_candidates
            ],
        }
        if match_candidates and self.backend is not None and not self.operator_guidance:
            matcher_context = skill_query.split("ACTION_SUCCESS:", 1)[0].strip()
            try:
                matcher_result = await self.backend.request(
                    role="skill_matcher",
                    prompt=build_skill_match_prompt(
                        role="gui_executor",
                        task_context=matcher_context,
                        candidates=match_candidates,
                    ),
                    image_paths=[first_before_path] if first_before_path.exists() else [],
                    request_id=f"{request_id}_skill_match",
                    timeout_seconds=self._action_loop_request_timeout(min(90.0, float(budget.max_duration_seconds) - (time.monotonic() - started))),
                )
                decision = parse_skill_match_decision(
                    str(matcher_result.get("text") or ""),
                    {str(item["candidate_id"]) for item in match_candidates},
                )
                selected_id = decision.get("selected_candidate_id") if decision else None
                selected = candidate_payloads.get(str(selected_id)) if selected_id else None
                if selected:
                    if selected["source"] == "workspace":
                        skill_hints = [selected["payload"]]
                        mmskills_hints = []
                    else:
                        skill_hints = []
                        mmskills_hints = [selected["payload"]]
                    matcher_stats.update({
                        "status": "selected",
                        "selected_candidate_id": selected_id,
                        "selected_name": next(
                            item["name"] for item in match_candidates
                            if item["candidate_id"] == selected_id
                        ),
                        "confidence": decision.get("confidence"),
                        "reason": decision.get("reason"),
                    })
                elif decision is not None:
                    skill_hints = []
                    mmskills_hints = []
                    matcher_stats.update({
                        "status": "none_applicable",
                        "confidence": decision.get("confidence"),
                        "reason": decision.get("reason"),
                    })
                else:
                    skill_hints = []
                    mmskills_hints = []
                    matcher_stats["status"] = "invalid_response_no_injection"
                matcher_stats["relay_metrics"] = {
                    key: matcher_result.get(key)
                    for key in ("request_id", "latency_ms", "model_generation_ms", "status")
                }
            except Exception as exc:  # noqa: BLE001 - fail closed rather than inject rule Top-1
                skill_hints = []
                mmskills_hints = []
                matcher_stats.update({
                    "status": "error_no_injection",
                    "error": f"{type(exc).__name__}: {exc}",
                })
        elif match_candidates:
            skill_hints = []
            mmskills_hints = []
            matcher_stats["status"] = "skipped_no_codex_backend_no_injection"
        skill_stats["semantic_reranker"] = matcher_stats

        if mmskills_hints:
            replaced_ids = {
                str((item.get("metadata") or {}).get("runtime_skill_id") or "")
                for item in mmskills_hints
                if isinstance(item.get("metadata"), dict)
                and str((item.get("metadata") or {}).get("runtime_skill_id") or "").strip()
            }
            if replaced_ids:
                skill_hints = [
                    item for item in skill_hints
                    if str(item.get("skill_id") or "") not in replaced_ids
                ]
                skill_stats["mmskills"]["replaced_legacy_skill_ids"] = sorted(replaced_ids)

        executor_base_prompt = manager_task_contract + render_skill_context(
            skill_hints, role="gui_executor"
        )
        executor_base_prompt += (
            "\n\n滚动动作：优先使用 SCROLL_PIXELS。先看当前截图，估算目标内容还差多少屏幕像素才进入/离开目标范围，"
            "把‘阅读位置希望向下/向右推进的距离’填入 content_scroll_delta_y_px/content_scroll_delta_x_px（向下/向右为正）。"
            "再从同一截图估算可视内容区域尺寸和滚动条滑块尺寸，分别填 viewport_height_px/thumb_height_px、"
            "viewport_width_px/thumb_width_px；start_x/start_y 放在对应滑块内部。执行层会按滑块/视口比例换算，"
            "单次最多移动当前视口的四分之一，超出部分分步执行并在新截图后重新估算，避免一跳跨过大量内容。"
            "不要凭感觉直接猜滑块位移。只有滚动条不可见或不可拖动时，才使用旧 SCROLL 滚轮动作。"
        )
        if reading_context:
            executor_base_prompt += "\n\n" + reading_context
        if mmskills_hints:
            executor_base_prompt += (
                "\n\n当前子任务经 Codex 匹配到的 MMSkills 能力参考（结合当前步骤使用，不是固定脚本）：\n"
                + json.dumps(mmskills_hints, ensure_ascii=False, indent=2)
                + "\n只采用与当前目标相关的思路，不照搬示例应用、对象、坐标或步骤。"
            )
        if self.enable_action_batches:
            next_prompt = (
                executor_base_prompt
                + "\n\n当前运行强制使用批量动作模式。每次必须输出一个至少包含 2 个 GUI 动作的 BATCH；"
                + "把无需中间截图、结果可预判的连续动作尽量放进同一个 BATCH；需要看界面结果才能决定的地方就结束当前批次。"
                + "不得输出单个 GUI 动作，也不要用重复点击、无目的等待或无关操作凑数。"
                + '批次格式：{"action_type":"BATCH","actions":[{"action_type":"CLICK","parameters":{"x":1,"y":1}},{"action_type":"TYPING","parameters":{"text":"..."}}]}。'
                + "宿主会连续执行批次中的动作，中途不向模型返回截图；批次结束后才截图并统一审核。"
                + "只把当前截图和当前任务已足以确定、无需中间截图即可连续执行的动作放进同一批次；"
                + "不得猜测菜单、对话框或页面加载后的状态，不得越过当前语义步骤。"
                + "批次动作类型限于 CLICK、DOUBLE_CLICK、RIGHT_CLICK、MOVE_TO、TYPING、PRESS、HOTKEY、SCROLL、SCROLL_PIXELS、DRAG_FROM_TO、WAIT。"
                + "批次只能包含当前语义步骤内的 GUI 动作；不得包含 DONE、STOP、REPORT 或其他控制动作。"
                + "动作完成后宿主会提供结果；只能继续当前语义步骤，不得执行后续 Manager 步骤。"
                + "选择动作时优先直接改变目标状态并产生可观察进展；不要为了试探而重复点击、打开无关菜单或做无法验证价值的微小调整。"
            )
        else:
            next_prompt = (
                executor_base_prompt
                + "\n\n只输出一个 JSON 动作对象，不要输出 Markdown 或解释。"
                + "动作完成后宿主会提供动作结果；只能继续当前语义步骤，不得执行后续 Manager 步骤。"
                + "选择动作时优先直接改变目标状态并产生可观察进展；不要为了试探而重复点击、打开无关菜单或做无法验证价值的微小调整。"
            )
        stop_reason = "step_budget_exhausted"
        last_visible = ""
        pending_action_feedback: dict[str, object] | None = None
        pending_feedback_action: dict[str, object] | None = None
        pending_feedback_screenshots: list[Path] = []
        direct_supervision_active = False
        operator_guidance_preprovided = False
        pending_operator_guidance_text = ""
        current_operator_guidance = ""
        proposal_index = 0
        # ``max_steps`` limits actions actually sent to the desktop. A proposal
        # rejected by the feedback guard is not a GUI action and must not spend
        # that budget; REVISE therefore has no fixed retry-count limit.
        while len(action_records) < self.max_steps:
            proposal_index += 1
            step_index = proposal_index
            if float(budget.max_duration_seconds) - (time.monotonic() - started) < 20.0:
                stop_reason = "episode_timeout"
                break
            step_dir = self.relay_dir / request_id / f"action_{step_index:03d}"
            step_dir.mkdir(parents=True, exist_ok=True)
            before_path = step_dir / "screen_before.png"
            if step_index == 1 and first_before_path.exists():
                before_path = first_before_path
                before = first_before
            else:
                before = await env.screenshot()
                before_path.write_bytes(bytes(before or b""))
            if not before:
                reason = _screenshot_failure_reason(env)
                return EpisodeResult(
                    status="error",
                    error=f"Executor 在动作前未获得可读截图；停止本轮，未继续向 GUI 派发动作。原因：{reason}",
                    metadata={
                        "manual_relay": True,
                        "codex_relay": True,
                        "role": "gui_executor",
                        "request_id": request_id,
                        "action_count": len(action_records),
                        "screenshot_unavailable": True,
                        "screenshot_diagnostic": reason,
                    },
                )
            if self.operator_guidance:
                if operator_guidance_preprovided:
                    operator_guidance_preprovided = False
                else:
                    guidance_result = await self._await_operator_guidance(
                        next_prompt,
                        request_id,
                        step_index,
                        before_path,
                        manager_task_contract,
                        action_records,
                        float(budget.max_duration_seconds) - (time.monotonic() - started),
                    )
                    if isinstance(guidance_result, EpisodeResult):
                        return guidance_result
                    if guidance_result.get("checkpoint_request"):
                        if self.action_checkpoint_callback is None:
                            recovery_events.append({
                                "type": "operator_checkpoint_unavailable",
                                "step": step_index,
                                "reason": "QEMU 快照没有启用；本次请求未交给 Executor",
                            })
                            print("【检查点未保存】QEMU 完整快照未启用；这条指令没有发送给执行器。", flush=True)
                        else:
                            note = str(guidance_result.get("checkpoint_note") or "")
                            saved = await asyncio.to_thread(
                                self.action_checkpoint_callback,
                                self._executed_gui_action_count,
                                bytes(before or b""),
                                {
                                    "checkpoint_reason": "operator_declared_milestone",
                                    "milestone_note": note,
                                    "episode_request_id": request_id,
                                    "episode_step": step_index,
                                    "operator_guidance": guidance_result.get("guidance"),
                                },
                            )
                            self._last_checkpoint_attempt_monotonic = time.monotonic()
                            if saved:
                                self._last_confirmed_checkpoint_monotonic = self._last_checkpoint_attempt_monotonic
                                if self.action_checkpoint_interval > 0:
                                    self._next_action_checkpoint = (
                                        self._executed_gui_action_count + self.action_checkpoint_interval
                                    )
                        # A checkpoint command is a control message, not a GUI
                        # instruction. Refresh the screenshot and ask again.
                        continue
                    current_operator_guidance = str(guidance_result.get("guidance") or "").strip()
                    if self.operator_guidance:
                        next_prompt = self._operator_guided_executor_prompt(
                            executor_base_prompt, current_operator_guidance
                        )
                    else:
                        next_prompt = guidance_result["prompt"]
                    started += float(guidance_result.get("wait_seconds") or 0.0)
            relay_result = None
            recovery_attempt = 0
            stop_for_budget = False
            while relay_result is None:
                try:
                    relay_result = await self.backend.request(
                        role="gui_executor",
                        prompt=next_prompt,
                        image_paths=[before_path],
                        request_id=(
                            f"{request_id}_a{step_index:03d}"
                            if recovery_attempt == 0
                            else f"{request_id}_a{step_index:03d}_recovery{recovery_attempt}"
                        ),
                        timeout_seconds=self._action_loop_request_timeout(float(budget.max_duration_seconds) - (time.monotonic() - started)),
                    )
                except Exception as exc:  # noqa: BLE001
                    # A nearly exhausted episode cannot give a fresh model
                    # request enough time to answer. Hand the observed state
                    # to the Auditor instead of misclassifying it as a
                    # provider outage and terminating the whole HOr run.
                    if (
                        not self.disable_action_loop_timeout
                        and float(budget.max_duration_seconds) - (time.monotonic() - started) < 20.0
                    ):
                        stop_reason = "episode_timeout"
                        stop_for_budget = True
                        recovery_events.append({
                            "type": "executor_budget_handoff",
                            "step": step_index,
                            "error": f"{type(exc).__name__}: {exc}",
                            "action_count": len(action_records),
                        })
                        break
                    if recovery_attempt >= self.relay_recovery_attempts:
                        return EpisodeResult(
                            status="error",
                            error=f"Codex Relay Executor 失败：{exc}",
                            metadata={
                                "codex_relay": True,
                                "role": "gui_executor",
                                "request_id": request_id,
                                "action_count": len(action_records),
                                "recovery_events": recovery_events,
                            },
                        )
                    recovery_attempt += 1
                    # No structured action reached the host, so no GUI action
                    # was executed. Recreate the transport and continue the
                    # same semantic step from a fresh screenshot.
                    try:
                        await self.backend.rotate_role_session(
                            "gui_executor", restart_process=True
                        )
                    except Exception as reset_exc:  # noqa: BLE001
                        return EpisodeResult(
                            status="error",
                            error=f"Codex Relay Executor 恢复失败：{reset_exc}",
                            metadata={
                                "codex_relay": True,
                                "role": "gui_executor",
                                "request_id": request_id,
                                "action_count": len(action_records),
                                "recovery_events": recovery_events,
                            },
                        )
                    before = await env.screenshot()
                    before_path.write_bytes(bytes(before or b""))
                    if not before:
                        reason = _screenshot_failure_reason(env)
                        return EpisodeResult(
                            status="error",
                            error=f"Executor 通信恢复后未获得可读截图；未执行新动作。原因：{reason}",
                            metadata={
                                "manual_relay": True,
                                "codex_relay": True,
                                "role": "gui_executor",
                                "request_id": request_id,
                                "action_count": len(action_records),
                                "screenshot_unavailable": True,
                                "screenshot_diagnostic": reason,
                                "recovery_events": recovery_events,
                            },
                        )
                    recovery_events.append(
                        {
                            "type": "executor_transport_recovery",
                            "step": step_index,
                            "attempt": recovery_attempt,
                            "error": f"{type(exc).__name__}: {exc}",
                            "executed_action_uncertain": False,
                            "action_count": len(action_records),
                        }
                    )
                    next_prompt = (
                        executor_base_prompt
                        + "\n\n这是同一语义步骤的通信恢复。上一请求未返回可执行动作，宿主没有执行它。"
                        + "请根据这张最新截图继续当前步骤，不要重复已完成动作。"
                        + "\n已完成动作摘要:\n"
                        + self._compact_action_history(action_records)
                        + "\n只输出下一个完整 JSON 动作对象。"
                    )
            if stop_for_budget:
                break
            response = relay_result.get("structured_action")
            if not isinstance(response, dict):
                # A truncated model message is a protocol failure, not a
                # provider outage.  Nothing has been executed yet, so retry
                # once in the same Executor thread with a compact response
                # request before handing the evidence to the Auditor.
                retry_prompt = (
                    next_prompt
                    + "\n\n上一次动作响应不完整或不是合法 JSON，尚未执行任何动作。"
                    + (
                        (
                            "请只返回一个完整、紧凑、合法的 BATCH JSON，包含一个或多个操作员明确要求的 GUI 动作；"
                            if self.operator_guidance
                            else "请只返回一个完整、紧凑、合法的 BATCH JSON，包含至少 2 个当前可预测的 GUI 动作；"
                        )
                        if self.enable_action_batches
                        else "请只返回一个完整、紧凑、合法的 JSON 动作对象；"
                    )
                    + "不要输出 Markdown、解释或多余文本。"
                )
                try:
                    retry_result = await self.backend.request(
                        role="gui_executor",
                        prompt=retry_prompt,
                        image_paths=[before_path],
                        request_id=f"{request_id}_a{step_index:03d}_protocol_retry",
                        timeout_seconds=self._action_loop_request_timeout(float(budget.max_duration_seconds) - (time.monotonic() - started)),
                    )
                except Exception as exc:  # noqa: BLE001 - preserve provider diagnostics
                    return EpisodeResult(
                        status="error",
                        error=f"Codex Relay Executor 协议重试失败：{exc}",
                        metadata={"codex_relay": True, "role": "gui_executor", "request_id": request_id, "action_count": len(action_records), "relay_metrics": relay_result, "protocol_retry": True},
                    )
                response = retry_result.get("structured_action")
                if not isinstance(response, dict):
                    raw_response = str(retry_result.get("text") or relay_result.get("text") or "").strip()
                    return EpisodeResult(
                        status="done",
                        actions_log=json.dumps(
                            {"type": "item.completed", "item": {"type": "agent_message", "text": "ACTION_PROTOCOL_ERROR: Executor 返回的动作 JSON 不完整，未执行动作。"}},
                            ensure_ascii=False,
                        ),
                        error="Executor 动作协议错误：两次响应均不是完整 GUI 动作 JSON",
                        metadata={
                            "codex_relay": True,
                            "role": "gui_executor",
                            "request_id": request_id,
                            "action_count": len(action_records),
                            "action_result": "ACTION_FAILED",
                            "failure_kind": "action_protocol_error",
                            "protocol_retry": True,
                            "raw_action_response": raw_response,
                            "relay_metrics": retry_result,
                        },
                    )
                relay_result = retry_result
            action_type = str(response.get("action_type") or "").upper()
            parameters = response.get("parameters")
            if not isinstance(parameters, dict):
                parameters = {}
            batch_actions: list[dict[str, object]] | None = None
            if action_type == "BATCH":
                raw_batch = response.get("actions")
                allowed_batch_types = {
                    "CLICK", "DOUBLE_CLICK", "RIGHT_CLICK", "MOVE_TO", "TYPING",
                    "PRESS", "HOTKEY", "SCROLL", "SCROLL_PIXELS",
                    "DRAG_FROM_TO", "DRAG_TO", "WAIT",
                }
                batch_error = None
                if not self.enable_action_batches:
                    batch_error = "当前执行配置为 single，不接受 BATCH 响应"
                elif not isinstance(raw_batch, list):
                    batch_error = "BATCH.actions 必须是动作数组"
                elif len(raw_batch) < 1:
                    batch_error = "BATCH.actions 至少需要一个 GUI 动作"
                elif len(raw_batch) > self.max_steps - len(action_records):
                    batch_error = "批次动作数超过本轮剩余动作预算"
                else:
                    normalized_batch: list[dict[str, object]] = []
                    for batch_index, item in enumerate(raw_batch, start=1):
                        if not isinstance(item, dict):
                            batch_error = f"批次第 {batch_index} 项不是 JSON 对象"
                            break
                        item_type = str(item.get("action_type") or "").upper().strip()
                        item_parameters = item.get("parameters")
                        if item_type not in allowed_batch_types:
                            batch_error = (
                                f"批次第 {batch_index} 项动作类型 {item_type or '空'} 不允许；"
                                "批次不能包含控制动作或未知动作"
                            )
                            break
                        if not isinstance(item_parameters, dict):
                            batch_error = f"批次第 {batch_index} 项 parameters 必须是 JSON 对象"
                            break
                        normalized_batch.append({
                            "action_type": item_type,
                            "parameters": item_parameters,
                            **({"action_contract": item.get("action_contract")} if item.get("action_contract") is not None else {}),
                            **({"note": item.get("note")} if item.get("note") is not None else {}),
                        })
                    if batch_error is None:
                        batch_actions = normalized_batch
                if batch_error:
                    recovery_events.append({
                        "type": "action_batch_rejected",
                        "step": step_index,
                        "reason": batch_error,
                        "executed_action_count": 0,
                    })
                    next_prompt = (
                        executor_base_prompt
                        + "\n\n刚才的 BATCH 未执行，原因："
                        + batch_error
                        + (
                            "。请根据当前截图重新输出至少 1 个、且不超过本轮剩余动作预算的合法 BATCH；"
                            "每个动作都必须服务于当前目标，不得用无意义动作凑数。"
                            if self.enable_action_batches
                            else "。请根据当前截图输出一个合法的单动作 JSON 对象。"
                        )
                    )
                    continue
                action = {"action_type": "BATCH", "actions": batch_actions or []}
                action_type = "BATCH"
                parameters = {}
            if (
                self.enable_action_batches
                and batch_actions is None
                and action_type not in {"DONE", "STOP", "REPORT", "SUMMARY"}
            ):
                # Batch mode is a protocol requirement, not a suggestion. Do
                # not execute an isolated GUI action; ask the Executor to
                # return a useful, bounded action sequence instead.
                recovery_events.append({
                    "type": "single_action_rejected_in_batch_mode",
                    "step": step_index,
                    "proposed_action_type": action_type,
                    "executed_action_count": 0,
                    "reason": "batch mode requires at least two GUI actions in one BATCH response",
                })
                next_prompt = (
                    executor_base_prompt
                    + "\n\n刚才返回的是单个 GUI 动作，未执行。当前模式强制要求 BATCH，"
                    + "请基于最新截图把可预判、无需中途截图的连续 GUI 动作尽量合并，输出至少 2 个动作的 BATCH JSON。"
                    + "动作必须属于当前语义步骤、可在没有中间截图的情况下安全连续执行；不得重复、无关或为了凑数添加动作。"
                )
                continue
            if direct_supervision_active and action_type in {"REPORT", "SUMMARY"}:
                # In correction mode, an Executor report is a completion/stop
                # claim. Let the direct supervisor adjudicate it from the
                # current screenshot instead of ending the loop on self-report.
                parameters = {"executor_report": parameters}
                action_type = "DONE"
            if batch_actions is None:
                action = {"action_type": action_type, "parameters": parameters}
            # STOP/DONE are control requests, not GUI actions. Once an action
            # has failed and correction mode is active, the direct supervisor
            # decides whether to continue or return the step to Manager.
            if action_type in {"STOP", "DONE"}:
                direct_supervision_active = True
            use_direct_supervision = direct_supervision_active
            if (
                pending_action_feedback is not None
                and pending_feedback_action is not None
                and not use_direct_supervision
                and not self.operator_guidance
            ):
                feedback_check = await self._gate_next_action_after_feedback(
                    manager_task_contract=manager_task_contract,
                    previous_action=pending_feedback_action,
                    previous_feedback=pending_action_feedback,
                    proposed_action=action,
                    screenshot_paths=[*pending_feedback_screenshots, before_path],
                    request_id=request_id,
                    step_index=step_index,
                    remaining_seconds=max(
                        1.0,
                        float(budget.max_duration_seconds) - (time.monotonic() - started),
                    ),
                    recovery_events=recovery_events,
                )
                guard_event = {
                    "event": "action_feedback_preflight",
                    "episode_request_id": request_id,
                    "episode_step": step_index,
                    "executed_gui_action_count": self._executed_gui_action_count,
                    "proposed_action": action,
                    "decision": feedback_check.get("decision"),
                    "reason": feedback_check.get("reason"),
                    "guidance": feedback_check.get("guidance"),
                    "previous_action": pending_feedback_action,
                    "previous_feedback": pending_action_feedback,
                }
                with events_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(guard_event, ensure_ascii=False) + "\n")
                gate_decision = str(feedback_check.get("decision") or "BLOCK").upper()
                if gate_decision != "ALLOW":
                    recovery_events.append(
                        {
                            "type": "action_feedback_proposal_rejected",
                            "step": step_index,
                            "semantic_step_id": pending_action_feedback.get("semantic_step_id"),
                            "proposal": action,
                            "decision": gate_decision,
                            "reason": feedback_check.get("reason"),
                            "guidance": feedback_check.get("guidance"),
                            "action_count": len(action_records),
                        }
                    )
                    if gate_decision == "REVISE":
                        revision_guidance = str(feedback_check.get("guidance") or "").strip()
                        next_prompt = (
                            executor_base_prompt
                            + "\n\nHarness 执行前检查未放行你刚提交的候选动作；该动作尚未发送到桌面。"
                            + f"\n检查原因：{feedback_check.get('reason') or '候选动作没有回应上一动作纠正意见'}。"
                            + f"\n需要调整：{revision_guidance}"
                            + "\n上一动作纠正意见："
                            + json.dumps(pending_action_feedback, ensure_ascii=False)
                            + "\n请只根据当前截图，重新提出一个回应纠正意见、且不重复上一失败做法的 JSON 动作。"
                        )
                        continue
                    stop_reason = "action_feedback_preflight_blocked"
                    last_visible = (
                        "ACTION_FEEDBACK_PREFLIGHT_BLOCKED: 候选动作未执行；"
                        f"检查结论={gate_decision}；原因={feedback_check.get('reason') or '未能验证其遵循纠正意见'}；"
                        f"纠正建议={feedback_check.get('guidance') or '保留当前目标并重新规划动作'}。"
                    )
                    break
                pending_action_feedback = None
                pending_feedback_action = None
                pending_feedback_screenshots = []
            if action_type in {"REPORT", "SUMMARY"}:
                if self.operator_guidance:
                    recovery_events.append({
                        "type": "operator_mode_non_gui_report_rejected",
                        "step": step_index,
                        "operator_guidance": current_operator_guidance,
                        "report": parameters,
                    })
                    next_prompt = self._operator_guided_executor_prompt(
                        executor_base_prompt,
                        current_operator_guidance,
                        "上次只返回了文字报告，没有执行 GUI 动作。只根据操作员的当前指导，"
                        "在最新截图上按上方规定格式输出对应的 GUI 动作；不要根据监督器或其他角色建议改换目标。",
                    )
                    continue
                # A report is a generic non-GUI completion of an observation
                # or verification subtask.  It must not be sent to the desktop
                # controller as if it were a mouse/keyboard action.
                report_text = json.dumps(parameters, ensure_ascii=False)
                return EpisodeResult(
                    status="done",
                    actions_log=json.dumps(
                        {"type": "item.completed", "item": {"type": "agent_message", "text": report_text}},
                        ensure_ascii=False,
                    ),
                    metadata={
                        "codex_relay": True,
                        "role": "gui_executor",
                        "request_id": request_id,
                        "action_count": len(action_records),
                        "assistant_visible_output": report_text,
                        "report_action": True,
                    },
                )
            contract_raw = response.get("action_contract")
            # Codex Relay uses the native GUI action contract: a drag is
            # defined by its explicit start/end coordinates.  The optional
            # semantic action_contract is not a prerequisite here; requiring
            # model-authored safety metadata caused valid moves to be rejected.
            # The legacy manual relay below retains its stricter validation.
            contract = None
            validation_error = None
            execution_error = validation_error
            action_execution_details: dict[str, object] | list[dict[str, object]] | None = None
            control_request = action_type in {"STOP", "DONE"}
            batch_execution_results: list[dict[str, object]] = []
            batch_id = f"{request_id}:batch:{step_index:03d}" if batch_actions is not None else None
            if batch_actions is not None and execution_error is None:
                (
                    batch_execution_results,
                    batch_detail_records,
                    batch_error,
                ) = await asyncio.to_thread(
                    self._execute_action_batch,
                    env.desktop_env.controller,
                    batch_actions,
                )
                action_execution_details = batch_detail_records
                if batch_error:
                    execution_error = batch_error
            elif execution_error is None and action_type not in {"WAIT", "DONE", "STOP"}:
                current_action = action
                batch_index = 1
                current_type = str(current_action.get("action_type") or "").upper()
                current_parameters = current_action.get("parameters")
                if not isinstance(current_parameters, dict):
                    current_parameters = {}
                current_details: dict[str, object] | None = None
                current_error = None
                try:
                    if current_type == "DRAG_FROM_TO":
                        await asyncio.to_thread(
                            self._execute_drag_from_to,
                            env.desktop_env.controller,
                            current_parameters,
                        )
                    elif current_type == "SCROLL_PIXELS":
                        current_details = await asyncio.to_thread(
                            self._execute_scroll_pixels,
                            env.desktop_env.controller,
                            current_parameters,
                        )
                    else:
                        await asyncio.to_thread(
                            env.desktop_env.controller.execute_action,
                            current_action,
                        )
                except Exception as exc:  # noqa: BLE001
                    current_error = f"{type(exc).__name__}: {exc}"
                    execution_error = current_error
                batch_execution_results.append({
                    "batch_index": batch_index,
                    "action": current_action,
                    "action_result": "ACTION_FAILED" if current_error else "ACTION_SUCCESS",
                    "execution_error": current_error,
                    "execution_details": current_details,
                })
                if current_details:
                    action_execution_details = current_details
            after_path = step_dir / "screen_after.png"
            if control_request:
                # A model stop/completion request is reviewed by the direct
                # supervisor against the unchanged current screen. It is
                # never dispatched to the desktop controller.
                after = before
                after_path.write_bytes(bytes(after or b""))
            else:
                await asyncio.sleep(0.8)
                after = await env.screenshot()
                after_path.write_bytes(bytes(after or b""))
            after_screenshot_error = None if after else _screenshot_failure_reason(env)
            geometry_check: dict[str, object] = {"status": "not_applicable" if contract is None else "pending_external_observer", "violations": []}
            before_geometry = response.get("observed_geometry_before")
            after_geometry = response.get("observed_geometry_after")
            if contract is not None and isinstance(before_geometry, dict) and isinstance(after_geometry, dict):
                try:
                    violations = geometry_violations(before_geometry, after_geometry, contract)
                    geometry_check = {"status": "violated" if violations else "confirmed", "violations": violations}
                    if violations and execution_error is None:
                        await asyncio.to_thread(self._rollback_last_action, env.desktop_env.controller)
                        execution_error = "动作后几何不变量被破坏，已尝试自动撤销"
                except (ActionContractError, KeyError, TypeError) as exc:
                    geometry_check = {"status": "invalid_observation", "violations": [str(exc)]}
                    execution_error = f"几何观测无效：{exc}"
            action_result = (
                "EXECUTOR_CONTROL_REQUEST" if control_request else
                "ACTION_FAILED" if execution_error or after_screenshot_error else
                "ACTION_SUCCESS"
            )
            retry_feedback = self._retry_feedback(contract, execution_error)
            event = {
                "sequence": self._sequence,
                "episode_request_id": request_id,
                "episode_step": step_index,
                "semantic_step_id": self._extract_semantic_step_id(executor_base_prompt),
                "source": "codex_relay",
                "action": action,
                "action_execution_details": action_execution_details,
                "action_executed": not control_request,
                "args": {"note": str(response.get("note") or "Codex Relay 动作")},
                "action_contract": contract_raw,
                "action_result": action_result,
                "failure_kind": (
                    "screenshot_unavailable" if after_screenshot_error else
                    "safety_rejection" if validation_error else
                    "action_execution_or_postcondition_failure" if execution_error else None
                ),
                "geometry_check": geometry_check,
                "before": {"path": str(before_path)},
                "after": {"path": str(after_path)},
                "screenshot_changed": (
                    bytes(before or b"") != bytes(after)
                    if after
                    else None
                ),
                "screenshot_diagnostic": after_screenshot_error,
                "execution_error": execution_error,
                "operator_guidance": current_operator_guidance if self.operator_guidance else None,
            }
            events_path = self.workspace / "action_evidence" / "events.jsonl"
            events_path.parent.mkdir(parents=True, exist_ok=True)
            with events_path.open("a", encoding="utf-8") as handle:
                if batch_actions is None:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                    action_records.append(event)
                else:
                    batch_events: list[dict[str, object]] = []
                    for batch_index, result in enumerate(batch_execution_results, start=1):
                        result_action = result.get("action")
                        item_event = {
                            **event,
                            "event": "action_batch_item",
                            "action": result_action,
                            "action_execution_details": result.get("execution_details"),
                            "action_result": result.get("action_result"),
                            "execution_error": result.get("execution_error"),
                            "failure_kind": (
                                "screenshot_unavailable" if after_screenshot_error else
                                "action_execution_or_postcondition_failure"
                                if result.get("execution_error") else None
                            ),
                            "batch_id": batch_id,
                            "batch_index": batch_index,
                            "batch_size": len(batch_actions),
                            "batch_review_scope": "initial_and_final_screenshot",
                            "episode_action_index": len(action_records) + batch_index,
                            "action_contract": (
                                result_action.get("action_contract")
                                if isinstance(result_action, dict) else None
                            ),
                        }
                        batch_events.append(item_event)
                        handle.write(json.dumps(item_event, ensure_ascii=False) + "\n")
                    action_records.extend(batch_events)
                    if batch_events:
                        event = batch_events[-1]

            # Count actual controller actions rather than model calls. For a
            # batch, actions after a failed item are NOT_EXECUTED and do not count.
            executed_now = 0
            checkpoint_actions: list[dict[str, object]] = []
            if batch_actions is not None:
                for item in batch_execution_results:
                    if item.get("action_result") in {"ACTION_SUCCESS", "ACTION_FAILED"}:
                        executed_now += 1
                        checkpoint_actions.append(item.get("action") or {})
            elif not control_request:
                executed_now = 1
                checkpoint_actions = [action]
            self._executed_gui_action_count += executed_now
            action_fallback_due = (
                self.action_checkpoint_interval > 0
                and self._executed_gui_action_count >= self._next_action_checkpoint
            )
            time_fallback_due = (
                self.action_checkpoint_time_seconds > 0
                and time.monotonic() - self._last_confirmed_checkpoint_monotonic
                >= self.action_checkpoint_time_seconds
            )
            retry_cooldown_done = (
                time.monotonic() - self._last_checkpoint_attempt_monotonic >= 300.0
            )
            if (
                self.operator_guidance
                and self.action_checkpoint_callback is not None
                and retry_cooldown_done
                and (action_fallback_due or time_fallback_due)
            ):
                reason = "fallback_action_count" if action_fallback_due else "fallback_elapsed_time"
                saved = await asyncio.to_thread(
                    self.action_checkpoint_callback,
                    self._executed_gui_action_count,
                    bytes(after or b""),
                    {
                        "checkpoint_reason": reason,
                        "episode_request_id": request_id,
                        "episode_step": step_index,
                        "operator_guidance": current_operator_guidance,
                        "actions": checkpoint_actions,
                        "action_result": action_result,
                    },
                )
                self._last_checkpoint_attempt_monotonic = time.monotonic()
                if saved:
                    self._last_confirmed_checkpoint_monotonic = self._last_checkpoint_attempt_monotonic
                if action_fallback_due and self.action_checkpoint_interval > 0:
                    self._next_action_checkpoint = (
                        self._executed_gui_action_count + self.action_checkpoint_interval
                    )

            if after_screenshot_error:
                return EpisodeResult(
                    status="error",
                    error=f"动作后截图不可用；已记录本次动作，但跳过视觉判断并停止本轮后续动作。原因：{after_screenshot_error}",
                    actions_log=json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "动作后截图不可用；本轮结果为 UNKNOWN。"}}, ensure_ascii=False),
                    metadata={
                        "manual_relay": True,
                        "codex_relay": True,
                        "role": "gui_executor",
                        "request_id": request_id,
                        "action_count": len(action_records),
                        "screenshot_unavailable": True,
                        "screenshot_diagnostic": after_screenshot_error,
                        "action_records": action_records,
                    },
                )

            if self.operator_guidance:
                # In operator-guidance mode, the operator is the only source
                # of step-by-step direction. Do not call the action verifier,
                # direct supervisor, or feedback gate; their advice must not
                # be appended to or override the operator's next instruction.
                last_visible = (
                    f"{action_result}: {action_type}；操作员指导={current_operator_guidance}；"
                    f"动作后截图已提供给操作员={after_path}"
                )
                if control_request:
                    recovery_events.append({
                        "type": "operator_mode_executor_control_request_ignored",
                        "step": step_index,
                        "action": action,
                        "operator_guidance": current_operator_guidance,
                    })
                    next_prompt = self._operator_guided_executor_prompt(
                        executor_base_prompt,
                        current_operator_guidance,
                        "上次返回的是模型自己的停止/完成标记，没有执行 GUI 动作。只有操作员明确输入结束指令才能结束；"
                        "请按上方规定格式执行操作员当前指导。",
                    )
                else:
                    next_prompt = self._operator_guided_executor_prompt(
                        executor_base_prompt, current_operator_guidance
                    )
                continue

            if self.three_role_mode:
                # In the three-role mode, Executor owns the immediate
                # action/result loop. The round-level Supervisor reviews the
                # accumulated screenshots and decides whether to continue.
                # Do not launch separate action-verifier/advice model calls.
                last_visible = (
                    f"{action_result}: {action_type}；执行错误={execution_error or '无'}；"
                    f"动作后截图={after_path}。本轮目标尚未由监督器验收；"
                    "请根据最新截图继续当前 Manager 子任务，或明确报告当前子任务结果。"
                )
                if control_request:
                    stop_reason = "executor_reported_result"
                    break
                next_prompt = (
                    executor_base_prompt
                    + "\n\n三角色模式：只继续 Manager 当前指定的子任务。"
                    + f"\n上一个 GUI 动作：{action_type}；结果：{action_result}；错误：{execution_error or '无'}。"
                    + "\n请根据最新截图判断下一步，必要时继续操作；不要自行宣布整项任务完成，最终验收由 Supervisor 负责。"
                    + (f"\n重试反馈：{retry_feedback}" if retry_feedback else "")
                    + ("\n请输出 BATCH 动作列表。" if self.enable_action_batches else "\n请只输出下一个 JSON GUI 动作。")
                )
                if step_index % self.executor_session_actions == 0:
                    await self.backend.rotate_role_session("gui_executor")
                    recovery_events.append({
                        "type": "executor_proactive_rotation",
                        "after_step": step_index,
                        "action_count": len(action_records),
                        "restart_process": False,
                    })
                continue

            remaining = max(1.0, float(budget.max_duration_seconds) - (time.monotonic() - started))
            feedback_source = "action_verifier"
            direct_handoff_manager = False
            verifier_prompt = (
                "你是当前动作的独立语义效果判断器。只判断当前唯一目标，不能审计全范围，不能规划后续步骤。\n"
                f"当前 Manager 唯一任务契约:\n{manager_task_contract}\n\n"
                f"本次动作: {json.dumps(action, ensure_ascii=False)}\n"
                f"宿主动作结果: {action_result}; 错误: {execution_error or '无'}\n"
                f"像素滚动的实际换算（若非滚动则为空）: {json.dumps(action_execution_details or {}, ensure_ascii=False)}\n"
                "对比动作前后截图，逐项核对当前步骤的显式验收标准；只有全部达到时才判 PASS。"
                "若任务涉及界面对象，额外报告任务指定的目标对象、截图实际显示被选中或发生变化的对象，以及支持判断的可见证据。"
                "判断对象身份是否影响当前动作：只有任务的验收/保护约束要求区分特定对象时才是必要条件。身份不确定可以让完成状态保持 UNCERTAIN，"
                "但不得自动阻止所有进展；若可控动作能推进可见目标，就明确给出该动作方向并在动作后核验。"
                "若身份确实影响约束，优先提出具体、不同于已失败尝试的证据获取或可撤销探测方案；不得反复说‘先确认身份’，"
                "不得把同名列表轮换、无变化查看或 WAIT 当成有效进展。对象识别要求跨应用通用，不依赖固定控件名称。"
                "切换窗口、打开菜单等准备动作只有在它们本身就是最终目标时才算完成；若目标还要求滚动、显示指定范围、修改或保存，必须继续执行。其他已知 FAIL 不阻塞当前目标。"
                "若当前目标是读取/查找某个界面范围，读到相关内容或从单张清晰完整、无加载遮挡的目标视图确认其为空，均可判完成；目标身份或范围不完整、可见证据冲突时标记 UNCERTAIN 并说明缺口。"
                "控制字段用于程序决定继续、结束或暂停；其余反馈必须是基于前后截图的自然语言指导，不能只填枚举或泛泛地说‘继续尝试’。"
                "必须具体说明：动作实际改变了什么、是否朝目标推进、当前还差什么、下一步应如何调整方向/位置/幅度或改用什么策略，以及为什么不要重复当前动作。"
                "如果截图中出现与原始任务或后续规划直接相关的新资料/数据，额外记下简洁的可见事实和页面、标题、行列或区域出处；也记录目标范围明确为空或没有匹配项这一可见事实，但不要仅凭空白视口推断内容不存在；不相关则返回空列表。"
            "若当前目标涉及阅读、查找或汇总界面内容，额外输出 coverage_updates：按界面自然结构标识本动作实际检查的内容单元，status 只能是 covered/partial/uncertain；不要猜总范围或预设固定单元。非内容检查目标返回空数组。"
            "当本动作是 SCROLL_PIXELS 或 SCROLL 且发生 LOW_PROGRESS、REDUNDANT、FAILED，或滚动越过目标时，必须给出 recommended_next_action。"
            "优先建议 SCROLL_PIXELS：结合当前可见内容范围与目标位置，估算阅读位置需要向下/向右推进的像素，给出 content_scroll_delta_y_px/content_scroll_delta_x_px；"
            "并从截图估算内容视口与滑块尺寸，给出 viewport_height_px/thumb_height_px 或 viewport_width_px/thumb_width_px，以及滑块内的 start_x/start_y。"
            "执行层会换算并把单次内容位移限制在视口四分之一以内。依据动作前后截图校准，不得把滑块位移误当成内容位移、"
            "只说‘小幅滚动’，或照搬固定步长。"
            "若建议改用其他动作，也必须给出动作类型及完整参数；只有确实无法从证据估算时才设为 null，并说明缺少什么可见依据。"
            "只返回 JSON："
            '{"target_status":"PASS|FAIL|UNCERTAIN","decision":"CONTINUE|COMPLETE|UNCERTAIN","quality":"EFFECTIVE|REDUNDANT|LOW_PROGRESS|FAILED","target_identity":"任务要求操作的对象","observed_object":"截图中实际被选中或发生变化的对象；无法判断时说明","identity_status":"MATCH|MISMATCH|UNCERTAIN|NOT_APPLICABLE","identity_evidence":"支持对象判断的可见证据","guidance":"给下一次 Executor 的完整自然语言指导","observed_change":"当前目标的实际可见变化","remaining_gap":"当前目标还差什么","next_strategy":"当前目标的下一步策略","recommended_next_action":{"action_type":"SCROLL_PIXELS","parameters":{"start_x":"number","start_y":"number","content_scroll_delta_y_px":"number","viewport_height_px":"number","thumb_height_px":"number","content_scroll_delta_x_px":"number","viewport_width_px":"number","thumb_width_px":"number"},"reason":"依据当前可见范围与目标位置估算阅读位置推进量，并从截图估算视口与滑块尺寸"},"avoid_repeat":"不要重复什么","reason":"判断依据","task_relevant_notes":[{"fact":"截图中直接可见的任务相关事实","source":"页面、标题、行列或区域"}],"coverage_updates":[{"unit":"自然语言内容位置","status":"covered|partial|uncertain","summary":"本动作实际读到的内容摘要","evidence":"截图可见的页码、标题或区域"}]}'
            )
            if batch_actions is not None:
                verifier_prompt += (
                    "\n本次是一次批量 GUI 执行：动作列表按顺序连续执行，中间没有向模型返回截图。"
                    "请把动作前截图、动作序列、各动作执行结果和最终截图作为一个整体判断；"
                    "只能确认最终可见状态，不要臆测批次中间某一步的界面结果。"
                )
            persisted_reading_context = ReadingProgressLedger.load(self._reading_progress_path).render_context(
                reading_scope_id, role="action_verifier"
            )
            if persisted_reading_context:
                verifier_prompt += "\n\n" + persisted_reading_context
            step_notes: list[str] = []
            step_note_records: list[dict[str, str]] = []
            coverage_updates: list[dict[str, str]] = []
            try:
                current_semantic_step_id = str(event.get("semantic_step_id") or "unknown")
                if use_direct_supervision:
                    feedback_source = "action_advice_supervisor_direct"
                    await self._ensure_action_advice_supervisor_step_context(
                        current_semantic_step_id, step_index, recovery_events
                    )
                    direct_prompt = self._direct_action_supervisor_prompt(
                        manager_task_contract,
                        action,
                        action_result,
                        execution_error,
                        pending_action_feedback,
                        action_execution_details,
                        reading_context=persisted_reading_context,
                    )
                    verifier_result = await self.backend.request(
                        role="action_advice_supervisor",
                        prompt=direct_prompt,
                        image_paths=[before_path, after_path],
                        request_id=f"{request_id}_direct{step_index:03d}",
                        timeout_seconds=self._action_loop_request_timeout(remaining),
                    )
                else:
                    # The action judge is used to detect the first failed
                    # action. Once correction starts, subsequent actions are
                    # reviewed directly by the supervisor.
                    await self._ensure_action_verifier_step_context(
                        current_semantic_step_id, step_index, recovery_events
                    )
                    verifier_result = await self.backend.request(
                        role="action_verifier",
                        prompt=verifier_prompt,
                        image_paths=[before_path, after_path],
                        request_id=f"{request_id}_v{step_index:03d}",
                        timeout_seconds=self._action_loop_request_timeout(remaining),
                    )
                verdict = self._json_object(verifier_result.get("text")) or {}
                decision = str(verdict.get("decision") or "UNCERTAIN").upper()
                if use_direct_supervision:
                    if decision == "REPLAN" or decision not in {"CONTINUE", "COMPLETE"}:
                        direct_handoff_manager = True
                    if not str(verdict.get("reason") or "").strip() or not str(verdict.get("guidance") or "").strip():
                        direct_handoff_manager = True
                target_status = str(verdict.get("target_status") or "").upper()
                if target_status == "PASS":
                    decision = "COMPLETE"
                elif target_status == "FAIL":
                    decision = "CONTINUE"
                elif target_status == "UNCERTAIN":
                    decision = "UNCERTAIN"
                if direct_handoff_manager:
                    target_status = "FAIL"
                    decision = "CONTINUE"
                    quality = "LOW_PROGRESS"
                quality = str(verdict.get("quality") or ("FAILED" if execution_error else "EFFECTIVE")).upper()
                if direct_handoff_manager:
                    quality = "LOW_PROGRESS"
                observed_change = str(verdict.get("observed_change") or "未提供可见变化")
                remaining_gap = str(verdict.get("remaining_gap") or "未提供剩余缺口")
                next_strategy = str(verdict.get("next_strategy") or "根据最新截图重新选择动作")
                avoid_repeat = str(verdict.get("avoid_repeat") or "避免重复无进展动作")
                reason = str(verdict.get("reason") or "未提供原因")
                guidance = str(verdict.get("guidance") or "")
                recommended_next_action = verdict.get("recommended_next_action")
                if not isinstance(recommended_next_action, dict):
                    recommended_next_action = None
                target_identity = str(verdict.get("target_identity") or "")
                observed_object = str(verdict.get("observed_object") or "")
                identity_status = str(verdict.get("identity_status") or "UNCERTAIN").strip().upper()
                identity_evidence = str(verdict.get("identity_evidence") or "")
                if identity_status == "MISMATCH":
                    # A confirmed object mismatch can never complete a GUI step,
                    # even if another model output field is accidentally positive.
                    target_status = "FAIL"
                    decision = "CONTINUE"
                    if not guidance:
                        guidance = (
                            f"任务目标对象是‘{target_identity or '未明确目标'}’，截图实际选中或改变的是"
                            f"‘{observed_object or '另一个对象'}’。先根据当前界面可见证据重新识别并选中目标对象；"
                            "确认前不要移动、格式化或删除当前对象。"
                        )
                raw_notes = verdict.get("task_relevant_notes")
                if isinstance(raw_notes, list):
                    for note in raw_notes:
                        if isinstance(note, dict):
                            fact = str(note.get("fact") or "").strip()
                            source = str(note.get("source") or "出处未注明").strip()
                            unit = str(note.get("unit") or source).strip()
                            rendered_note = f"{fact}（出处：{source}）" if fact else ""
                        else:
                            rendered_note = str(note or "").strip()
                            fact, source, unit = rendered_note, "出处未注明", ""
                        if rendered_note and rendered_note not in step_notes:
                            step_notes.append(rendered_note)
                            step_note_records.append({"fact": fact, "source": source, "unit": unit})
                    for note in step_notes:
                        if note not in task_relevant_notes:
                            task_relevant_notes.append(note)
                raw_coverage_updates = verdict.get("coverage_updates")
                if isinstance(raw_coverage_updates, list):
                    for update in raw_coverage_updates:
                        if not isinstance(update, dict):
                            continue
                        coverage_updates.append({
                            "unit": str(update.get("unit") or "").strip(),
                            "status": str(update.get("status") or "uncertain").strip(),
                            "summary": str(update.get("summary") or "").strip(),
                            "evidence": str(update.get("evidence") or "").strip(),
                        })
                if step_note_records or coverage_updates:
                    reading_ledger.record_observations(
                        scope_id=reading_scope_id,
                        goal=reading_goal,
                        round_index=round_index,
                        action_index=step_index,
                        notes=step_note_records,
                        coverage_updates=coverage_updates,
                        evidence_paths=[before_path, after_path],
                        workspace=self.workspace,
                    )
                    reading_ledger.save(self._reading_progress_path)
                if not guidance:
                    guidance = (
                        f"动作前后可见变化：{observed_change}；当前剩余缺口：{remaining_gap}。"
                        f"下一步：{next_strategy}。不要重复：{avoid_repeat}。"
                    )
            except Exception as exc:  # noqa: BLE001
                if use_direct_supervision:
                    direct_handoff_manager = True
                    target_status = "FAIL"
                    decision = "CONTINUE"
                    quality = "LOW_PROGRESS"
                    observed_change = "直接监督器本次未能返回有效复核"
                    remaining_gap = "当前动作结果未能由监督器确认"
                    next_strategy = "结束本轮纠错并交由 Manager 根据已记录证据重规划"
                    avoid_repeat = "不要在监督复核不可用时继续派发动作"
                    reason = f"直接监督失败：{type(exc).__name__}: {exc}"
                    guidance = "监督器复核不可用，本轮停止继续派发 GUI 动作；请 Manager 根据动作前后截图重新规划。"
                    target_identity = ""
                    observed_object = ""
                    identity_status = "UNCERTAIN"
                    identity_evidence = ""
                    recommended_next_action = None
                else:
                    target_status = "UNCERTAIN"
                    decision = "UNCERTAIN"
                    quality = "FAILED" if execution_error else "LOW_PROGRESS"
                    observed_change = "无法取得独立语义反馈"
                    remaining_gap = "动作结果未被可靠判断"
                    next_strategy = "由实时监督器核对动作前后证据，并给出当前步骤的继续或完成判断"
                    avoid_repeat = "不要原样重试"
                    reason = f"语义判断器失败：{type(exc).__name__}: {exc}"
                    target_identity = ""
                    observed_object = ""
                    identity_status = "UNCERTAIN"
                    identity_evidence = ""
                    guidance = (
                        "当前动作的独立语义反馈不可用；先由实时监督器查看动作前后截图，"
                        "明确目标是否完成，或指导 Executor 获取足以判断当前步骤的新证据。"
                    )
                    recommended_next_action = None
                    recovery_events.append(
                        {
                            "type": "verifier_transport_recovery",
                            "step": step_index,
                            "error": reason,
                            "action_count": len(action_records),
                        }
                    )
                    try:
                        await self.backend.rotate_role_session(
                            "action_verifier", restart_process=True
                        )
                    except Exception:
                        pass
            if quality not in {"EFFECTIVE", "REDUNDANT", "LOW_PROGRESS", "FAILED"}:
                quality = "LOW_PROGRESS"
            verifier_feedback = {
                "semantic_step_id": event["semantic_step_id"],
                "target_status": target_status,
                "decision": decision,
                "handoff_manager": direct_handoff_manager,
                "quality": quality,
                "observed_change": observed_change,
                "remaining_gap": remaining_gap,
                "next_strategy": next_strategy,
                "avoid_repeat": avoid_repeat,
                "reason": reason,
                "guidance": guidance,
                "recommended_next_action": recommended_next_action,
                "target_identity": target_identity,
                "observed_object": observed_object,
                "identity_status": identity_status,
                "identity_evidence": identity_evidence,
                "task_relevant_notes": step_notes,
                "coverage_updates": coverage_updates,
            }
            raw_verifier_feedback = dict(verifier_feedback)
            if use_direct_supervision:
                # The direct supervisor is the sole reviewer in correction
                # mode. Do not invoke the action judge or the action preflight
                # model on this path.
                live_supervision = {
                    "gate": "DIRECT",
                    "approved": True,
                    "feedback": raw_verifier_feedback,
                    "reason": reason,
                    "source": feedback_source,
                }
            else:
                live_supervision = await self._gate_action_verifier_feedback(
                    manager_task_contract=manager_task_contract,
                    action=action,
                    action_result=action_result,
                    execution_error=execution_error,
                    verifier_feedback=raw_verifier_feedback,
                    before_path=before_path,
                    after_path=after_path,
                    request_id=request_id,
                    step_index=step_index,
                    remaining_seconds=max(1.0, float(budget.max_duration_seconds) - (time.monotonic() - started)),
                    recovery_events=recovery_events,
                )
            if live_supervision.get("approved") and isinstance(live_supervision.get("feedback"), dict):
                verifier_feedback = dict(live_supervision["feedback"])
                decision = str(verifier_feedback.get("decision") or decision).upper()
                target_status = str(verifier_feedback.get("target_status") or target_status).upper()
                guidance = str(verifier_feedback.get("guidance") or guidance)
                reason = str(verifier_feedback.get("reason") or reason)
                observed_change = str(verifier_feedback.get("observed_change") or observed_change)
                remaining_gap = str(verifier_feedback.get("remaining_gap") or remaining_gap)
                next_strategy = str(verifier_feedback.get("next_strategy") or next_strategy)
                avoid_repeat = str(verifier_feedback.get("avoid_repeat") or avoid_repeat)
                target_identity = str(verifier_feedback.get("target_identity") or target_identity)
                observed_object = str(verifier_feedback.get("observed_object") or observed_object)
                identity_status = str(verifier_feedback.get("identity_status") or identity_status).upper()
                identity_evidence = str(verifier_feedback.get("identity_evidence") or identity_evidence)
                if isinstance(verifier_feedback.get("recommended_next_action"), dict):
                    recommended_next_action = verifier_feedback["recommended_next_action"]
            else:
                # Never let an unreviewed or rejected verifier recommendation
                # reach the Executor. Keep the current step unresolved; a
                # later Auditor replay is not a substitute for this live gate.
                decision = "UNCERTAIN"
                target_status = "UNCERTAIN"
                verifier_feedback.update({
                    "decision": decision,
                    "target_status": target_status,
                    "guidance": "实时监督器未批准该动作建议；当前步骤保持未完成，不能把该建议交给 Executor。",
                    "reason": str(live_supervision.get("reason") or "实时监督未批准该建议"),
                })
                stop_reason = "action_advice_supervisor_blocked"
            if identity_status == "MISMATCH":
                # A confirmed target/object mismatch cannot complete the step,
                # even if a downstream status field mistakenly claims PASS.
                decision = "CONTINUE"
                target_status = "FAIL"
                mismatch_guidance = (
                    f"任务目标对象是‘{target_identity or '未明确目标'}’，截图实际选中或改变的是"
                    f"‘{observed_object or '另一个对象'}’。先根据当前界面可见证据重新识别并选中目标对象；"
                    "确认前不要对当前对象执行修改。"
                )
                guidance = f"{mismatch_guidance} {guidance}".strip()
                verifier_feedback.update({
                    "decision": decision,
                    "target_status": target_status,
                    "guidance": guidance,
                    "identity_status": identity_status,
                    "target_identity": target_identity,
                    "observed_object": observed_object,
                    "identity_evidence": identity_evidence,
                })
            verifier_feedback["action_advice_supervision"] = {
                "gate": live_supervision.get("gate"),
                "approved": bool(live_supervision.get("approved")),
                "reason": live_supervision.get("reason"),
                "source": feedback_source,
                **({"raw_verifier_feedback": raw_verifier_feedback} if feedback_source == "action_verifier" else {}),
            }
            verifier_feedback["feedback_source"] = feedback_source
            if feedback_source == "action_verifier":
                event["semantic_verifier"] = verifier_feedback
            else:
                event["direct_supervision"] = verifier_feedback
            reading_ledger.record_feedback(
                scope_id=reading_scope_id,
                goal=reading_goal,
                round_index=round_index,
                action_index=step_index,
                decision=decision,
                quality=quality,
                observed_change=observed_change,
                remaining_gap=remaining_gap,
                next_strategy=next_strategy,
            )
            reading_ledger.save(self._reading_progress_path)
            with events_path.open("a", encoding="utf-8") as handle:
                event_name = "action_semantic_verification" if feedback_source == "action_verifier" else "action_direct_supervision"
                review_event = {
                    "event": event_name,
                    "episode_request_id": request_id,
                    "episode_step": step_index,
                    **({"batch_id": batch_id, "batch_actions": batch_actions} if batch_actions is not None else {}),
                    **verifier_feedback,
                }
                handle.write(json.dumps(review_event, ensure_ascii=False) + "\n")
                if feedback_source == "action_verifier":
                    handle.write(json.dumps({"event": "action_advice_supervision", "episode_request_id": request_id, "episode_step": step_index, **verifier_feedback["action_advice_supervision"]}, ensure_ascii=False) + "\n")
            action_label = (
                f"批量执行 {len(batch_actions)} 个动作"
                if batch_actions is not None
                else f"第{step_index}个动作 {action_type}"
            )
            last_visible = f"{action_result}: {action_label}；推进质量={quality}；语义判断={decision}；变化={observed_change}；缺口={remaining_gap}；指导={guidance}；{reason}"
            if not live_supervision.get("approved"):
                last_visible += f"；监督器阻止建议：{live_supervision.get('reason')}"
                break
            if not use_direct_supervision and decision != "COMPLETE":
                # From the first failed/uncertain action onward, keep the
                # episode in the two-role Executor <-> Supervisor loop.
                direct_supervision_active = True
            if direct_handoff_manager:
                stop_reason = "supervisor_handoff_manager"
                last_visible += "；监督器无法给出有依据的安全下一步，已结束本轮纠错并交 Manager 重规划。"
                break
            if decision == "COMPLETE":
                if self.operator_guidance:
                    operator_review = await self._await_operator_guidance(
                        next_prompt,
                        request_id,
                        step_index + 1,
                        after_path,
                        manager_task_contract,
                        action_records,
                        float(budget.max_duration_seconds) - (time.monotonic() - started),
                    )
                    if isinstance(operator_review, EpisodeResult):
                        return operator_review
                    operator_text = str(operator_review.get("guidance") or "").strip()
                    started += float(operator_review.get("wait_seconds") or 0.0)
                    if re.fullmatch(r"(?:确认)?(?:完成|结束|停止|停下|结束本子任务|完成本子任务|done|stop|complete|end)[。.!！ ]*", operator_text, flags=re.IGNORECASE):
                        stop_reason = "operator_confirmed_complete"
                        break
                    pending_operator_guidance_text = operator_text
                    operator_guidance_preprovided = True
                    decision = "CONTINUE"
                    target_status = "FAIL"
                    quality = "LOW_PROGRESS"
                    guidance = operator_text
                    remaining_gap = "操作员看过动作后截图，要求继续当前 Manager 子任务"
                    next_strategy = operator_text
                    reason = "Supervisor 判断完成，但操作员选择继续当前子任务"
                else:
                    stop_reason = "semantic_step_complete"
                    break
            if decision == "UNCERTAIN":
                # Defensive recovery: the live supervisor should resolve an
                # action-level UNCERTAIN into CONTINUE or COMPLETE. If it
                # survives, keep the same step active and request a different
                # action that changes state or gathers clearer evidence.
                decision = "CONTINUE"
                target_status = "FAIL"
                quality = "LOW_PROGRESS"
                guidance = (
                    "监督器尚未确认当前目标完成。保持当前子任务不变，依据最新截图采取一项能改变状态或"
                    "获得更清楚证据的安全动作；不要重复上一动作，不要结束或转交 Auditor。"
                )
                remaining_gap = remaining_gap or "当前目标状态仍未确认"
                next_strategy = guidance
                reason = reason or "UNCERTAIN 不作为当前执行循环的终止条件"
            if quality in {"REDUNDANT", "LOW_PROGRESS", "FAILED"} or target_status in {"FAIL", "UNCERTAIN"}:
                pending_action_feedback = dict(verifier_feedback)
                pending_feedback_action = dict(action)
                pending_feedback_screenshots = [before_path, after_path]
            else:
                pending_action_feedback = None
                pending_feedback_action = None
                pending_feedback_screenshots = []
            next_prompt = (
                executor_base_prompt
                + "\n\n这是同一 Executor 轮次的连续动作。只能继续当前语义步骤，不得跳到后续步骤。"
                + f"\n上一反馈来源：{'直接监督器' if feedback_source == 'action_advice_supervisor_direct' else '动作判断器并经监督器复核'}。"
                + f"\n上一个动作结果：{action_result}；执行错误：{execution_error or '无'}。"
                + f"\n语义判断：{decision}；推进质量：{quality}；目标对象：{target_identity or '未报告'}；实际选中/变化对象：{observed_object or '未报告'}；对象核对={identity_status}；对象证据：{identity_evidence or '未报告'}；动作后自然语言指导：{guidance}；实际变化：{observed_change}；剩余缺口：{remaining_gap}；下一策略：{next_strategy}；避免重复：{avoid_repeat}；原因：{reason}。"
                + ("\n监督器给出的下一步精确动作（优先照此执行）：" + json.dumps(recommended_next_action, ensure_ascii=False) if recommended_next_action else "\n未提供精确动作参数；不得伪造数值，应根据最新截图重新估算可执行动作。")
                + ("\n上一个动作是多余或进展过小；必须改变策略并选择能直接推进目标的动作。" if quality in {"REDUNDANT", "LOW_PROGRESS"} else "")
                + (f"\n重试反馈：{retry_feedback}" if retry_feedback else "")
                + (
                    "\n当前模式强制要求 BATCH。请基于最新截图把可预判、无需中途截图的连续 GUI 动作尽量合并，输出至少 2 个动作；"
                    "每个动作均须回应当前反馈、推进同一语义步骤，并且不依赖批次内中间截图。"
                    if self.enable_action_batches
                    else "\n请基于最新截图只输出下一个 JSON 动作对象。"
                )
            )
            updated_reading_context = ReadingProgressLedger.load(self._reading_progress_path).render_context(
                reading_scope_id, role="gui_executor"
            )
            if updated_reading_context:
                next_prompt += "\n\n" + updated_reading_context
            if pending_operator_guidance_text:
                next_prompt += (
                    "\n\n【操作员查看上一步执行后截图的指导】\n"
                    + pending_operator_guidance_text
                    + "\n请按此指导继续同一个 Manager 子任务；不得改变其目标或安全边界。"
                )
                pending_operator_guidance_text = ""
            if step_index % self.executor_session_actions == 0:
                # Proactive rotation is cheaper than waiting for a long
                # app-server turn/read stream to stall. The desktop and the
                # semantic state remain authoritative outside the thread.
                await self.backend.rotate_role_session("gui_executor")
                recovery_events.append(
                    {
                        "type": "executor_proactive_rotation",
                        "after_step": step_index,
                        "action_count": len(action_records),
                        "restart_process": False,
                    }
                )
                next_prompt += (
                    "\n这是主动轮换后的新 Executor 会话；请只依据当前步骤、最近动作摘要和最新截图继续。"
                    "\n最近动作摘要:\n" + self._compact_action_history(action_records)
                )
        visible = last_visible or f"Executor 在同一轮内完成 {len(action_records)} 个动作，停止原因：{stop_reason}。"
        if task_relevant_notes:
            visible += "\n本轮资料记录（待 Auditor 根据视觉证据核验）:\n" + "\n".join(f"- {note}" for note in task_relevant_notes)
        persisted = reading_ledger.summary(reading_scope_id)
        if persisted:
            visible += "\n跨轮累积资料摘要（均须 Auditor 核验）:\n" + json.dumps({
                "scope_id": persisted.get("scope_id"),
                "goal": persisted.get("goal"),
                "observations": persisted.get("observations", [])[-20:],
                "remaining_gaps": persisted.get("remaining_gaps", []),
                "last_review": persisted.get("last_review"),
                "last_feedback": persisted.get("last_feedback"),
            }, ensure_ascii=False)
        return EpisodeResult(
            status="done",
            actions_log=json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": visible}}, ensure_ascii=False),
            metadata={
                "manual_relay": True,
                "codex_relay": True,
                "assistant_visible_output": visible,
                "request": str(self.relay_dir / request_id),
                "role": "gui_executor",
                "action_count": len(action_records),
                "action_budget": self.max_steps,
                "executor_action_mode": "batch" if self.enable_action_batches else "single",
                "max_batch_actions": None if self.enable_action_batches else 1,
                "action_batch_count": len({
                    str(record.get("batch_id"))
                    for record in action_records
                    if record.get("batch_id")
                }),
                "stop_reason": stop_reason,
                "current_manager_task_contract": manager_task_contract,
                "live_action_advice_supervision": not self.operator_guidance,
                "corrective_feedback_mode": (
                    "operator_supplies_each_next_step"
                    if self.operator_guidance
                    else "executor_direct_supervisor_after_first_failed_action"
                ),
                "executor_context_policy": (
                    "one_standalone_operator_session"
                    if self.operator_guidance
                    else "fresh_relay_thread_per_manager_subtask"
                ),
                "fresh_context_roles": (
                    ["gui_executor"]
                    if self.operator_guidance
                    else ["gui_executor", "action_verifier", "action_advice_supervisor", "skill_matcher"]
                ),
                "action_records": action_records,
                "reading_progress_path": str(self._reading_progress_path),
                "skill_usage": skill_stats,
                "recovery_events": recovery_events,
                "executor_session_actions": self.executor_session_actions,
                "relay_recovery_attempts": self.relay_recovery_attempts,
            },
        )

    @staticmethod
    def _execute_drag_from_to(controller, parameters: dict[str, object]) -> None:
        """执行带明确起终点的原子拖动，不依赖宿主当前鼠标位置。"""

        start_x = float(parameters["start_x"])
        start_y = float(parameters["start_y"])
        end_x = float(parameters["end_x"])
        end_y = float(parameters["end_y"])
        controller.execute_python_command(
            f"pyautogui.moveTo({start_x}, {start_y}, duration=0.15)"
        )
        try:
            controller.execute_python_command(
                f"pyautogui.dragTo({end_x}, {end_y}, duration=1.0, button='left', mouseDownUp=True)"
            )
        finally:
            # 防止远程动作中途失败后残留按键状态，污染下一轮。
            try:
                controller.execute_python_command("pyautogui.mouseUp(button='left')")
            except Exception:
                pass

    @staticmethod
    def _execute_scroll_pixels(controller, parameters: dict[str, object]) -> dict[str, object]:
        """Move document content by pixels, converting through thumb geometry."""
        start_x = float(parameters["start_x"])
        start_y = float(parameters["start_y"])
        content_delta_x = float(parameters.get("content_scroll_delta_x_px", parameters.get("content_delta_x_px", parameters.get("delta_x_px", 0))))
        content_delta_y = float(parameters.get("content_scroll_delta_y_px", parameters.get("content_delta_y_px", parameters.get("delta_y_px", 0))))
        viewport_width = parameters.get("viewport_width_px")
        thumb_width = parameters.get("thumb_width_px")
        viewport_height = parameters.get("viewport_height_px")
        thumb_height = parameters.get("thumb_height_px")
        if content_delta_x == 0 and content_delta_y == 0:
            raise ValueError("SCROLL_PIXELS 至少需要一个非零像素位移")
        conversion: dict[str, object] = {
            "requested_content_scroll_delta_x_px": content_delta_x,
            "requested_content_scroll_delta_y_px": content_delta_y,
        }
        thumb_delta_x = 0.0
        thumb_delta_y = 0.0
        if content_delta_y:
            if viewport_height is None or thumb_height is None:
                raise ValueError("纵向 SCROLL_PIXELS 需要 viewport_height_px 和 thumb_height_px")
            thumb_delta_y, axis_conversion = ManualGUIExecutorAdapter._content_scroll_thumb_delta(
                content_delta_y, float(viewport_height), float(thumb_height)
            )
            conversion["vertical"] = axis_conversion
        if content_delta_x:
            if viewport_width is None or thumb_width is None:
                raise ValueError("横向 SCROLL_PIXELS 需要 viewport_width_px 和 thumb_width_px")
            thumb_delta_x, axis_conversion = ManualGUIExecutorAdapter._content_scroll_thumb_delta(
                content_delta_x, float(viewport_width), float(thumb_width)
            )
            conversion["horizontal"] = axis_conversion
        ManualGUIExecutorAdapter._execute_drag_from_to(
            controller,
            {
                "start_x": start_x,
                "start_y": start_y,
                "end_x": start_x + thumb_delta_x,
                "end_y": start_y + thumb_delta_y,
            },
        )
        conversion["thumb_delta_x_px"] = thumb_delta_x
        conversion["thumb_delta_y_px"] = thumb_delta_y
        return conversion

    @staticmethod
    def _content_scroll_thumb_delta(
        content_delta_px: float,
        viewport_size_px: float,
        thumb_size_px: float,
    ) -> tuple[float, dict[str, float]]:
        """Convert desired document movement to scrollbar-thumb movement.

        The thumb/content ratio is thumb_size / viewport_size. To avoid a
        single action skipping a large portion of the visible document, each
        command is capped to one quarter of the current viewport; the next
        screenshot can then refine the remaining displacement.
        """
        if viewport_size_px <= 0 or thumb_size_px <= 0:
            raise ValueError("滚动换算需要正数视口尺寸和滑块尺寸")
        if thumb_size_px > viewport_size_px:
            raise ValueError("滚动条滑块尺寸不能大于对应的内容视口尺寸")
        max_content_delta = viewport_size_px * 0.25
        applied_content_delta = max(-max_content_delta, min(max_content_delta, content_delta_px))
        thumb_delta = applied_content_delta * thumb_size_px / viewport_size_px
        return thumb_delta, {
            "viewport_size_px": viewport_size_px,
            "thumb_size_px": thumb_size_px,
            "requested_content_delta_px": content_delta_px,
            "applied_content_delta_px": applied_content_delta,
            "capped": applied_content_delta != content_delta_px,
            "thumb_delta_px": thumb_delta,
        }

    @staticmethod
    def _rollback_last_action(controller) -> None:
        controller.execute_action(
            {"action_type": "HOTKEY", "parameters": {"keys": ["ctrl", "z"]}}
        )

    @staticmethod
    def _retry_feedback(contract, execution_error: str | None) -> str:
        """Describe a retryable action failure without weakening the contract."""

        if not execution_error:
            return ""
        region = move_object_safe_start_region(contract) if contract is not None else None
        if region is None:
            return "该动作未改变安全契约；请根据失败原因选择新的合法动作或提交给 Auditor。"
        return (
            "重试提示: 重新选择拖动起点时，必须位于目标框安全内区 "
            f"x∈[{region['x_min']:g},{region['x_max']:g}], "
            f"y∈[{region['y_min']:g},{region['y_max']:g}]，"
            f"并远离控制点至少 {contract.handle_clearance_px:g}px；"
            "安全检查仍然有效，不能通过放宽禁区来重试。"
        )

    @staticmethod
    def _operator_guided_executor_prompt(
        executor_base_prompt: str,
        operator_guidance: str,
        correction: str = "",
    ) -> str:
        """Build a clean Executor prompt controlled by the current operator note."""
        del executor_base_prompt  # Do not let stale Manager/Supervisor context override the operator.
        prompt = (
            "你是 GUI 动作翻译器，只执行当前操作员这条指导；不要采用 Manager、Supervisor、Auditor、动作判断器"
            "或历史轨迹中的其他任务/建议，也不得自行扩展为后续步骤。\n"
            "动作类型可用 CLICK、DOUBLE_CLICK、RIGHT_CLICK、MOVE_TO、TYPING、PRESS、HOTKEY、SCROLL、"
            "SCROLL_PIXELS、DRAG_FROM_TO、DRAG_TO、WAIT。动作必须带完整 parameters，坐标依据当前截图；"
            "不得输出 shell、Python 或其他代码。\n"
            "当前操作员指导：\n" + operator_guidance + "\n"
            "指导中若有多个连续操作且不需要中间截图决策，合并进同一个 BATCH 并按顺序执行；若只需一个动作，"
            "也用只含一个动作的 BATCH。需要根据中间画面判断时，就在该处结束批次，不猜后续状态。"
            "批次完成后等待操作员看更新截图并给出下一条指导。\n"
            '只返回 JSON：{"action_type":"BATCH","actions":[{"action_type":"CLICK","parameters":{"x":1,"y":1}}]}。'
        )
        if correction:
            prompt += "\n\n" + correction
        return prompt

    async def _await_operator_guidance(
        self,
        prompt: str,
        request_id: str,
        step_index: int,
        screenshot_path: Path,
        manager_task_contract: str,
        action_records: list[dict[str, object]],
        remaining_seconds: float,
    ) -> dict[str, object] | EpisodeResult:
        """Wait for one operator instruction before each GUI action.

        The Executor translates that instruction into one action. In this mode
        no model verifier or supervisor supplies operational advice; before/after
        screenshots and the exact operator wording remain trajectory evidence.
        """
        request_dir = self.relay_dir / request_id / "operator_guidance" / f"action_{step_index:03d}"
        request_dir.mkdir(parents=True, exist_ok=True)
        visible_screenshot = request_dir / "screen_before_action.png"
        guidance_path = request_dir / "guidance.txt"
        request_path = request_dir / "request.json"
        screenshot_bytes = screenshot_path.read_bytes()
        visible_screenshot.write_bytes(screenshot_bytes)
        # Keep the operator-facing preview in the repository's current
        # working directory, while the per-step source screenshots and
        # guidance remain archived under this run's workspace.
        latest_dir = Path.cwd() / "operator_guidance"
        latest_dir.mkdir(parents=True, exist_ok=True)
        latest_screenshot = latest_dir / "latest.png"
        latest_screenshot.write_bytes(screenshot_bytes)
        (latest_dir / "latest.json").write_text(
            json.dumps(
                {
                    "request_id": request_id,
                    "episode_step": step_index,
                    "screenshot": str(visible_screenshot),
                    "guidance_request": str(request_path),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        request_path.write_text(
            json.dumps(
                {
                    "request_id": request_id,
                    "role": "gui_executor_operator_guidance",
                    "episode_step": step_index,
                    "instructions": "请看当前截图，用自然语言明确告诉执行器下一步要操作什么或如何操作。",
                    "current_manager_task": manager_task_contract,
                    "recent_actions": action_records[-6:],
                    "screenshot": str(visible_screenshot),
                    "guidance_response": str(guidance_path),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[OPERATOR_GUIDANCE_WAITING] step={step_index} request={request_path} screenshot={visible_screenshot} latest={latest_screenshot} guidance={guidance_path}",
            flush=True,
        )
        wait_started = time.monotonic()
        guidance = ""
        if sys.stdin.isatty():
            print(
                f"请查看截图 {latest_screenshot}，输入下一步中文指导；"
                "若刚完成一个重要目标，可输入‘保存检查点：说明’保存完整快照；"
                "输入‘结束本子任务’可确认完成。",
                flush=True,
            )
            try:
                guidance = (await asyncio.to_thread(input, "人工指导> ")).strip()
            except EOFError:
                guidance = ""
            if guidance:
                guidance_path.write_text(guidance + "\n", encoding="utf-8")
        else:
            deadline = wait_started + max(1.0, float(remaining_seconds))
            while time.monotonic() < deadline:
                if guidance_path.exists():
                    try:
                        guidance = guidance_path.read_text(encoding="utf-8").strip()
                    except OSError:
                        guidance = ""
                    if guidance:
                        break
                await asyncio.sleep(self.poll_seconds)
        if guidance:
            evidence_path = self.workspace / "action_evidence" / "events.jsonl"
            evidence_path.parent.mkdir(parents=True, exist_ok=True)
            event = {
                "event": "operator_guidance_received",
                "episode_request_id": request_id,
                "episode_step": step_index,
                "guidance": guidance,
                "request_path": str(request_path),
                "guidance_path": str(guidance_path),
                "screenshot_path": str(visible_screenshot),
                "input_channel": "terminal_stdin" if sys.stdin.isatty() else "guidance_file",
                "timestamp": time.time(),
            }
            with evidence_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            checkpoint_match = re.fullmatch(
                r"(?:存|保存)(?:完整)?(?:快照|检查点)(?:\s*[:：]\s*(.*))?",
                guidance,
                flags=re.IGNORECASE,
            )
            if checkpoint_match:
                note = str(checkpoint_match.group(1) or "操作员标记的进度节点").strip()
                with evidence_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "event": "operator_milestone_checkpoint_requested",
                        "episode_request_id": request_id,
                        "episode_step": step_index,
                        "milestone_note": note,
                        "timestamp": time.time(),
                    }, ensure_ascii=False) + "\n")
                return {
                    "guidance": guidance,
                    "checkpoint_request": True,
                    "checkpoint_note": note,
                }
            if re.fullmatch(
                r"(?:确认)?(?:完成本子任务|结束本子任务|结束任务|完成任务|完成|结束|停止|停下|done|stop|complete|end)[。.!！ ]*",
                guidance,
                flags=re.IGNORECASE,
            ):
                event_path = self.workspace / "action_evidence" / "events.jsonl"
                with event_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "event": "operator_subtask_completion_confirmed",
                        "episode_request_id": request_id,
                        "episode_step": step_index,
                        "guidance": guidance,
                        "timestamp": time.time(),
                    }, ensure_ascii=False) + "\n")
                return EpisodeResult(
                    status="done",
                    actions_log=json.dumps(
                        {"type": "item.completed", "item": {"type": "agent_message", "text": "操作员确认结束当前子任务。"}},
                        ensure_ascii=False,
                    ),
                    metadata={
                        "manual_relay": True,
                        "codex_relay": True,
                        "role": "gui_executor",
                        "request_id": request_id,
                        "action_count": len(action_records),
                        "operator_confirmed_complete": True,
                        "operator_guidance": guidance,
                    },
                )
            guided_prompt = self._operator_guided_executor_prompt(prompt, guidance)
            return {
                "guidance": guidance,
                "prompt": guided_prompt,
                "wait_seconds": time.monotonic() - wait_started,
            }
        return EpisodeResult(
            status="timeout",
            error=f"等待人工语言指导超时，指导文件：{guidance_path}",
            metadata={
                "operator_guidance": True,
                "request": str(request_path),
                "guidance_path": str(guidance_path),
                "screenshot_path": str(visible_screenshot),
            },
        )

    async def run_operator_session(
        self,
        task_instruction: str,
        env,
        budget: EpisodeBudget,
    ) -> EpisodeResult:
        """Run a standalone operator↔Executor session without HOr role calls."""
        if not self.operator_guidance:
            return EpisodeResult(
                status="error",
                error="run_operator_session 只能用于 operator_guidance=True 的适配器",
                metadata={"operator_guidance": True, "role": "gui_executor"},
            )
        if self.backend is None:
            return EpisodeResult(
                status="error",
                error="纯人工指导模式需要 Codex Relay 作为 GUI 动作翻译器",
                metadata={"operator_guidance": True, "role": "gui_executor"},
            )
        self._sequence += 1
        request_id = f"operator_session_{self._sequence:04d}_{uuid.uuid4().hex[:8]}"
        (self.relay_dir / request_id).mkdir(parents=True, exist_ok=True)
        # Start only the Executor thread. Manager, Auditor, verifier, skill
        # matcher, and supervisor roles are not started or consulted here.
        await self.backend.rotate_role_session("gui_executor")
        self._action_verifier_semantic_step_id = None
        self._action_advice_supervisor_semantic_step_id = None
        self._action_feedback_guard_semantic_step_id = None
        return await self._run_codex_loop(
            str(task_instruction or "").strip(), env, budget, request_id
        )

    async def run_episode(
        self,
        prompt: str,
        env,
        budget: EpisodeBudget,
        live_trajectory_path: str | None = None,
    ) -> EpisodeResult:
        if self.backend is not None:
            self._sequence += 1
            request_id = f"request_{self._sequence:04d}_{uuid.uuid4().hex[:8]}"
            (self.relay_dir / request_id).mkdir(parents=True, exist_ok=True)
            # HOr calls run_episode once per Manager-assigned subtask. Start
            # fresh model threads at that boundary so an earlier Executor or
            # action-verifier instruction cannot override the current step.
            # The prompt below carries this subtask's current contract; within
            # the subtask, the normal action loop still keeps its own feedback.
            for role in (
                "gui_executor", "action_verifier", "action_advice_supervisor",
                "semantic_step_judge", "skill_matcher",
            ):
                await self.backend.rotate_role_session(role)
            self._action_verifier_semantic_step_id = None
            self._action_advice_supervisor_semantic_step_id = None
            return await self._run_codex_loop(prompt, env, budget, request_id)
        self._sequence += 1
        request_id = f"request_{self._sequence:04d}_{uuid.uuid4().hex[:8]}"
        request_dir = self.relay_dir / request_id
        request_dir.mkdir(parents=True, exist_ok=True)
        before_path = request_dir / "screen_before.png"
        response_path = request_dir / "response.json"
        request_path = request_dir / "request.json"

        screenshot = await env.screenshot()
        before_path.write_bytes(bytes(screenshot or b""))
        if self.backend is not None:
            try:
                relay_result = await self.backend.request(
                    role="gui_executor",
                    prompt=prompt + "\n\n只输出一个 JSON 动作对象，不要输出 Markdown 或解释。",
                    image_paths=[before_path],
                    request_id=request_id,
                    timeout_seconds=budget.max_duration_seconds,
                )
            except Exception as exc:  # noqa: BLE001 - preserve provider diagnostics
                return EpisodeResult(status="error", error=f"Codex Relay 失败：{exc}", metadata={"codex_relay": True, "role": "gui_executor", "request_id": request_id})
            response = relay_result.get("structured_action")
            if not isinstance(response, dict):
                return EpisodeResult(status="error", error="Codex Relay 未返回可解析的 GUI 动作 JSON", metadata={"codex_relay": True, "role": "gui_executor", "request_id": request_id, "relay_metrics": relay_result})
        else:
            request_path.write_text(
            json.dumps(
                {
                    "request_id": request_id,
                    "role": "gui_executor",
                    "prompt": prompt,
                    "screenshot": str(before_path),
                    "response": str(response_path),
                    "response_schema": {
                        "action_type": "CLICK | DOUBLE_CLICK | TYPING | PRESS | HOTKEY | SCROLL_PIXELS | SCROLL | DRAG_FROM_TO | WAIT | DONE",
                        "parameters": "动作参数，使用屏幕像素坐标",
                        "action_contract": {
                            "intent": "MOVE_OBJECT | RESIZE_OBJECT | MOVE_ENDPOINT | DRAG_FREEFORM",
                            "target_bbox": "目标对象像素边界 x1/y1/x2/y2；拖动动作必填",
                            "preserve": "需要保持不变的属性，例如 width/height/font_size/text",
                            "handle_clearance_px": "移动对象时距离控制点的安全边距",
                        },
                        "note": "人工判断依据",
                    },
                    "generic_action_policy": {
                        "drag": "只能使用 DRAG_FROM_TO，并同时提供 action_contract；禁止依赖当前鼠标位置的 DRAG_TO",
                        "move_object": "intent=MOVE_OBJECT 时必须提供 target_bbox，起点必须位于目标框安全内区，不能靠近控制点",
                        "resize_object": "intent=RESIZE_OBJECT 时必须明确 resize_edge；否则拒绝执行",
                        "postcheck": "如有 MCP/辅助功能/视觉几何观测，可提供 observed_geometry_before/after；不变量违反时执行器自动撤销",
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
            print(
                f"[MANUAL_RELAY_WAITING] request={request_path} screenshot={before_path} response={response_path}",
                flush=True,
            )

            deadline = time.monotonic() + max(1.0, float(budget.max_duration_seconds))
            response = None
            while time.monotonic() < deadline:
                if response_path.exists():
                    try:
                        candidate = json.loads(response_path.read_text(encoding="utf-8"))
                        if isinstance(candidate, dict):
                            response = candidate
                            break
                    except (OSError, json.JSONDecodeError):
                        pass
                await asyncio.sleep(self.poll_seconds)
            if response is None:
                return EpisodeResult(
                    status="timeout",
                    error=f"人工中转超时，等待文件：{response_path}",
                    metadata={"manual_relay": True, "request": str(request_path)},
                )

        action_type = str(response.get("action_type") or "").upper()
        parameters = response.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {}
        contract_raw = response.get("action_contract")
        contract = None
        validation_error = None
        if action_type == "DRAG_TO":
            validation_error = "拒绝不安全的 DRAG_TO：必须提供 DRAG_FROM_TO 的明确起点和终点"
        elif action_type == "DRAG_FROM_TO":
            try:
                contract = parse_contract(contract_raw)
                parameters = validate_drag_from_to(parameters, contract)
            except ActionContractError as exc:
                validation_error = str(exc)
        action = {"action_type": action_type, "parameters": parameters}
        note = str(response.get("note") or "人工中转动作")
        execution_error = validation_error
        action_execution_details: dict[str, object] | None = None
        if execution_error is None and action_type not in {"WAIT", "DONE"}:
            try:
                if action_type == "DRAG_FROM_TO":
                    await asyncio.to_thread(
                        self._execute_drag_from_to,
                        env.desktop_env.controller,
                        parameters,
                    )
                elif action_type == "SCROLL_PIXELS":
                    action_execution_details = await asyncio.to_thread(
                        self._execute_scroll_pixels,
                        env.desktop_env.controller,
                        parameters,
                    )
                else:
                    await asyncio.to_thread(env.desktop_env.controller.execute_action, action)
            except Exception as exc:  # noqa: BLE001 - preserve action evidence
                execution_error = f"{type(exc).__name__}: {exc}"
        await asyncio.sleep(0.8)
        after = await env.screenshot()
        after_path = request_dir / "screen_after.png"
        after_path.write_bytes(bytes(after or b""))

        geometry_check: dict[str, object] = {
            "status": "not_applicable" if contract is None else "pending_external_observer",
            "violations": [],
        }
        # A future MCP/accessibility/vision observer may return measured
        # geometry in the response envelope.  When it does, enforce the
        # declared invariants here and roll back before returning to HOr.
        before_geometry = response.get("observed_geometry_before")
        after_geometry = response.get("observed_geometry_after")
        if contract is not None and isinstance(before_geometry, dict) and isinstance(after_geometry, dict):
            try:
                violations = geometry_violations(before_geometry, after_geometry, contract)
                geometry_check = {
                    "status": "violated" if violations else "confirmed",
                    "violations": violations,
                }
                if violations and execution_error is None:
                    try:
                        await asyncio.to_thread(self._rollback_last_action, env.desktop_env.controller)
                        await asyncio.sleep(0.5)
                        rollback = await env.screenshot()
                        rollback_path = request_dir / "screen_after_rollback.png"
                        rollback_path.write_bytes(bytes(rollback or b""))
                        geometry_check["rollback"] = "executed"
                        geometry_check["rollback_screenshot"] = str(rollback_path)
                    except Exception as exc:  # noqa: BLE001 - preserve recovery evidence
                        geometry_check["rollback"] = f"failed: {type(exc).__name__}: {exc}"
                    execution_error = "动作后几何不变量被破坏，已尝试自动撤销"
            except (ActionContractError, KeyError, TypeError) as exc:
                geometry_check = {"status": "invalid_observation", "violations": [str(exc)]}
                execution_error = f"几何观测无效：{exc}"

        action_result = "ACTION_FAILED" if execution_error else "ACTION_SUCCESS"
        failure_kind = None
        if execution_error:
            failure_kind = (
                "safety_rejection"
                if validation_error is not None
                else "action_execution_or_postcondition_failure"
            )
        retry_feedback = self._retry_feedback(contract, execution_error)
        failure_description = (
            "安全层拒绝"
            if validation_error is not None
            else "动作执行或后置校验失败"
        )

        events_dir = self.workspace / "action_evidence"
        events_dir.mkdir(parents=True, exist_ok=True)
        events_path = events_dir / "events.jsonl"
        event = {
            "sequence": self._sequence,
            "source": "codex_relay" if self.backend is not None else "manual_relay",
            "action": action,
            "action_execution_details": action_execution_details,
            "args": {"note": note},
            "action_contract": contract_raw,
            "action_result": action_result,
            "failure_kind": failure_kind,
            "geometry_check": geometry_check,
            "before": {"path": str(before_path)},
            "after": {"path": str(after_path)},
            "screenshot_changed": screenshot != after,
            "execution_error": execution_error,
        }
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

        if execution_error:
            visible = (
                f"{action_result}: {failure_description}：{execution_error}；"
                f"动作={action_type}；{retry_feedback}等待独立审计。"
            )
        else:
            visible = (
                f"{action_result}: {'Codex Relay' if self.backend is not None else '人工中转'}已执行 {action_type}；参数={json.dumps(parameters, ensure_ascii=False)}；"
                f"几何检查={geometry_check['status']}；截图变化={screenshot != after}；等待独立审计。"
            )
        return EpisodeResult(
            # The relay episode itself completed.  A rejected GUI action is a
            # task-level, retryable result and must not be classified as a
            # provider/runtime failure by the Harness.
            status="done",
            actions_log=json.dumps(
                {"type": "item.completed", "item": {"type": "agent_message", "text": visible}},
                ensure_ascii=False,
            ),
            metadata={
                "manual_relay": True,
                "codex_relay": self.backend is not None,
                "assistant_visible_output": visible,
                "request": str(request_path),
                "before": str(before_path),
                "after": str(after_path),
                "action_contract": contract_raw,
                "action_result": action_result,
                "failure_kind": failure_kind,
                "geometry_check": geometry_check,
                "execution_error": execution_error,
                "retry_feedback": retry_feedback,
            },
        )
