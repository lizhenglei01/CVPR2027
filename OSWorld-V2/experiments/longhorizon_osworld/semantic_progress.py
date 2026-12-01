"""Durable, task-agnostic semantic-step cursor for GUI role handoffs.

The LongHorizon task ledger preserves broad state and Auditor reports. This
small ledger adds the monotonic cursor: a step remains active until the
run-level Supervisor independently confirms it, and completed steps cannot
silently become the current step again.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


def normalize_goal(goal: str) -> str:
    return re.sub(r"[^\w\u3400-\u9fff]+", "", str(goal or "").casefold(), flags=re.UNICODE)


def goals_equivalent(left: str, right: str, *, threshold: float = 0.72) -> bool:
    a, b = normalize_goal(left), normalize_goal(right)
    if not a or not b:
        return False
    if a in b or b in a:
        return min(len(a), len(b)) / max(len(a), len(b)) >= threshold
    return SequenceMatcher(None, a, b).ratio() >= threshold


def _shared_page_scope(left: str, right: str) -> bool:
    """Permit a more precise goal for the same numbered page or slide."""
    pattern = re.compile(r"第\s*([0-9零〇一二三四五六七八九十百两]+)\s*(页|张)|\b(page|slide)\s*([0-9]+)\b", re.I)

    def markers(value: str) -> set[tuple[str, str]]:
        return {
            ((match.group(2) or match.group(3) or "").casefold(), match.group(1) or match.group(4) or "")
            for match in pattern.finditer(value)
        }

    old, new = markers(left), markers(right)
    return bool(old and new and old & new and not (old - new or new - old))


def extract_current_step_verdict(report: str, step_id: str = "") -> str:
    """Parse a step verdict line; parsing alone does not grant cursor authority."""
    raw = str(report or "")
    explicit = re.search(
        r"(?im)^\s*(?:当前步骤验收|Current\s+step\s+audit)\s*[:：]\s*(PASS|FAIL|UNKNOWN)\b",
        raw,
    )
    if explicit:
        return explicit.group(1).upper()
    # Compatibility for reports written before the dedicated control line.
    # Require the active step ID and an explicit local acceptance statement.
    if step_id:
        for line in raw.splitlines()[:12]:
            if step_id in line and re.search(r"局部验收|本轮目标验收", line):
                if re.search(r"(?:验收|目标)[^。\n]{0,30}(?:通过|PASS)", line, re.I):
                    return "PASS"
                if re.search(r"未通过|未完成|FAIL", line, re.I):
                    return "FAIL"
    return ""


def _plan_part_metadata(plan_text: str) -> tuple[list[str], str]:
    ids_match = re.search(r"(?im)^\s*EXPECTED_PART_IDS\s*=\s*(\[[^\n]*\])\s*$", str(plan_text or ""))
    ids: list[str] = []
    if ids_match:
        try:
            values = json.loads(ids_match.group(1))
        except json.JSONDecodeError:
            values = []
        if isinstance(values, list):
            ids = list(dict.fromkeys(str(value) for value in values if str(value).strip()))
    progress_match = re.search(r"(?im)^\s*EXPECTED_PART_PROGRESS\s*=\s*(step|complete)\s*$", str(plan_text or ""))
    return ids, progress_match.group(1).lower() if progress_match else "unlabeled"


class SemanticProgressLedger:
    """A minimal append-only sequence with one Supervisor-gated active cursor."""

    SCHEMA_VERSION = 1

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        value = data if isinstance(data, dict) else {}
        steps = value.get("steps")
        self.steps: list[dict[str, Any]] = [
            dict(item) for item in steps if isinstance(item, dict) and item.get("step_id")
        ] if isinstance(steps, list) else []
        active = value.get("active_step_id")
        self.active_step_id = str(active) if active else None
        self.next_index = max(
            int(value.get("next_index") or 1),
            len(self.steps) + 1,
        )
        if self.active_step_id and not any(s["step_id"] == self.active_step_id for s in self.steps):
            self.active_step_id = None
        # Older runs kept an observation task active after its local PASS only
        # because EXPECTED_PART_IDS was treated as a semantic parent. Under
        # the separated model, that audit completes the observation task; the
        # prediction association remains on the historical step, while a new
        # Manager task may receive the next ID.
        active_step = self.active_step()
        if (
            active_step is not None
            and active_step.get("audit_status") == "LOCAL_STEP_PASS_PARENT_PENDING"
            and not isinstance(active_step.get("current_substep"), dict)
            and isinstance(active_step.get("completed_local_steps"), list)
            and active_step.get("completed_local_steps")
        ):
            last_local_step = active_step["completed_local_steps"][-1]
            last_local_round = (
                last_local_step.get("round") if isinstance(last_local_step, dict) else 0
            )
            active_step.update({
                "status": "complete",
                "audit_status": "PASS",
                "semantic_cursor_migration": "prediction_association_is_not_a_semantic_parent",
                "completed_round": int(
                    active_step.get("last_supervisor_round")
                    or active_step.get("last_auditor_round")
                    or last_local_round
                    or 0
                ),
            })
            self.active_step_id = None

    @classmethod
    def load(cls, path: Path) -> "SemanticProgressLedger":
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            value = {}
        return cls(value if isinstance(value, dict) else {})

    def to_dict(self) -> dict[str, Any]:
        completed = sum(1 for step in self.steps if step.get("status") in {"complete", "superseded"})
        return {
            "schema_version": self.SCHEMA_VERSION,
            "steps": self.steps,
            "active_step_id": self.active_step_id,
            "current_index": completed,
            "next_index": self.next_index,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass

    def active_step(self) -> dict[str, Any] | None:
        if not self.active_step_id:
            return None
        return next((step for step in self.steps if step.get("step_id") == self.active_step_id), None)

    def propose(
        self,
        goal: str,
        *,
        round_index: int,
        requested_id: str = "",
        reopen_reason: str = "",
        current_replan_reason: str = "",
    ) -> dict[str, Any]:
        """Bind Manager output to the cursor, never silently skipping its step."""
        clean_goal = str(goal or "").strip()
        if not clean_goal:
            return {"accepted": False, "reason": "missing_current_step", "step": None}

        active = self.active_step()
        if active is not None:
            current_substep = active.get("current_substep")
            if isinstance(current_substep, dict):
                current_substep_id = str(current_substep.get("step_id") or "")
                if (
                    requested_id in {active["step_id"], current_substep_id}
                    and goals_equivalent(clean_goal, str(current_substep.get("goal") or ""), threshold=0.58)
                ):
                    current_substep["last_manager_round"] = round_index
                    active["last_manager_round"] = round_index
                    return {"accepted": True, "reason": "continue_active_substep", "step": active, "forced": False}
                return {
                    "accepted": False,
                    "reason": "active_substep_must_be_audited_first",
                    "step": active,
                    "proposed_goal": clean_goal,
                    "active_substep": current_substep,
                }
            if requested_id and requested_id != active["step_id"]:
                return {
                    "accepted": False,
                    "reason": "active_step_id_mismatch",
                    "step": active,
                    "proposed_goal": clean_goal,
                }
            old_goal = str(active.get("goal") or "")
            if goals_equivalent(clean_goal, old_goal, threshold=0.58) or (
                requested_id == active["step_id"] and _shared_page_scope(old_goal, clean_goal)
            ):
                # Keep the Manager's current wording: it may tighten the
                # acceptance target after an incomplete Auditor report.
                if clean_goal != active.get("goal"):
                    active.setdefault("refinements", []).append({
                        "round": round_index,
                        "previous_goal": str(active.get("goal") or ""),
                        "refined_goal": clean_goal,
                    })
                    active["goal"] = clean_goal
                active["last_manager_round"] = round_index
                return {"accepted": True, "reason": "continue_active_step", "step": active, "forced": False}
            if not str(current_replan_reason or "").strip():
                return {
                    "accepted": False,
                    "reason": "active_step_change_requires_reason",
                    "step": active,
                    "proposed_goal": clean_goal,
                }
            active.setdefault("replans", []).append({
                "round": round_index,
                "previous_goal": str(active.get("goal") or ""),
                "replacement_goal": clean_goal,
                "reason": str(current_replan_reason).strip()[:600],
            })
            active["goal"] = clean_goal
            active["last_manager_round"] = round_index
            return {"accepted": True, "reason": "current_step_replanned", "step": active, "forced": True}

        previous = [step for step in self.steps if step.get("status") == "complete"]
        repeated = next(
            (step for step in reversed(previous) if goals_equivalent(clean_goal, str(step.get("goal") or ""))),
            None,
        )
        if repeated is not None:
            if not str(reopen_reason or "").strip():
                return {
                    "accepted": False,
                    "reason": "completed_step_reissued",
                    "step": repeated,
                    "proposed_goal": clean_goal,
                }

        expected_id = f"S{self.next_index:04d}"
        candidate_id = str(requested_id or "").strip()
        # The model cannot jump the cursor by inventing or reusing an ID.
        if candidate_id != expected_id:
            candidate_id = expected_id
        numeric = re.search(r"(\d+)$", candidate_id)
        if numeric:
            self.next_index = max(self.next_index, int(numeric.group(1)) + 1)
        else:
            self.next_index += 1
        step = {
            "step_id": candidate_id,
            "goal": clean_goal,
            "status": "active",
            "first_manager_round": round_index,
            "last_manager_round": round_index,
            "audit_status": "pending",
        }
        if repeated is not None:
            step["reopens_step_id"] = repeated["step_id"]
            step["reopen_reason"] = str(reopen_reason).strip()[:600]
        self.steps.append(step)
        self.active_step_id = candidate_id
        return {"accepted": True, "reason": "new_step", "step": step, "forced": False}

    def record_audit(
        self,
        *,
        status: str,
        integrity_status: str,
        contract_audit_status: str,
        round_index: int,
        report: str = "",
        step_verdict: str = "",
    ) -> dict[str, Any] | None:
        """Record the run-level Supervisor's verdict for the active step."""
        step = self.active_step()
        if step is None:
            return None
        current_substep = step.get("current_substep") if isinstance(step.get("current_substep"), dict) else None
        audited_goal = current_substep if current_substep is not None else step
        audited_id = str(audited_goal.get("step_id") or step["step_id"])
        local_verdict = str(step_verdict or extract_current_step_verdict(report, audited_id)).upper()
        # A report-level "complete" may describe a generic visual scan while
        # never checking the active semantic step.  Advance only when the
        # The run-level supervisor explicitly verdicts this exact step as PASS.
        complete = (
            local_verdict == "PASS"
            and integrity_status == "clean"
            and contract_audit_status not in {"needs_revision", "invalid"}
        )
        audit_state = (
            "PASS" if complete else
            local_verdict if local_verdict else
            "UNVERIFIED" if status == "complete" else
            str(status or "blocked")
        )
        step.update({
            "last_supervisor_round": round_index,
            "audit_status": audit_state,
            "integrity_status": integrity_status,
            "contract_audit_status": contract_audit_status,
            "last_audit_excerpt": str(report or "")[:1200],
        })
        if current_substep is not None and not complete:
            current_substep.update({
                "last_supervisor_round": round_index,
                "audit_status": audit_state,
                "integrity_status": integrity_status,
                "contract_audit_status": contract_audit_status,
                "last_audit_excerpt": str(report or "")[:1200],
            })
        if complete:
            if current_substep is not None:
                current_substep.update({
                    "status": "complete",
                    "audit_status": "PASS",
                    "last_supervisor_round": round_index,
                    "last_audit_excerpt": str(report or "")[:1200],
                })
                step.setdefault("validated_substeps", []).append(dict(current_substep))
                step.pop("current_substep", None)
                step["status"] = "active"
                step["audit_status"] = "SUBSTEP_PASS_PARENT_PENDING"
            else:
                # EXPECTED_PART_IDS links this concrete Manager task to a
                # score forecast; it does not make the forecast a semantic
                # parent. A local PASS completes this cursor step regardless
                # of whether the associated predicted result is complete.
                step["status"] = "complete"
                self.active_step_id = None
        return step

    def supersede_active(
        self,
        *,
        reason: str,
        round_index: int,
        scope: str = "active_chain",
    ) -> dict[str, Any] | None:
        """Retire a supervisor-confirmed extraneous cursor without claiming task completion."""
        active = self.active_step()
        if active is None:
            return None
        reason = str(reason or "").strip()[:1200]
        current_substep = active.get("current_substep") if isinstance(active.get("current_substep"), dict) else None
        if scope not in {"active_substep", "active_chain"}:
            return None
        retired: list[str] = []
        if current_substep is not None:
            current_substep.update({
                "status": "superseded",
                "audit_status": "SUPERSEDED",
                "superseded_round": int(round_index),
                "superseded_reason": reason,
            })
            active.setdefault("superseded_substeps", []).append(dict(current_substep))
            retired.append(str(current_substep.get("step_id") or ""))
            active.pop("current_substep", None)
        if scope == "active_chain":
            active.update({
                "status": "superseded",
                "audit_status": "SUPERSEDED",
                "superseded_round": int(round_index),
                "superseded_reason": reason,
            })
            retired.append(str(active.get("step_id") or ""))
            self.active_step_id = None
        else:
            active.update({"status": "active", "audit_status": "SUBSTEP_SUPERSEDED_PARENT_PENDING"})
        return {
            "retired_step_ids": [item for item in retired if item],
            "scope": scope,
            "reason": reason,
        }

    def manager_context(self) -> str:
        if not self.steps:
            return (
                "无持久语义步骤记录；本轮必须从当前审计状态初始化路线。\n"
                f"下一个可分配步骤 ID：S{self.next_index:04d}"
            )
        active = self.active_step()
        active_substep = active.get("current_substep") if active else None
        lines = [f"当前语义步骤游标：{self.to_dict()['current_index']}（已审计完成数）"]
        if isinstance(active_substep, dict):
            lines.append(
                f"当前活动小步骤 ID：{active_substep.get('step_id')}。"
                "本步骤尚未通过审核；本轮必须继续或修正它，并原样复用此 ID。"
                "不得分配新 ID；只有当前小步骤审核通过后，才可使用新的可分配 ID。"
            )
        else:
            lines.append(f"下一个可分配步骤 ID：S{self.next_index:04d}")
        for step in self.steps[-20:]:
            lines.append(
                f"- {step['step_id']} [{step.get('status', 'unknown')}] "
                f"{step.get('goal', '')}；最近审计={step.get('audit_status', 'pending')}"
            )
        if active:
            lines.append(f"当前语义步骤：{active['step_id']} — {active.get('goal', '')}")
            if active.get("expected_part_ids"):
                lines.append(
                    f"本步骤关联的盲预测项：{active.get('expected_part_ids')}；"
                    f"本轮阶段={active.get('expected_part_progress', 'unlabeled')}。"
                    "预测项关联只用于分数进展跟踪，不改变语义步骤的独立编号和审核完成状态。"
                )
            completed_substeps = active.get("validated_substeps")
            if isinstance(completed_substeps, list) and completed_substeps:
                lines.append("已通过监督器独立审核的父级小步骤：")
                lines.extend(
                    f"  - {item.get('step_id')}: {item.get('goal')}"
                    for item in completed_substeps[-12:] if isinstance(item, dict)
                )
            current_substep = active.get("current_substep")
            if isinstance(current_substep, dict):
                lines.append(
                    f"当前待审计小步骤：{current_substep.get('step_id')} — {current_substep.get('goal')}；"
                    f"当前步骤 ID 必须继续使用 {current_substep.get('step_id')}；"
                    "必须先完成或修正该小步骤并通过监督器独立审核，之后才可分配新 ID。"
                )
            else:
                lines.append(
                    f"下一个可分配小步骤 ID：S{self.next_index:04d}。可将父级目标拆成单一、可观察的小步骤；"
                    "小步骤必须沿用当前父级游标，审核通过后继续当前父级。"
                )
            lines.append("只有父级目标整体通过审核后才关闭该语义步骤；小步骤 PASS 不会关闭父级。")
        else:
            lines.append("当前没有未完成步骤；规划下一个尚未完成的语义步骤，不得重新发布已 PASS 步骤。")
        return "\n".join(lines)


def extract_step_id(text: str) -> str:
    match = re.search(r"(?im)^\s*(?:当前步骤ID|current\s+step\s+id)\s*[:=：]\s*([\w.-]+)", str(text or ""))
    return match.group(1) if match else ""


def extract_reopen_reason(text: str) -> str:
    match = re.search(r"(?im)^\s*REOPEN_COMPLETED_STEP\s*[:=：]\s*(.+?)\s*$", str(text or ""))
    return match.group(1).strip() if match else ""


def extract_current_replan_reason(text: str) -> str:
    match = re.search(r"(?im)^\s*REPLACE_CURRENT_STEP\s*[:=：]\s*(.+?)\s*$", str(text or ""))
    return match.group(1).strip() if match else ""


def extract_plan_current_goal(text: str) -> str:
    """Read only the Manager-selected step, with the legacy GUI Task fallback."""
    raw = str(text or "")
    step = re.search(
        r"(?ims)^[ \t]*(?:当前执行步骤|当前步骤|active\s+executor\s+step|current\s+step)[ \t]*[:：][ \t]*(.+?)(?=^[ \t]*(?:当前步骤ID|current\s+step\s+id|任务|task|步骤路线|动作路线|完整路线|执行路线|验收标准|相关审计报告|相关已审计状态|边界|下一步|step\s+route|action\s+route|acceptance\s+criteria|boundaries)[ \t]*[:：]|\Z)",
        raw,
    )
    if step and step.group(1).strip():
        return step.group(1).strip()
    task = re.search(
        r"(?ims)^[ \t]*(?:任务|task)[ \t]*[:：][ \t]*(.+?)(?=^[ \t]*(?:当前执行步骤|当前步骤|当前步骤ID|步骤路线|动作路线|完整路线|执行路线|验收标准|相关审计报告|相关已审计状态|边界|下一步|step\s+route|acceptance\s+criteria|next)[ \t]*[:：]|\Z)",
        raw,
    )
    return task.group(1).strip() if task else ""


def replace_active_step(text: str, goal: str, step_id: str) -> str:
    """Replace only the explicit active-step block; preserve Manager's plan."""
    raw = str(text or "")
    pattern = re.compile(
        r"(?ims)(^[ \t]*(?:当前执行步骤|当前步骤|active\s+executor\s+step|current\s+step)[ \t]*[:：][ \t]*)(.+?)(?=^[ \t]*(?:当前步骤ID|current\s+step\s+id|任务|task|步骤路线|动作路线|完整路线|执行路线|验收标准|相关审计报告|相关已审计状态|边界|下一步|COVERAGE_SCOPE_ID|step\s+route|action\s+route|acceptance\s+criteria|boundaries)[ \t]*[:：=]|\Z)"
    )
    updated, count = pattern.subn(lambda match: match.group(1) + goal.rstrip() + "\n", raw, count=1)
    if count:
        id_pattern = re.compile(r"(?im)^([ \t]*(?:当前步骤ID|current\s+step\s+id)[ \t]*[:=：][ \t]*)[^\r\n]+")
        seen_id = False

        def normalize_id(match: re.Match[str]) -> str:
            nonlocal seen_id
            if seen_id:
                return ""
            seen_id = True
            return match.group(1) + step_id

        updated, id_count = id_pattern.subn(normalize_id, updated)
        if not id_count:
            updated = pattern.sub(lambda match: match.group(0).rstrip() + f"\n当前步骤ID: {step_id}\n", updated, count=1)
        return updated
    # Legacy GUI Task fallback: insert an explicit authoritative step before
    # the first route marker so downstream extraction cannot guess.
    route = re.search(r"(?im)^\s*下一步\s*[:：]", raw)
    insertion = f"当前执行步骤: {goal.rstrip()}\n当前步骤ID: {step_id}\n"
    if route:
        return raw[:route.start()] + insertion + raw[route.start():]
    return raw.rstrip() + "\n\n" + insertion


def replace_manager_task(text: str, goal: str) -> str:
    pattern = re.compile(
        r"(?ims)(^[ \t]*(?:任务|task)[ \t]*[:：][ \t]*)(.+?)(?=^[ \t]*(?:当前执行步骤|当前步骤|当前步骤ID|步骤路线|验收标准|相关审计报告|相关已审计状态|边界|下一步|task\s+contract|step\s+route|acceptance\s+criteria|related\s+audit\s+reports|related\s+audited\s+state|boundaries|next)[ \t]*[:：]|\Z)"
    )
    return pattern.sub(lambda match: match.group(1) + goal.rstrip() + "\n", str(text or ""), count=1)


def manager_gui_route_is_invalid(text: str, reason: str) -> str:
    """Convert a regressive GUI plan into a Harness-retryable invalid route."""
    raw = str(text or "")
    route_re = re.compile(
        r"(?im)^\s*(?:下一步\s*[:：]\s*(?:GUI任务|CLI任务|请示用户|请示|询问用户|完成|阻塞)|Next\s*:\s*(?:gui|cli|ask|done|complete|blocked))(?:\s*—.*)?\s*$"
    )
    updated, count = route_re.subn("下一步: 无效", raw, count=1)
    if not count:
        updated = raw.rstrip() + "\n\n下一步: 无效"
    return (
        updated.rstrip()
        + "\nSEMANTIC_PROGRESS_GATE=REJECTED\n"
        + f"Harness 语义步骤游标拒绝该计划：{reason}\n"
        + "请保留已审计完成步骤，并规划游标指向的下一个未完成步骤；不得派发 GUI 动作。"
    )


def reconcile_manager_step(
    ledger: SemanticProgressLedger,
    plan_text: str,
    *,
    round_index: int,
) -> tuple[str, dict[str, Any]]:
    """Bind a GUI plan to the durable cursor and rewrite only its active step."""
    goal = extract_plan_current_goal(plan_text)
    if not goal:
        return manager_gui_route_is_invalid(
            plan_text,
            "Manager 的 GUI 计划缺少可解析的当前执行步骤；不能让 Executor 猜测或继承旧目标。",
        ), {"accepted": False, "reason": "missing_current_step", "step": None}
    proposal = ledger.propose(
        goal,
        round_index=round_index,
        requested_id=extract_step_id(plan_text),
        reopen_reason=extract_reopen_reason(plan_text),
        current_replan_reason=extract_current_replan_reason(plan_text),
    )
    if not proposal.get("accepted"):
        old_step = proposal.get("step") or {}
        current_substep = proposal.get("active_substep") or old_step.get("current_substep")
        requested_id = extract_step_id(plan_text) or "未提供步骤 ID"
        if isinstance(current_substep, dict):
            active_id = str(current_substep.get("step_id") or "unknown")
            if requested_id != active_id:
                reason = (
                    f"当前活动小步骤是 {active_id}，Manager 输出了 {requested_id}；"
                    f"请继续或修正 {active_id}，并沿用该 ID。该步骤审核通过后才能分配新 ID。"
                )
            else:
                reason = (
                    f"当前活动小步骤是 {active_id}，本轮必须继续或修正该步骤；"
                    "计划目标与活动小步骤不一致，不能跳到其他目标。"
                )
        else:
            reason = (
                f"当前游标要求继续 {old_step.get('step_id', 'unknown')}"
                f"（{old_step.get('status', 'unknown')}）：{old_step.get('goal', '当前未完成步骤')}；"
                f"当前计划目标 {proposal.get('proposed_goal', goal)!r} 不符合游标约束。"
            )
        return manager_gui_route_is_invalid(plan_text, reason), proposal
    step = proposal["step"]
    expected_part_ids, part_progress = _plan_part_metadata(plan_text)
    if expected_part_ids:
        step["expected_part_ids"] = expected_part_ids
        step["expected_part_progress"] = part_progress
    active_goal = str((step.get("current_substep") or {}).get("goal") or step["goal"])
    rewritten = replace_active_step(plan_text, active_goal, str(step["step_id"]))
    if proposal.get("forced") or isinstance(step.get("current_substep"), dict):
        rewritten = replace_manager_task(rewritten, active_goal)
    return rewritten, proposal


def bind_codex_approved_substep(
    ledger: SemanticProgressLedger,
    plan_text: str,
    proposed_goal: str,
    *,
    requested_id: str,
    proposed_step_id: str = "",
    round_index: int,
    reason: str,
) -> tuple[str, dict[str, Any]]:
    """Keep the durable parent step while routing a Codex-approved substep.

    The Manager may propose a smaller action (for example, navigate before
    opening a file).  That action is useful to the Executor, but passing its
    local audit must not accidentally mark the larger persistent goal done.
    """
    active = ledger.active_step()
    candidate = str(proposed_goal or "").strip()
    if active is None or not candidate:
        return manager_gui_route_is_invalid(
            plan_text, "无法把子步骤绑定到当前活动步骤：活动步骤或候选目标缺失。"
        ), {"accepted": False, "reason": "missing_active_step_or_subgoal", "step": active}
    if str(requested_id or "").strip() != str(active.get("step_id") or ""):
        return manager_gui_route_is_invalid(
            plan_text, "子步骤必须绑定到当前活动父步骤；不得借语义判断跳过父游标。"
        ), {
            "accepted": False,
            "reason": "active_step_id_mismatch",
            "step": active,
            "proposed_goal": candidate,
        }

    round_number = int(round_index)
    parent_goal = str(active.get("goal") or "")
    current_substep = active.get("current_substep")
    if isinstance(current_substep, dict):
        if not goals_equivalent(candidate, str(current_substep.get("goal") or ""), threshold=0.58):
            return manager_gui_route_is_invalid(
                plan_text, "当前父步骤下已有未通过审核的小步骤；必须先继续或修正它。"
            ), {
                "accepted": False,
                "reason": "active_substep_must_be_audited_first",
                "step": active,
                "proposed_goal": candidate,
                "active_substep": current_substep,
            }
        current_substep["last_manager_round"] = round_number
        substep = current_substep
    else:
        expected_id = f"S{ledger.next_index:04d}"
        substep_id = str(proposed_step_id or "").strip() or expected_id
        if substep_id != expected_id:
            return manager_gui_route_is_invalid(
                plan_text, f"新小步骤编号必须是游标给出的 {expected_id}，收到 {substep_id}。"
            ), {
                "accepted": False,
                "reason": "substep_id_not_next",
                "step": active,
                "proposed_goal": candidate,
            }
        ledger.next_index += 1
        substep = {
            "step_id": substep_id,
            "goal": candidate,
            "status": "active",
            "first_manager_round": round_number,
            "last_manager_round": round_number,
            "audit_status": "pending",
            "reason": str(reason or "").strip()[:600],
        }
        active["current_substep"] = substep
    expected_part_ids, part_progress = _plan_part_metadata(plan_text)
    if expected_part_ids:
        active["expected_part_ids"] = expected_part_ids
        # Once the proposed goal is bound as a child, it is a local step by
        # definition. A Manager's "complete" label must not make this child
        # trigger the parent prediction's score checkpoint.
        active["expected_part_progress"] = "step"
    active.setdefault("attempted_substeps", []).append({
        "step_id": substep["step_id"],
        "round": round_number,
        "goal": candidate,
        "reason": str(reason or "").strip()[:600],
    })
    active["last_manager_round"] = round_number

    # Route the child goal to GUI roles while retaining the parent's cursor.
    # A child PASS clears only current_substep; the parent remains active.
    rewritten = replace_active_step(plan_text, candidate, str(active["step_id"]))
    rewritten = replace_manager_task(rewritten, candidate)
    rewritten = re.sub(
        r"(?im)^(\s*EXPECTED_PART_PROGRESS\s*=\s*)(?:step|complete)\s*$",
        r"\1step",
        rewritten,
    )
    detail = (
        f"父级语义步骤目标（{active['step_id']}）: {parent_goal}\n"
        f"本轮小步骤 ID: {substep['step_id']}\n"
        "本轮只执行并审计当前小步骤；小步骤 PASS 后继续父级目标，不代表整个预测项完成或分数门控解除。"
    )
    route = re.search(r"(?im)^\s*下一步\s*[:：]", rewritten)
    if route:
        rewritten = rewritten[:route.start()] + detail + "\n" + rewritten[route.start():]
    else:
        rewritten = rewritten.rstrip() + "\n" + detail + "\n"
    return rewritten, {
        "accepted": True,
        "reason": "codex_approved_substep",
        "step": active,
        "substep": substep,
        "proposed_goal": candidate,
        "parent_goal": parent_goal,
        "forced": False,
    }


def bind_codex_approved_active_substep(
    ledger: SemanticProgressLedger,
    plan_text: str,
    proposed_goal: str,
    *,
    requested_id: str,
    round_index: int,
    reason: str,
) -> tuple[str, dict[str, Any]]:
    """Bind a Codex-approved paraphrase/continuation to the existing child ID.

    The semantic judge, rather than lexical similarity, decides whether a new
    Manager wording still advances the already-active substep. The cursor ID
    remains structural and must match exactly.
    """
    active = ledger.active_step()
    current = active.get("current_substep") if isinstance(active, dict) else None
    candidate = str(proposed_goal or "").strip()
    if not isinstance(current, dict) or not candidate:
        return manager_gui_route_is_invalid(
            plan_text, "没有可续接的活动小步骤或候选目标为空。"
        ), {"accepted": False, "reason": "missing_active_substep_or_goal", "step": active}
    expected_id = str(current.get("step_id") or "")
    if str(requested_id or "").strip() != expected_id:
        return manager_gui_route_is_invalid(
            plan_text, f"活动小步骤 ID 必须是 {expected_id}，收到 {requested_id or '未提供'}。"
        ), {
            "accepted": False,
            "reason": "active_substep_id_mismatch",
            "step": active,
            "active_substep": current,
            "proposed_goal": candidate,
        }

    round_number = int(round_index)
    current["last_manager_round"] = round_number
    active["last_manager_round"] = round_number
    active.setdefault("attempted_substeps", []).append({
        "step_id": expected_id,
        "round": round_number,
        "goal": candidate,
        "reason": str(reason or "").strip()[:600],
        "semantic_continuation": True,
    })

    # Keep the Manager's task-specific operational wording for this round, but
    # bind it to the exact active cursor ID. The ledger retains its canonical
    # goal and advances only after an independent audit.
    rewritten = replace_active_step(plan_text, candidate, expected_id)
    rewritten = replace_manager_task(rewritten, candidate)
    rewritten = re.sub(
        r"(?im)^(\s*EXPECTED_PART_PROGRESS\s*=\s*)(?:step|complete)\s*$",
        r"\1step",
        rewritten,
    )
    parent_id = str(active.get("step_id") or "")
    detail = (
        f"父级语义步骤目标（{parent_id}）: {active.get('goal', '')}\n"
        f"当前续接小步骤 ID: {expected_id}\n"
            "本轮仍是同一未完成小步骤；只有监督器独立审核通过后，游标才可推进。"
    )
    route = re.search(r"(?im)^\s*下一步\s*[:：]", rewritten)
    if route:
        rewritten = rewritten[:route.start()] + detail + "\n" + rewritten[route.start():]
    else:
        rewritten = rewritten.rstrip() + "\n" + detail + "\n"
    return rewritten, {
        "accepted": True,
        "reason": "codex_approved_active_substep_continuation",
        "step": active,
        "substep": current,
        "proposed_goal": candidate,
        "forced": False,
    }
