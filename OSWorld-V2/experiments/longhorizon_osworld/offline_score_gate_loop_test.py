"""Focused offline test for score-gated retry and release behavior."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from experiments.longhorizon_osworld.task_run_supervisor import TaskRunSupervisor
from experiments.longhorizon_osworld.manual_gui_relay import ManualGUIExecutorAdapter
from experiments.longhorizon_osworld.skill_runtime import current_skill_query


class FakeCodex:
    def __init__(self, review: dict[str, Any] | None = None) -> None:
        self.prompts: list[str] = []
        self.review = review or {
            "decision": "REVIEW",
            "category": "target_binding",
            "feedback_recipient": "manager",
            "confidence": "high",
            "root_cause_found": True,
            "diagnosis_summary": "上轮修正后分数仍未增长，需重新核对当前对象与原始目标的绑定。",
            "manager_correction": "重新核对台词对应对象，只重做未达标预测项。",
            "reason": "反馈后尚无预期进展。",
            "evidence_refs": ["manager_plan", "subtask_score"],
            "completed_expected_part_ids": ["P02"],
            "candidate_skill": None,
            "feedback_application": "unclear",
        }

    async def request(self, *, prompt: str, **_: Any) -> dict[str, str]:
        self.prompts.append(prompt)
        if _.get("role") == "manager_plan_supervisor":
            return {"status": "completed", "text": json.dumps({
                "allowed": True,
                "confidence": "high",
                "reason": "计划对应测试预测项，且与原任务及当前步骤一致。",
            }, ensure_ascii=False)}
        return {"status": "completed", "text": json.dumps(self.review, ensure_ascii=False)}


def _round(index: int, score: float, *, part: str = "P02", status: str = "FAIL") -> dict[str, Any]:
    return {
        "round_index": index,
        "task": "task text",
        "round_record": {
            "plan_text": (
                f"任务: 修正预测项 {part}\n当前执行步骤: 直接完成 {part}\n"
                f"EXPECTED_PART_IDS=[\"{part}\"]\nSUBTASK_PHASE=score_bearing_attempt\n"
                f"EXPECTED_PART_PROGRESS=complete\n下一步: GUI任务"
            ),
            "task_contract": "contract",
            "task_state": "state",
            "executor_output": "动作已执行",
            "executor_status": {},
            "auditor_report": "截图报告",
            "auditor_status": {},
            "subtask_score": {
                "status": status,
                "target_status": status,
                "benchmark_score": {"status": "ok", "score": score},
                "reason": "test evidence",
            },
        },
        "evidence_paths": {},
    }


async def run() -> dict[str, Any]:
    executor_prompt = """CURRENT_MANAGER_TASK_CONTRACT_BEGIN
任务：调整 Hey 气泡尾部指向 Siri 图标。
执行步骤：只调整 Hey 气泡。
语义步骤 ID：P02
验收标准：尾尖指向图标。
边界：保留其他对象。
CURRENT_MANAGER_TASK_CONTRACT_END

【监督器直接反馈给 Executor 与动作判断器】
核对选中的确实是 Hey 气泡，不是长文本气泡。
"""
    action_contract = ManualGUIExecutorAdapter._build_executor_target_contract(executor_prompt)
    assert "核对选中的确实是 Hey 气泡" in action_contract

    with tempfile.TemporaryDirectory(prefix="offline_score_gate_") as tmp:
        root = Path(tmp)
        backend = FakeCodex()
        supervisor = TaskRunSupervisor(
            output_dir=root / "run",
            workspace_dir=root / "workspace",
            task_id="063",
            codex_backend=backend,
            score_expectation_profile={
                "likely_score_bearing_parts": [
                    {"part_id": "P02", "part": "P02 outcome", "observable_completion": "P02 visible"},
                    {"part_id": "P03", "part": "P03 outcome", "observable_completion": "P03 visible"},
                ]
            },
            initial_score_snapshot=0.0,
        )
        first = await supervisor.on_round(_round(2, 0.0, status="PASS"))
        assert first["evidence"]["score_gate_pending"] is True
        assert first["evidence"]["score_progress_miss"] is True
        assert "benchmark_score_snapshot" not in backend.prompts[-1]
        assert "P02 的整体完成检查点尚未观察到分数增长" in supervisor.manager_gate_context()
        assert (await supervisor.validate_manager_plan(
            "EXPECTED_PART_IDS=[\"P03\"]\nSUBTASK_PHASE=score_bearing_attempt\nEXPECTED_PART_PROGRESS=step", "gui"
        ))["allowed"] is False
        assert (await supervisor.validate_manager_plan(
            "EXPECTED_PART_IDS=[\"P02\"]\nSUBTASK_PHASE=score_bearing_attempt\nEXPECTED_PART_PROGRESS=step", "gui"
        ))["allowed"] is True

        # A resumed runner must retain the unresolved gate and its correction history.
        supervisor = TaskRunSupervisor(
            output_dir=root / "run",
            workspace_dir=root / "workspace",
            task_id="063",
            codex_backend=backend,
            score_expectation_profile={
                "likely_score_bearing_parts": [
                    {"part_id": "P02", "part": "P02 outcome", "observable_completion": "P02 visible"},
                    {"part_id": "P03", "part": "P03 outcome", "observable_completion": "P03 visible"},
                ]
            },
            initial_score_snapshot=0.0,
        )
        assert "P02 的整体完成检查点尚未观察到分数增长" in supervisor.manager_gate_context()

        second = await supervisor.on_round(_round(3, 0.0, status="PASS"))
        assert second["evidence"]["score_gate_pending"] is True
        assert second["evidence"]["score_progress_miss"] is True
        assert "上轮修正后分数仍未增长" in backend.prompts[-1]

        third = await supervisor.on_round(_round(4, 0.3, status="PASS"))
        assert third["evidence"]["score_gate_released"] is True
        assert third["evidence"]["score_gate_pending"] is False
        assert third["evidence"]["score_progress_miss"] is False
        assert supervisor.manager_gate_context() == ""
        assert (await supervisor.validate_manager_plan(
            "EXPECTED_PART_IDS=[\"P03\"]\nSUBTASK_PHASE=score_bearing_attempt\nEXPECTED_PART_PROGRESS=step", "gui"
        ))["allowed"] is True

        # A miss routes feedback to the diagnosed role. Planning mistakes return to Manager.
        routes = []
        for category, recipient, expected_route in [
            ("action_execution", "executor_or_action_judge", "retry_executor"),
            ("audit_feedback_routing", "manager", "replan_manager"),
            ("target_binding", "manager", "replan_manager"),
        ]:
            review = {
                "decision": "REVIEW",
                "category": category,
                "feedback_recipient": recipient,
                "confidence": "high",
                "root_cause_found": True,
                "diagnosis_summary": "证据显示该角色负责的目标环节没有达到预期结果，需要针对本环节纠正。",
                "direct_correction": (
                    "本角色专属修正：Executor 对照目标文本确认对象后再动作。"
                    if recipient == "executor_or_action_judge" else ""
                ),
                "manager_correction": "只修正当前目标对应的本角色环节，然后重新检查分数。",
                "reason": "预期分数没有增长。",
                "evidence_refs": ["executor_output", "subtask_score"],
                "candidate_skill": None,
            }
            if category == "audit_feedback_routing":
                review["audit_adjudication"] = {
                    "target_status": "PASS",
                    "preserved_constraints": "PASS",
                    "completed_target": "当前小步骤的目标状态与保护约束均由监督器独立核验通过。",
                    "remaining_targets": [],
                    "reason": "截图与本轮目标对应，动作前后证据确认本轮小步骤已完成。",
                    "evidence_refs": ["manager_plan", "executor_screenshot", "action_evidence"],
                }
            routed = TaskRunSupervisor(
                output_dir=root / f"route_{expected_route}",
                workspace_dir=root / "workspace",
                task_id="063",
                codex_backend=FakeCodex(review),
                score_expectation_profile={"likely_score_bearing_parts": [{
                    "part_id": "P02", "part": "P02 outcome", "observable_completion": "P02 visible"
                }]},
                initial_score_snapshot=0.0,
            )
            routed.record_runtime_event("supervisor_feedback_delivered", {
                "source_round": 1,
                "target_round": 2,
                "recipient": recipient,
                "route": expected_route,
                "feedback": "离线回放反馈",
            })
            decision = await routed.on_round(_round(2, 0.0, status="FAIL"))
            assert decision["retry_route"] == expected_route
            assert "监督器直接纠错" in decision["retry_feedback"]
            if expected_route != "replan_manager":
                assert "本角色专属修正" in decision["retry_feedback"]
            if category == "audit_feedback_routing":
                assert decision["subtask_score_override"]["status_source"] == "task_supervisor_adjudication"
                assert decision["subtask_score_override"]["target_status"] == "PASS"
                assert "retry_auditor" not in decision["retry_route"]
                assert "监督器独立审核结论" in decision["manager_feedback"]
            outcomes = [
                json.loads(line)
                for line in (root / f"route_{expected_route}" / "supervision" / "events.jsonl").read_text().splitlines()
            ]
            assert any(
                row.get("event") == "supervisor_feedback_outcome"
                and row.get("source_round") == 1
                and row.get("target_round") == 2
                and row.get("recipient") == recipient
                for row in outcomes
            )
            routes.append(decision["retry_route"])

        # A direct role retry cannot borrow Manager-only guidance.
        missing_direct = TaskRunSupervisor(
            output_dir=root / "missing_direct",
            workspace_dir=root / "workspace",
            task_id="063",
            codex_backend=FakeCodex({
                "decision": "REVIEW",
                "category": "action_execution",
                "feedback_recipient": "executor_or_action_judge",
                "confidence": "high",
                "root_cause_found": True,
                "diagnosis_summary": "动作证据显示执行环节没有完成当前目标要求。",
                "manager_correction": "重新检查动作是否针对正确目标并更新操作。",
                "evidence_refs": ["executor_output", "subtask_score"],
            }),
            score_expectation_profile={"likely_score_bearing_parts": [{
                "part_id": "P02", "part": "P02 outcome", "observable_completion": "P02 visible"
            }]},
            initial_score_snapshot=0.0,
        )
        missing_direct_decision = await missing_direct.on_round(_round(2, 0.0, status="FAIL"))
        assert missing_direct_decision["retry_route"] == "replan_manager"

        # Executor skill retrieval must read the active task contract instead of returning an empty query.
        query = current_skill_query(
            "任务：调整 Hey 气泡尾部指向 Siri 图标。\n当前执行步骤：拖动 Hey 气泡黄色尾柄。\n通用保护：保持其他对象不动。",
            role="gui_executor",
        )
        assert "Hey 气泡" in query and "Siri 图标" in query

        # Candidate Skills stay quarantined; framework candidates require two task IDs.
        evolution_root = root / "evolution"
        valid_skill = {
            "title": "按文本绑定 GUI 对象",
            "applicable_roles": ["gui_executor"],
            "trigger": "多个相似文字对象可能被误选时使用。",
            "procedure": ["先读取目标对象的可见文字。", "核对当前选中对象的文字再操作。"],
            "success_evidence": ["截图中的被选对象文字与任务目标一致。"],
            "not_applicable": ["界面未显示目标对象文本。"],
        }
        failed_evidence = {
            "task_id": "101",
            "subtask_score": {"status": "FAIL", "target_status": "FAIL"},
            "prediction_association": {"score_progress_miss": True},
        }
        skill_owner = TaskRunSupervisor(
            output_dir=root / "skill_case", workspace_dir=root / "workspace", task_id="101",
            evolution_dir=evolution_root,
        )
        skill_owner._save_failure_case(1, failed_evidence, model_review={
            "status": "completed", "root_cause_type": "skill_gap", "category": "target_binding",
            "candidate_skill": valid_skill,
        })
        skill_candidates = list((root / "skill_case" / "supervision" / "candidate_skills").glob("*.json"))
        assert len(skill_candidates) == 1
        saved_skill = json.loads(skill_candidates[0].read_text())
        assert saved_skill["status"] == "quarantined_draft"
        assert saved_skill["validation"]["status"] == "not_run"
        assert saved_skill["promotion"] == "forbidden_until_replay_passes"

        framework_review = {
            "status": "completed", "root_cause_type": "framework_candidate",
            "root_cause_key": "role_feedback_not_delivered", "category": "framework_pattern",
        }
        TaskRunSupervisor(
            output_dir=root / "framework_case_101", workspace_dir=root / "workspace", task_id="101",
            evolution_dir=evolution_root,
        )._save_failure_case(2, failed_evidence, model_review=framework_review)
        first_registry = evolution_root / "failure_cases.jsonl"
        first_rows = [json.loads(line) for line in first_registry.read_text().splitlines()]
        assert first_rows[-1]["cross_task_framework_status"] == "awaiting_cross_task_recurrence"
        assert not (evolution_root / "framework_candidate_patches.jsonl").exists()

        second_evidence = {**failed_evidence, "task_id": "102"}
        TaskRunSupervisor(
            output_dir=root / "framework_case_102", workspace_dir=root / "workspace", task_id="102",
            evolution_dir=evolution_root,
        )._save_failure_case(1, second_evidence, model_review=framework_review)
        patch_rows = [
            json.loads(line)
            for line in (evolution_root / "framework_candidate_patches.jsonl").read_text().splitlines()
        ]
        assert patch_rows[-1]["status"] == "awaiting_replay_and_review"
        assert patch_rows[-1]["auto_applied"] is False
        assert patch_rows[-1]["distinct_task_ids"] == ["101", "102"]
        return {
            "miss_holds_gate": True,
            "other_part_rejected": True,
            "gate_survives_resume": True,
            "repeat_miss_retriggers": True,
            "score_gain_releases_gate": True,
            "role_direct_routes": routes,
            "manager_only_correction_rejected_for_direct_route": True,
            "executor_feedback_reaches_action_judge_contract": True,
            "feedback_delivery_outcome_recorded": True,
            "executor_skill_query_nonempty": True,
            "skill_candidate_quarantined": True,
            "framework_candidate_requires_two_tasks": True,
            "framework_patch_not_auto_applied": True,
        }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), ensure_ascii=False, indent=2))
