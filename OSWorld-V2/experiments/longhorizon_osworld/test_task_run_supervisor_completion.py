from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from experiments.longhorizon_osworld.semantic_progress import SemanticProgressLedger
from experiments.longhorizon_osworld.task_run_supervisor import TaskRunSupervisor


class _ReviewBackend:
    def __init__(self, answers: list[dict[str, object]]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    async def request(self, **kwargs):
        self.prompts.append(str(kwargs.get("prompt") or ""))
        answer = self.answers.pop(0)
        return {"status": "completed", "text": json.dumps(answer, ensure_ascii=False)}


class _PlanBackend:
    def __init__(self, answers: list[dict[str, object]]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    async def request(self, **kwargs):
        self.prompts.append(str(kwargs.get("prompt") or ""))
        return {
            "status": "completed",
            "text": json.dumps(self.answers.pop(0), ensure_ascii=False),
        }


def _review(completed_parts: list[str], *, confidence: str = "high") -> dict[str, object]:
    result: dict[str, object] = {
        "decision": "CONTINUE",
        "category": "uncertain",
        "feedback_recipient": "manager",
        "confidence": confidence,
        "root_cause_found": False,
        "completed_expected_part_ids": completed_parts,
        "diagnosis_summary": "截图和本轮目标审核共同确认 Jobs 气泡尾端已经指向嘴部。",
        "reason": "本轮目标审核通过，且累计分数已出现进展。",
        "direct_correction": "",
        "manager_correction": "",
        "evidence_refs": ["auditor_report: 当前目标 PASS", "subtask_score: target_status=PASS"],
        "candidate_skill": None,
    }
    if completed_parts:
        result["audit_adjudication"] = {
            "step_id": "S0001",
            "target_status": "PASS",
            "preserved_constraints": "PASS",
            "completed_target": "当前 Jobs 气泡尾尖已清楚指向嘴部，且锚定对象未移动。",
            "remaining_targets": [],
            "reason": "截图和动作证据确认当前语义步骤已完成，保护约束也保持通过。",
            "evidence_refs": ["manager_plan", "executor_screenshot", "action_evidence"],
        }
    return result


class TaskRunSupervisorCompletionTests(unittest.TestCase):
    def _plan(self) -> str:
        return (
            "当前执行步骤: 让 Steve Jobs 气泡尾端指向嘴部\n"
            'EXPECTED_PART_IDS=["P01"]\n'
            "SUBTASK_PHASE=score_bearing_attempt\n"
            "EXPECTED_PART_PROGRESS=step\n"
        )

    def _round(self, index: int, *, status: str, target_status: str) -> dict[str, object]:
        return {
            "round_index": index,
            "task": "让 Steve Jobs 气泡尾端指向嘴部，并处理 Siri 气泡和圆环。",
            "round_record": {
                "plan_text": self._plan(),
                "task_contract": "Task063 GUI target state",
                "subtask_score": {
                    "status": status,
                    "target_status": target_status,
                    "benchmark_score": {"score": 0.3},
                    "reason": "本轮局部评分结果",
                },
                "auditor_report": "当前步骤验收: PASS",
                "auditor_status": {"status": "complete", "integrity_status": "clean"},
                "executor_output": "完成本轮操作",
            },
            "evidence_paths": {},
        }

    def _prepare_workspace(self, workspace: Path) -> None:
        ledger = SemanticProgressLedger()
        parent = ledger.propose("让 Steve Jobs 气泡尾端指向嘴部", round_index=2, requested_id="S0002")["step"]
        parent["expected_part_ids"] = ["P01"]
        parent["expected_part_progress"] = "step"
        ledger.save(workspace / "semantic_progress.json")

    def _supervisor_with_substep(self, root: Path) -> TaskRunSupervisor:
        workspace = root / "workspace"
        workspace.mkdir()
        ledger = SemanticProgressLedger()
        parent = ledger.propose(
            "确认两个气泡文字清晰可读",
            round_index=1,
            requested_id="S0001",
        )["step"]
        parent["current_substep"] = {
            "step_id": "S0002",
            "goal": "确认短句属于 Siri，长句属于 Steve Jobs",
            "status": "active",
            "audit_status": "pending",
        }
        ledger.save(workspace / "semantic_progress.json")
        return TaskRunSupervisor(
            output_dir=root / "run",
            workspace_dir=workspace,
            task_id="063",
        )

    def test_supervisor_pass_without_step_id_binds_to_active_substep_and_advances_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            supervisor = self._supervisor_with_substep(root)
            review = {
                "status": "completed",
                "confidence": "high",
                "audit_adjudication": {
                    # Mirrors the online failure: a clear PASS, but the model
                    # omitted step_id from the structured result.
                    "target_status": "PASS",
                    "preserved_constraints": "PASS",
                    "completed_target": "两个气泡文字已读出并确认说话者对应关系。",
                    "remaining_targets": ["调整两个气泡尾巴并制作穿环效果。"],
                    "reason": "截图确认两段文字完整可读，且本轮仅完成只读核对。",
                    "evidence_refs": ["executor_final_screenshot.png", "action_evidence"],
                },
            }

            result = supervisor._record_supervisor_cursor_adjudication(review, round_index=3)

            self.assertTrue(result["recorded"])
            self.assertTrue(result["cursor_advanced"])
            self.assertEqual(result["step_id"], "S0002")
            self.assertEqual(result["step_id_source"], "host_bound_active_cursor")
            ledger = SemanticProgressLedger.load(root / "workspace" / "semantic_progress.json")
            active = ledger.active_step()
            self.assertEqual(active["step_id"], "S0001")
            self.assertNotIn("current_substep", active)
            self.assertEqual(active["validated_substeps"][0]["step_id"], "S0002")

    def test_supervisor_explicit_wrong_step_id_still_cannot_advance_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            supervisor = self._supervisor_with_substep(root)
            review = {
                "status": "completed",
                "confidence": "high",
                "audit_adjudication": {
                    "step_id": "S0099",
                    "target_status": "PASS",
                    "preserved_constraints": "PASS",
                    "completed_target": "两个气泡文字已读出并确认说话者对应关系。",
                    "reason": "截图确认两段文字完整可读，且本轮仅完成只读核对。",
                    "evidence_refs": ["executor_final_screenshot.png", "action_evidence"],
                },
            }

            result = supervisor._record_supervisor_cursor_adjudication(review, round_index=3)

            self.assertFalse(result["recorded"])
            self.assertEqual(result["reason"], "supervisor_step_id_missing_or_mismatched")
            ledger = SemanticProgressLedger.load(root / "workspace" / "semantic_progress.json")
            self.assertEqual(ledger.active_step()["current_substep"]["step_id"], "S0002")

    def test_pre_dispatch_gate_rejects_wrong_target_and_rolls_back_cursor_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            ledger = SemanticProgressLedger()
            ledger.propose(
                "把 Steve Jobs 对应的气泡尾尖指向他的嘴部",
                round_index=2,
                requested_id="S0002",
            )
            ledger.save(workspace / "semantic_progress.json")
            backend = _PlanBackend([
                {
                    "allowed": False,
                    "confidence": "high",
                    "reason": "Hey 自我介绍气泡属于 Siri；本计划却让它指向 Steve Jobs，目标对象绑定错误。",
                },
                {
                    "allowed": True,
                    "confidence": "high",
                    "reason": "长文本气泡对应 Steve Jobs，目标与原题及当前游标一致。",
                },
            ])
            supervisor = TaskRunSupervisor(
                output_dir=root / "run",
                workspace_dir=workspace,
                task_id="063",
                task_instruction="辨认气泡台词归属；Jobs 气泡指向嘴部，Siri 气泡指向手机图标。",
                codex_backend=backend,
            )
            # Simulate the adapter's provisional cursor mutation before the
            # guard sees the candidate Manager plan.
            candidate = SemanticProgressLedger.load(workspace / "semantic_progress.json")
            candidate.active_step()["goal"] = "把 Hey 气泡指向 Steve Jobs 的嘴部"
            candidate.save(workspace / "semantic_progress.json")
            wrong_plan = (
                "任务: 调整 Hey 气泡尾部指向 Steve Jobs 嘴部。\n"
                "当前执行步骤: 调整 Hey 气泡尾部指向 Steve Jobs 嘴部。\n下一步: GUI任务"
            )
            rejected = asyncio.run(supervisor.validate_manager_plan(wrong_plan, "gui"))
            self.assertFalse(rejected["allowed"])
            restored = SemanticProgressLedger.load(workspace / "semantic_progress.json").active_step()
            self.assertEqual(restored["goal"], "把 Steve Jobs 对应的气泡尾尖指向他的嘴部")
            correct_plan = (
                "任务: 调整长文本气泡尾部指向 Steve Jobs 嘴部。\n"
                "当前执行步骤: 只调整长文本气泡尾柄，不移动气泡主体。\n下一步: GUI任务"
            )
            accepted = asyncio.run(supervisor.validate_manager_plan(correct_plan, "gui"))
            self.assertTrue(accepted["allowed"])
            self.assertIn("original_task", backend.prompts[0])
            self.assertIn("active_semantic_cursor", backend.prompts[0])

    def test_pass_after_score_gain_closes_manager_omitted_parent_marker(self) -> None:
        part = {
            "part_id": "P01",
            "part": "Jobs 气泡尾端指向嘴部",
            "observable_completion": "Jobs 气泡尾端指向嘴部",
        }
        profile = {"likely_score_bearing_parts": [part]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            self._prepare_workspace(workspace)
            backend = _ReviewBackend([
                _review([]), _review([]), _review(["P01"], confidence="medium")
            ])
            supervisor = TaskRunSupervisor(
                output_dir=root / "run",
                workspace_dir=workspace,
                task_id="063",
                codex_backend=backend,
                score_expectation_profile=profile,
                initial_score_snapshot=0.0,
            )

            failed = asyncio.run(supervisor.on_round({
                **self._round(3, status="PARTIAL", target_status="FAIL"),
            }))
            self.assertEqual(failed["evidence"]["predicted_parts_completed"], [])
            self.assertEqual(SemanticProgressLedger.load(workspace / "semantic_progress.json").active_step()["step_id"], "S0001")

            local_pass = asyncio.run(supervisor.on_round({
                **self._round(4, status="PASS", target_status="PASS"),
            }))
            self.assertEqual(local_pass["evidence"]["predicted_parts_completed"], [])
            self.assertEqual(SemanticProgressLedger.load(workspace / "semantic_progress.json").active_step()["step_id"], "S0001")

            ledger = SemanticProgressLedger.load(workspace / "semantic_progress.json")
            ledger.active_step()["validated_substeps"] = [{
                "step_id": "S0004",
                "goal": "调整尾尖并由 Auditor 核验其指向嘴部",
                "status": "complete",
                "audit_status": "PASS",
            }]
            ledger.save(workspace / "semantic_progress.json")

            passed = asyncio.run(supervisor.on_round({
                **self._round(5, status="PASS", target_status="PASS"),
            }))
            self.assertEqual(passed["evidence"]["predicted_parts_completed"], ["P01"])
            self.assertIsNone(SemanticProgressLedger.load(workspace / "semantic_progress.json").active_step())
            self.assertTrue(any(
                row.get("event") == "score_part_supervisor_completed"
                for row in json.loads("[" + ",".join(
                    (root / "run" / "supervision" / "events.jsonl").read_text().splitlines()
                ) + "]")
            ))

    def test_local_pass_without_whole_part_confirmation_does_not_close_parent(self) -> None:
        part = {"part_id": "P01", "part": "Jobs tail", "observable_completion": "mouth"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            self._prepare_workspace(workspace)
            supervisor = TaskRunSupervisor(
                output_dir=root / "run",
                workspace_dir=workspace,
                task_id="063",
                codex_backend=_ReviewBackend([_review([])]),
                score_expectation_profile={"likely_score_bearing_parts": [part]},
                initial_score_snapshot=0.0,
            )
            result = asyncio.run(supervisor.on_round({
                **self._round(3, status="PASS", target_status="PASS"),
            }))
            self.assertEqual(result["evidence"]["predicted_parts_completed"], [])
            active = SemanticProgressLedger.load(workspace / "semantic_progress.json").active_step()
            self.assertIsNotNone(active)
            self.assertEqual(active["step_id"], "S0001")

    def test_supervisor_completion_without_score_progress_keeps_active_step_and_runs_fresh_reflection(self) -> None:
        part = {"part_id": "P01", "part": "Jobs tail", "observable_completion": "mouth"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            self._prepare_workspace(workspace)
            generic_review = _review(["P01"])
            generic_review["manager_correction"] = "确认 P01 已完成，下一步规划圆环穿线。"
            score_review = _review([])
            score_review.update({
                "decision": "REVIEW",
                "category": "action_execution",
                "feedback_recipient": "executor_or_action_judge",
                "root_cause_found": True,
                "score_miss_root_causes": ["executor_execution"],
                "diagnosis_summary": "Manager 目标明确指定长文本气泡指向嘴部，但实际尾尖没有落到嘴部目标位置。",
                "direct_correction": "保持原目标，只调整已选中的长文本气泡尾柄，使尖端落在嘴部中心；执行后重新截图核验。",
                "manager_correction": "保持当前 Manager 目标不变，等待 Executor 修正后再检查分数。",
                "evidence_refs": ["manager_plan", "executor_final_screenshot.png", "action_evidence[2]"],
            })
            backend = _ReviewBackend([generic_review, score_review])
            supervisor = TaskRunSupervisor(
                output_dir=root / "run",
                workspace_dir=workspace,
                task_id="063",
                codex_backend=backend,
                score_expectation_profile={"likely_score_bearing_parts": [part]},
                initial_score_snapshot=0.3,
            )
            result = asyncio.run(supervisor.on_round({
                **self._round(5, status="PASS", target_status="PASS"),
            }))
            self.assertEqual(result["evidence"]["predicted_parts_completed"], [])
            self.assertEqual(result["evidence"]["score_gate_outcome_status"], "unresolved_score_miss")
            self.assertIn("撤回此前的预测项完成判断", result["reason"])
            self.assertTrue(result["evidence"]["score_gate_pending"])
            active = SemanticProgressLedger.load(workspace / "semantic_progress.json").active_step()
            self.assertIsNotNone(active)
            self.assertEqual(active["step_id"], "S0001")
            self.assertEqual(len(backend.prompts), 2)
            self.assertNotIn('"score_miss_reflection": true', backend.prompts[0])
            self.assertIn('"score_miss_reflection": true', backend.prompts[1])
            self.assertIn("pre_gate_supervisor_review", backend.prompts[1])
            self.assertEqual(result["retry_route"], "retry_executor")
            self.assertIn("尾尖没有落到嘴部目标位置", result["retry_feedback"])
            self.assertNotIn("下一步规划圆环穿线", result["retry_feedback"])
            event_rows = [
                json.loads(line)
                for line in (root / "run" / "supervision" / "events.jsonl").read_text().splitlines()
            ]
            score_reviews = [
                row for row in event_rows
                if row.get("event") == "supervisor_reflection_attempt" and row.get("score_reflection")
            ]
            self.assertEqual(len(score_reviews), 1)
            self.assertEqual(score_reviews[0]["score_miss_root_causes"], ["executor_execution"])


if __name__ == "__main__":
    unittest.main()
