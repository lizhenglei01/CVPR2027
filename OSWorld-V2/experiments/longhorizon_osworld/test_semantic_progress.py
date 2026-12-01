from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from .semantic_progress import SemanticProgressLedger, extract_current_step_verdict, extract_plan_current_goal, extract_step_id, replace_active_step
from .semantic_progress import reconcile_manager_step
from lh_harness.manager import _invalid_plan_feedback
from lh_harness.role_prompts import (
    extract_active_executor_step,
    format_harness_feedback_context,
    parse_role_manager_next_step,
)
from lh_harness.types import ManagedRound
from experiments.longhorizon_osworld.manual_gui_relay import (
    ManualGUIExecutorAdapter,
    ManualPromptRelayAdapter,
)


class SemanticProgressTests(unittest.TestCase):
    def test_same_step_can_be_refined_without_reopening_or_losing_detail(self) -> None:
        ledger = SemanticProgressLedger()
        first = ledger.propose("滚动第 1 页，显示下方正文", round_index=3, requested_id="S0001")
        self.assertTrue(first["accepted"])
        refined_goal = "继续滚动第 1 页，使 Reporting category order 正文和页界清晰可见"
        refined = ledger.propose(refined_goal, round_index=4, requested_id="S0001")
        self.assertTrue(refined["accepted"])
        self.assertEqual(refined["step"]["goal"], refined_goal)
        self.assertEqual(refined["step"]["step_id"], "S0001")
        self.assertEqual(len(refined["step"]["refinements"]), 1)
        changed_page = ledger.propose("显示第 2 页完整内容", round_index=5, requested_id="S0001")
        self.assertFalse(changed_page["accepted"])
        changed_id = ledger.propose(refined_goal, round_index=5, requested_id="S0002")
        self.assertFalse(changed_id["accepted"])

    def test_chinese_page_scope_refinement_is_not_a_new_step(self) -> None:
        ledger = SemanticProgressLedger()
        ledger.propose("切回 PDF，显示第二页完整内容", round_index=5, requested_id="S0001")
        refined = ledger.propose(
            "从 WPS 切回阅读器，并调整阅读视图，使第二页完整页面无遮挡地显示",
            round_index=6, requested_id="S0001",
        )
        self.assertTrue(refined["accepted"])
        self.assertEqual(refined["reason"], "continue_active_step")
        self.assertFalse(ledger.propose("显示第三页完整内容", round_index=7, requested_id="S0001")["accepted"])

    def test_local_audit_pass_advances_even_when_whole_task_is_incomplete(self) -> None:
        ledger = SemanticProgressLedger()
        ledger.propose("显示第 1 页正文和页界", round_index=1, requested_id="S0001")
        report = "状态: incomplete\n完整性: clean\n契约审计: unknown\n\n**S0001 局部验收：通过，可以推进该游标。**"
        self.assertEqual(extract_current_step_verdict(report, "S0001"), "PASS")
        recorded = ledger.record_audit(
            status="incomplete", integrity_status="clean", contract_audit_status="unknown",
            round_index=1, report=report,
        )
        self.assertEqual(recorded["status"], "complete")
        self.assertIsNone(ledger.active_step())
        self.assertEqual(ledger.propose("显示第 2 页完整内容", round_index=2)["reason"], "new_step")

    def test_local_unknown_does_not_advance_and_integrity_still_gates_pass(self) -> None:
        ledger = SemanticProgressLedger()
        ledger.propose("显示目标区域", round_index=1)
        ledger.record_audit(
            status="complete", integrity_status="clean", contract_audit_status="aligned",
            round_index=1, report="当前步骤验收: UNKNOWN\n目标范围未显示完整",
        )
        self.assertIsNotNone(ledger.active_step())
        ledger.record_audit(
            status="incomplete", integrity_status="suspect", contract_audit_status="aligned",
            round_index=2, report="当前步骤验收: PASS\n但截图来源不可信",
        )
        self.assertIsNotNone(ledger.active_step())

    def test_report_complete_without_local_verdict_does_not_close_substep(self) -> None:
        ledger = SemanticProgressLedger()
        parent = ledger.propose(
            "完成 Siri 气泡尾巴穿过黄色圆环的效果",
            round_index=16,
            requested_id="S0001",
        )["step"]
        parent["current_substep"] = {
            "step_id": "S0012",
            "goal": "把新增圆环副本移到尾巴交点并置于尾巴后方",
            "status": "active",
            "audit_status": "pending",
        }

        generic_complete = (
            "状态: complete\n完整性: clean\n契约审计: aligned\n\n"
            "逐候选检查均 PASS；报告没有判断当前步骤 S0012。"
        )
        ledger.record_audit(
            status="complete",
            integrity_status="clean",
            contract_audit_status="aligned",
            round_index=17,
            report=generic_complete,
        )
        self.assertEqual(ledger.active_step()["current_substep"]["step_id"], "S0012")
        self.assertEqual(ledger.active_step()["current_substep"]["status"], "active")
        self.assertEqual(ledger.active_step()["current_substep"]["audit_status"], "UNVERIFIED")

        ledger.record_audit(
            status="incomplete",
            integrity_status="clean",
            contract_audit_status="unknown",
            round_index=17,
            report="当前步骤验收: FAIL（步骤 ID：S0012）\n副本仍在 Siri 图案中央。",
            step_verdict="FAIL",
        )
        self.assertEqual(ledger.active_step()["current_substep"]["step_id"], "S0012")
        self.assertEqual(ledger.active_step()["current_substep"]["status"], "active")
        self.assertEqual(ledger.active_step()["current_substep"]["audit_status"], "FAIL")
    @staticmethod
    def _manager_plan(goal: str, route: str) -> str:
        return (
            "当前任务状态:\n已审计前置步骤。\n"
            "任务契约:\n继续原目标。\n"
            "依赖判断:\nGUI 可操作。\n"
            f"任务: {goal}\n"
            f"当前执行步骤:\n{goal}\n"
            f"步骤路线: {route}\n"
            "COVERAGE_SCOPE_ID=scope\n"
            "下一步: GUI任务"
        )

    def test_current_goal_stops_before_step_id_and_replacement_preserves_cursor(self) -> None:
        plan = (
            "任务: 读取并记录备忘录的 operating model 要求\n"
            "当前执行步骤: S0001：读取并记录备忘录的 operating model 要求\n"
            "当前步骤ID: S0001\n"
            "步骤路线: 继续滚动查看正文\n"
            "下一步: GUI任务"
        )
        self.assertEqual(
            extract_plan_current_goal(plan),
            "S0001：读取并记录备忘录的 operating model 要求",
        )
        rewritten = replace_active_step(plan, "读取并记录备忘录的 operating model 要求", "S0001")
        self.assertEqual(extract_plan_current_goal(rewritten), "读取并记录备忘录的 operating model 要求")

    def test_rewritten_manager_step_has_one_authoritative_id(self) -> None:
        plan = (
            "当前步骤ID: S0001\n"
            "当前执行步骤: 显示第 2 页完整范围\n"
            "任务: 显示第 2 页完整范围\n"
            "当前步骤ID: S0001\n"
            "下一步: GUI任务\n"
        )
        rewritten = replace_active_step(plan, "显示第 2 页完整范围", "S0002")
        self.assertEqual(rewritten.count("当前步骤ID:"), 1)
        self.assertIn("当前步骤ID: S0002", rewritten)

    def test_task080_round5_to_round7_handoff_rejects_navigation_regression(self) -> None:
        ledger = SemanticProgressLedger()
        desktop_plan = self._manager_plan(
            "显示 Desktop 目录内容",
            "目录显示后，打开 memo 并确认正文可读。",
        )
        desktop_plan, desktop_binding = reconcile_manager_step(ledger, desktop_plan, round_index=5)
        self.assertTrue(desktop_binding["accepted"])
        ledger.record_audit(
            status="complete", integrity_status="clean", contract_audit_status="aligned", round_index=5,
            report=f"当前步骤验收: PASS（步骤 ID：{desktop_binding['step']['step_id']}）",
        )

        memo_plan = self._manager_plan(
            "打开疑似 memo 并使正文可读",
            "确认 memo 后读取规则，再修复工作簿。",
        )
        memo_plan, memo_binding = reconcile_manager_step(ledger, memo_plan, round_index=6)
        self.assertEqual(memo_binding["reason"], "new_step")
        memo_step = memo_binding["step"]
        ledger.record_audit(
            status="incomplete", integrity_status="clean", contract_audit_status="aligned", round_index=6
        )

        regressive_plan = self._manager_plan(
            "重新进入 Desktop 并显示文件列表",
            "Desktop 显示后再打开疑似 memo。",
        )
        regressive_plan, binding = reconcile_manager_step(ledger, regressive_plan, round_index=7)
        self.assertFalse(binding["accepted"])
        self.assertEqual(binding["reason"], "active_step_change_requires_reason")
        self.assertEqual(parse_role_manager_next_step(regressive_plan), "invalid")
        self.assertEqual(ledger.active_step()["step_id"], memo_step["step_id"])
        feedback = _invalid_plan_feedback("zh", plan_text=regressive_plan)
        self.assertIn("当前计划目标 '重新进入 Desktop 并显示文件列表'", feedback)
        self.assertIn(f"当前游标要求继续 {memo_step['step_id']}", feedback)
        self.assertIn("打开疑似 memo 并使正文可读", feedback)
        self.assertIn("没有执行 GUI 动作", feedback)
        next_manager_context = format_harness_feedback_context([
            ManagedRound(
                round_index=7,
                next_step="invalid",
                plan_text=regressive_plan,
                harness_feedback=feedback,
            )
        ])
        self.assertIn("当前游标要求继续", next_manager_context)
        self.assertIn("沿用游标指定的未完成步骤重新规划", next_manager_context)

        resumed_plan = self._manager_plan(
            "打开疑似 memo 并使正文可读",
            "打开 memo 后核实正文可读。",
        )
        resumed_plan, resumed = reconcile_manager_step(ledger, resumed_plan, round_index=8)
        self.assertTrue(resumed["accepted"])
        self.assertEqual(resumed["step"]["step_id"], memo_step["step_id"])
        self.assertEqual(
            extract_active_executor_step(resumed_plan, next_step="gui"),
            "打开疑似 memo 并使正文可读",
        )
        self.assertIn(f"当前步骤ID: {memo_step['step_id']}", resumed_plan)
        self.assertEqual(parse_role_manager_next_step(resumed_plan), "gui")

    def test_codex_relay_manager_receives_cursor_and_rejects_regression(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            ledger = SemanticProgressLedger()
            ledger.propose("打开 memo 并使正文可读", round_index=6)
            ledger.record_audit(
                status="incomplete", integrity_status="clean",
                contract_audit_status="unknown", round_index=6,
            )
            ledger.save(workspace / "semantic_progress.json")
            adapter = ManualPromptRelayAdapter(workspace=workspace, role="manager")
            injected = adapter._inject_semantic_cursor("当前任务管理轮次: 7\n管理提示")
            self.assertIn("当前语义步骤：S0001 — 打开 memo 并使正文可读", injected)

            repeated = self._manager_plan("重新进入 Desktop 并显示文件列表", "之后打开 memo")
            repeated = repeated.replace("下一步: GUI任务", "当前任务管理轮次: 7\n下一步: GUI任务")
            corrected, gate = adapter._reconcile_manager_output(repeated, injected)
            self.assertFalse(gate["accepted"])
            self.assertEqual(parse_role_manager_next_step(corrected), "invalid")
            self.assertIn("打开 memo 并使正文可读", corrected)

    def test_active_substep_id_is_reused_and_rejection_names_runtime_ids(self) -> None:
        ledger = SemanticProgressLedger()
        parent = ledger.propose("完成复合目标", round_index=1, requested_id="S0001")["step"]
        parent["current_substep"] = {
            "step_id": "S0042",
            "goal": "修正当前未通过审核的小步骤",
            "status": "active",
            "audit_status": "FAIL",
        }
        ledger.next_index = 43

        context = ledger.manager_context()
        self.assertIn("当前活动小步骤 ID：S0042", context)
        self.assertIn("必须继续或修正它，并原样复用此 ID", context)
        self.assertNotIn("下一个可分配步骤 ID：S0043", context)

        bad_plan = (
            "任务: 修正当前未通过审核的小步骤\n"
            "当前执行步骤: 修正当前未通过审核的小步骤\n"
            "当前步骤ID: S0043\n"
            "下一步: GUI任务\n"
        )
        rejected, proposal = reconcile_manager_step(ledger, bad_plan, round_index=2)
        self.assertFalse(proposal["accepted"])
        self.assertIn("当前活动小步骤是 S0042，Manager 输出了 S0043", rejected)
        self.assertIn("请继续或修正 S0042，并沿用该 ID", rejected)
        self.assertEqual(parse_role_manager_next_step(rejected), "invalid")

    def test_codex_semantic_gate_allows_home_navigation_without_advancing_parent(self) -> None:
        class StubBackend:
            def __init__(self) -> None:
                self.request_args = None

            async def request(self, **kwargs):
                self.request_args = kwargs
                return {
                    "text": json.dumps({
                        "decision": "ALLOW_SUBSTEP",
                        "current_step_id": "S0001",
                        "reason": "进入主目录是查找并打开 daily.xlsx 的合理前置导航。",
                    }, ensure_ascii=False)
                }

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            parent_goal = "导航并打开精确文件名 daily.xlsx，使其成为活动工作簿"
            ledger = SemanticProgressLedger()
            ledger.propose(parent_goal, round_index=1, requested_id="S0001")
            ledger.save(workspace / "semantic_progress.json")
            backend = StubBackend()
            adapter = ManualPromptRelayAdapter(
                workspace=workspace, role="manager", backend=backend
            )
            subgoal = "在当前打开对话框中点击 Home，显示主目录内容"
            plan = (
                f"任务: {subgoal}\n"
                f"当前执行步骤: {subgoal}\n"
                "验收标准: 文件选择器显示主目录内容\n"
                "边界: 不打开替代文件，不修改工作簿\n"
                "下一步: GUI任务\n"
            )

            rewritten, gate, judgment = asyncio.run(
                adapter._reconcile_manager_output_with_codex(
                    plan,
                    "当前任务管理轮次: 2",
                    screenshot_path=workspace / "screen.png",
                    timeout_seconds=30,
                    request_id="request_0002",
                )
            )

            self.assertEqual(backend.request_args["role"], "semantic_step_judge")
            self.assertEqual(judgment["decision"], "ALLOW_SUBSTEP")
            self.assertTrue(gate["accepted"])
            self.assertEqual(gate["reason"], "codex_approved_substep")
            self.assertTrue(gate["manager_step_id_inferred"])
            self.assertEqual(extract_plan_current_goal(rewritten), subgoal)
            self.assertIn("父级语义步骤目标（S0001）", rewritten)
            self.assertIn("本轮小步骤 ID: S0002", rewritten)
            self.assertIn(subgoal, rewritten)

            saved = SemanticProgressLedger.load(workspace / "semantic_progress.json")
            self.assertEqual(saved.active_step()["step_id"], "S0001")
            self.assertEqual(saved.active_step()["goal"], parent_goal)
            self.assertEqual(saved.active_step()["current_substep"]["goal"], subgoal)
            saved.record_audit(
                status="complete", integrity_status="clean",
                contract_audit_status="aligned", round_index=2,
                report="当前步骤验收：PASS（步骤 ID：S0002）；Home 目录已显示，但父级目标仍未完成。",
            )
            self.assertEqual(saved.active_step()["step_id"], "S0001")
            self.assertEqual(saved.active_step()["status"], "active")
            self.assertEqual(saved.active_step()["validated_substeps"][0]["goal"], subgoal)

    def test_codex_semantically_allows_low_lexical_similarity_continuation_of_active_substep(self) -> None:
        class StubBackend:
            def __init__(self) -> None:
                self.request_args = None

            async def request(self, **kwargs):
                self.request_args = kwargs
                return {
                    "text": json.dumps({
                        "decision": "ALLOW_SUBSTEP",
                        "current_step_id": "S0002",
                        "reason": "仍是在 Writer 中读取 Q2 剩余部分及后续页面，只是措辞不同。",
                    }, ensure_ascii=False)
                }

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            ledger = SemanticProgressLedger()
            parent = ledger.propose("读取 my_mistakes.docx 中全部错题内容", round_index=2)["step"]
            parent["current_substep"] = {
                "step_id": "S0002",
                "goal": "在 LibreOffice Writer 中向下滚动已打开的 my_mistakes.docx，逐页显示并读取 Q2 未显示部分和后续页面的错题标记及内容；保持文档不变，不操作其他文件。",
                "status": "active",
                "audit_status": "FAIL",
            }
            ledger.save(workspace / "semantic_progress.json")
            backend = StubBackend()
            adapter = ManualPromptRelayAdapter(
                workspace=workspace, role="manager", backend=backend
            )
            candidate = (
                "继续 S0002。从 Writer 第 1 页向下滚动，读取 Q2 未显示部分和后续页面中的错题内容；"
                "保持文档及其他文件不变。"
            )
            plan = (
                f"任务: {candidate}\n"
                f"当前执行步骤: {candidate}\n"
                "当前步骤ID: S0002\n"
                "验收标准: 读到 Q2 剩余部分和后续页面\n"
                "下一步: GUI任务\n"
            )

            rewritten, gate, judgment = asyncio.run(
                adapter._reconcile_manager_output_with_codex(
                    plan,
                    "当前任务管理轮次: 6",
                    screenshot_path=workspace / "screen.png",
                    timeout_seconds=30,
                    request_id="round6_cursor_replay",
                )
            )

            self.assertEqual(backend.request_args["role"], "semantic_step_judge")
            self.assertEqual(judgment["decision"], "ALLOW_SUBSTEP")
            self.assertTrue(gate["accepted"])
            self.assertEqual(gate["reason"], "codex_approved_active_substep_continuation")
            self.assertEqual(extract_step_id(rewritten), "S0002")
            self.assertNotEqual(parse_role_manager_next_step(rewritten), "invalid")
            saved = SemanticProgressLedger.load(workspace / "semantic_progress.json")
            self.assertEqual(saved.active_step()["current_substep"]["step_id"], "S0002")
            self.assertEqual(saved.active_step()["current_substep"]["audit_status"], "FAIL")
            self.assertEqual(saved.active_step()["current_substep"]["goal"], ledger.active_step()["current_substep"]["goal"])

    def test_codex_semantic_cursor_still_rejects_unrelated_same_id_goal(self) -> None:
        class StubBackend:
            async def request(self, **kwargs):
                return {
                    "text": json.dumps({
                        "decision": "REJECT",
                        "current_step_id": "S0002",
                        "reason": "候选目标转去整理试卷，跳过了尚未完成的文档阅读。",
                    }, ensure_ascii=False)
                }

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            ledger = SemanticProgressLedger()
            parent = ledger.propose("读取 my_mistakes.docx 中全部错题内容", round_index=2)["step"]
            parent["current_substep"] = {
                "step_id": "S0002",
                "goal": "在 Writer 中继续读取 Q2 剩余部分和后续页面。",
                "status": "active",
                "audit_status": "FAIL",
            }
            ledger.save(workspace / "semantic_progress.json")
            adapter = ManualPromptRelayAdapter(
                workspace=workspace, role="manager", backend=StubBackend()
            )
            candidate = "直接匹配试卷并复制到 final_review 文件夹"
            plan = (
                f"任务: {candidate}\n"
                f"当前执行步骤: {candidate}\n"
                "当前步骤ID: S0002\n"
                "下一步: GUI任务\n"
            )
            rewritten, gate, judgment = asyncio.run(
                adapter._reconcile_manager_output_with_codex(
                    plan,
                    "当前任务管理轮次: 7",
                    screenshot_path=workspace / "missing.png",
                    timeout_seconds=30,
                    request_id="unrelated_cursor_candidate",
                )
            )
            self.assertFalse(gate["accepted"])
            self.assertEqual(judgment["decision"], "REJECT")
            self.assertEqual(parse_role_manager_next_step(rewritten), "invalid")
            saved = SemanticProgressLedger.load(workspace / "semantic_progress.json")
            self.assertEqual(saved.active_step()["current_substep"]["step_id"], "S0002")

    def test_codex_cursor_does_not_allow_parent_id_instead_of_active_child_id(self) -> None:
        class MustNotBeCalledBackend:
            async def request(self, **kwargs):
                raise AssertionError("步骤 ID 是结构约束，不应交给语义模型改写")

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            ledger = SemanticProgressLedger()
            parent = ledger.propose("读取完整文档", round_index=1)["step"]
            parent["current_substep"] = {
                "step_id": "S0002",
                "goal": "继续读取文档剩余内容",
                "status": "active",
                "audit_status": "FAIL",
            }
            ledger.save(workspace / "semantic_progress.json")
            adapter = ManualPromptRelayAdapter(
                workspace=workspace, role="manager", backend=MustNotBeCalledBackend()
            )
            plan = (
                "任务: 继续读取文档剩余内容\n"
                "当前执行步骤: 继续读取文档剩余内容\n"
                "当前步骤ID: S0001\n"
                "下一步: GUI任务\n"
            )
            rewritten, gate, judgment = asyncio.run(
                adapter._reconcile_manager_output_with_codex(
                    plan,
                    "当前任务管理轮次: 2",
                    screenshot_path=workspace / "missing.png",
                    timeout_seconds=30,
                    request_id="wrong_parent_cursor_id",
                )
            )
            self.assertFalse(gate["accepted"])
            self.assertIsNone(judgment)
            self.assertEqual(parse_role_manager_next_step(rewritten), "invalid")

    def test_codex_semantic_gate_rejection_fails_closed(self) -> None:
        class StubBackend:
            async def request(self, **kwargs):
                return {
                    "text": json.dumps({
                        "decision": "REJECT",
                        "current_step_id": "S0001",
                        "reason": "候选目标与当前目标无关。",
                    }, ensure_ascii=False)
                }

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            ledger = SemanticProgressLedger()
            ledger.propose("打开指定文件", round_index=1, requested_id="S0001")
            ledger.save(workspace / "semantic_progress.json")
            adapter = ManualPromptRelayAdapter(
                workspace=workspace, role="manager", backend=StubBackend()
            )
            plan = (
                "任务: 打开设置面板\n"
                "当前执行步骤: 打开设置面板\n"
                "当前步骤ID: S0001\n"
                "下一步: GUI任务\n"
            )
            rewritten, gate, judgment = asyncio.run(
                adapter._reconcile_manager_output_with_codex(
                    plan, "轮次 2", screenshot_path=workspace / "missing.png",
                    timeout_seconds=30, request_id="request_0002",
                )
            )
            self.assertFalse(gate["accepted"])
            self.assertEqual(judgment["decision"], "REJECT")
            self.assertEqual(parse_role_manager_next_step(rewritten), "invalid")
            self.assertIn("Codex 语义审核意见", rewritten)
            saved = SemanticProgressLedger.load(workspace / "semantic_progress.json")
            self.assertEqual(saved.active_step()["goal"], "打开指定文件")

    def test_semantic_judge_cannot_override_a_skipped_cursor_id(self) -> None:
        class MustNotBeCalledBackend:
            async def request(self, **kwargs):
                raise AssertionError("不同步骤 ID 必须由代码硬性拒绝")

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            ledger = SemanticProgressLedger()
            ledger.propose("打开指定文件", round_index=1, requested_id="S0001")
            ledger.save(workspace / "semantic_progress.json")
            adapter = ManualPromptRelayAdapter(
                workspace=workspace, role="manager", backend=MustNotBeCalledBackend()
            )
            plan = (
                "任务: 打开指定文件\n"
                "当前执行步骤: 打开指定文件\n"
                "当前步骤ID: S0003\n"
                "下一步: GUI任务\n"
            )
            rewritten, gate, judgment = asyncio.run(
                adapter._reconcile_manager_output_with_codex(
                    plan, "轮次 2", screenshot_path=workspace / "missing.png",
                    timeout_seconds=30, request_id="request_0002",
                )
            )
            self.assertFalse(gate["accepted"])
            self.assertIsNone(judgment)
            self.assertEqual(parse_role_manager_next_step(rewritten), "invalid")

    def test_executor_contract_uses_only_host_marked_manager_task(self) -> None:
        prompt = (
            "CURRENT_MANAGER_TASK_CONTRACT_BEGIN\n"
            "任务: 在文件管理器中打开 Desktop 文件夹。\n"
            "验收标准: 显示 Desktop 内容。\n"
            "边界: 不打开其他文件夹。\n"
            "语义步骤 ID: S0002\n"
            "CURRENT_MANAGER_TASK_CONTRACT_END\n"
            "--- Round 1 auditor report ---\n"
            "任务: 关闭当前 System Check 对话框，使工作簿界面可访问。\n"
            "当前执行步骤:\n关闭当前 System Check 对话框。\n"
        )
        contract = ManualGUIExecutorAdapter._build_executor_target_contract(prompt)
        self.assertIn("持久语义步骤 ID：S0002", contract)
        self.assertIn("任务：在文件管理器中打开 Desktop 文件夹", contract)
        self.assertNotIn("关闭当前 System Check 对话框", contract)
        self.assertNotIn("不打开其他文件夹", contract)

    def test_completed_step_reissue_becomes_retry_not_gui_action(self) -> None:
        ledger = SemanticProgressLedger()
        plan = self._manager_plan("在文件管理器中进入 Desktop 并显示已加载的目录内容", "然后打开 memo")
        plan, binding = reconcile_manager_step(ledger, plan, round_index=1)
        ledger.record_audit(
            status="complete", integrity_status="clean", contract_audit_status="aligned", round_index=1,
            report=f"当前步骤验收: PASS（步骤 ID：{binding['step']['step_id']}）",
        )
        plan, binding = reconcile_manager_step(
            ledger,
            self._manager_plan("通过文件管理器进入 Desktop 并显示已加载的目录内容", "再打开 memo"),
            round_index=2,
        )
        self.assertFalse(binding["accepted"])
        self.assertEqual(parse_role_manager_next_step(plan), "invalid")

    def test_completed_navigation_is_not_reissued_under_rephrased_goal(self) -> None:
        ledger = SemanticProgressLedger()
        first = ledger.propose("在文件管理器中进入 Desktop 并显示已加载的目录内容", round_index=5)
        self.assertTrue(first["accepted"])
        ledger.record_audit(
            status="complete", integrity_status="clean", contract_audit_status="aligned",
            round_index=5, report=f"当前步骤验收: PASS（步骤 ID：{first['step']['step_id']}）；Desktop 内容清晰可见。",
        )
        repeated = ledger.propose("通过文件管理器进入 Desktop，显示目录文件", round_index=7)
        self.assertFalse(repeated["accepted"])
        self.assertEqual(repeated["reason"], "completed_step_reissued")

    def test_unfinished_memo_step_cannot_be_replaced_by_previous_navigation(self) -> None:
        ledger = SemanticProgressLedger()
        desktop = ledger.propose("显示 Desktop 目录内容", round_index=5)
        ledger.record_audit(
            status="complete", integrity_status="clean", contract_audit_status="aligned", round_index=5,
            report=f"当前步骤验收: PASS（步骤 ID：{desktop['step']['step_id']}）",
        )
        memo = ledger.propose("打开指定 PDF 并确认正文可读", round_index=6)
        self.assertNotEqual(memo["step"]["step_id"], desktop["step"]["step_id"])
        ledger.record_audit(
            status="incomplete", integrity_status="clean", contract_audit_status="aligned", round_index=6
        )
        replan = ledger.propose("重新进入 Desktop 并显示文件列表", round_index=7)
        self.assertFalse(replan["accepted"])
        self.assertEqual(replan["reason"], "active_step_change_requires_reason")
        self.assertEqual(replan["step"]["step_id"], memo["step"]["step_id"])
        self.assertEqual(replan["step"]["goal"], "打开指定 PDF 并确认正文可读")

    def test_auditor_is_only_gate_that_advances_cursor(self) -> None:
        ledger = SemanticProgressLedger()
        first = ledger.propose("打开指定 PDF", round_index=1)["step"]
        for status, integrity, contract in (
            ("incomplete", "clean", "aligned"),
            ("complete", "suspect", "aligned"),
            ("complete", "clean", "needs_revision"),
        ):
            ledger.record_audit(
                status=status, integrity_status=integrity, contract_audit_status=contract, round_index=1
            )
            self.assertEqual(ledger.active_step()["step_id"], first["step_id"])
            self.assertEqual(ledger.to_dict()["current_index"], 0)
        ledger.record_audit(
            status="complete", integrity_status="clean", contract_audit_status="unknown", round_index=2,
            report="当前步骤验收: PASS（步骤 ID：S0001）",
        )
        self.assertIsNone(ledger.active_step())
        self.assertEqual(ledger.to_dict()["current_index"], 1)
        second = ledger.propose("读取 PDF 中的操作规则", round_index=3)["step"]
        self.assertNotEqual(second["step_id"], first["step_id"])

    def test_manager_reopen_requires_reason_and_is_recorded_as_new_step(self) -> None:
        ledger = SemanticProgressLedger()
        original = ledger.propose("显示目标目录", round_index=1)["step"]
        ledger.record_audit(
            status="complete", integrity_status="clean", contract_audit_status="aligned", round_index=1,
            report=f"当前步骤验收: PASS（步骤 ID：{original['step_id']}）",
        )
        self.assertFalse(ledger.propose("显示目标目录", round_index=2)["accepted"])
        reopened = ledger.propose(
            "显示目标目录", round_index=2, reopen_reason="后续操作发现界面已离开目标目录"
        )
        self.assertTrue(reopened["accepted"])
        self.assertEqual(reopened["step"]["reopens_step_id"], original["step_id"])
        self.assertTrue(reopened["step"]["reopen_reason"])

    def test_unfinished_step_can_be_replaced_only_with_reason_and_same_id(self) -> None:
        ledger = SemanticProgressLedger()
        original = ledger.propose("打开并读取文档", round_index=1)["step"]
        self.assertFalse(ledger.propose("先检查另一个页面", round_index=2)["accepted"])
        replacement = ledger.propose(
            "通过预览窗格读取文档",
            round_index=2,
            current_replan_reason="文档阅读器启动失败，预览窗格是同一读取目标的可行替代入口",
        )
        self.assertTrue(replacement["accepted"])
        self.assertEqual(replacement["reason"], "current_step_replanned")
        self.assertEqual(replacement["step"]["step_id"], original["step_id"])
        self.assertEqual(replacement["step"]["goal"], "通过预览窗格读取文档")

    def test_progress_round_trips_and_current_id_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "semantic_progress.json"
            ledger = SemanticProgressLedger()
            active = ledger.propose("打开目标文档", round_index=4)["step"]
            ledger.save(path)
            loaded = SemanticProgressLedger.load(path)
            self.assertEqual(loaded.active_step()["step_id"], active["step_id"])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["active_step_id"], active["step_id"])
            plan = "任务: 打开文档\n当前执行步骤: 打开目标文档\n步骤路线: 之后阅读\n下一步: GUI任务"
            rewritten = replace_active_step(plan, active["goal"], active["step_id"])
            self.assertIn(f"当前步骤ID: {active['step_id']}", rewritten)
            self.assertIn("步骤路线: 之后阅读", rewritten)


if __name__ == "__main__":
    unittest.main()
