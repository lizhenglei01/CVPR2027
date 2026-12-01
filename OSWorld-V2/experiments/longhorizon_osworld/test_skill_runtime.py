from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from experiments.longhorizon_osworld.skill_runtime import (
    build_skill_match_candidates,
    build_skill_match_prompt,
    current_skill_query,
    merge_skill_library_payloads,
    parse_skill_match_decision,
    render_skill_context,
    retrieve_skill_hints,
)
from experiments.longhorizon_osworld.third_party_skill_adapter import retrieve_mmskills


class SkillRuntimeTests(unittest.TestCase):
    def test_semantic_matcher_gets_candidates_without_rule_scores(self) -> None:
        candidates, payloads = build_skill_match_candidates(
            [
                {
                    "skill_id": "text_overflow_v1",
                    "skill_name": "Inspect visual relationships",
                    "semantic_goal": "Check task-relevant visual boundaries",
                    "execution_recipe": "Compare the target and its visual context.",
                    "retrieval_score": 8,
                    "matched_keywords": ["overflow"],
                }
            ],
            [
                {
                    "name": "Manage slide layouts",
                    "path": "impress/manage_layout/SKILL.md",
                    "description": "Select and manage slide layouts.",
                    "procedure": "Confirm the selected slide in the navigator.",
                    "score": 13,
                    "metadata": {"application": "libreoffice_impress", "retrieval": {}},
                }
            ],
        )
        self.assertEqual(len(candidates), 2)
        self.assertTrue(all("score" not in item and "retrieval_score" not in item for item in candidates))
        self.assertEqual(set(payloads), {item["candidate_id"] for item in candidates})
        prompt = build_skill_match_prompt(
            role="gui_auditor",
            task_context="Current goal: verify visible text overflow.",
            candidates=candidates,
        )
        self.assertIn("前置导航", prompt)
        self.assertIn("都不直接适用", prompt)
        self.assertIn("verify visible text overflow", prompt)

    def test_semantic_matcher_accepts_none_and_rejects_unknown_candidate(self) -> None:
        accepted = parse_skill_match_decision(
            '{"selected_candidate_id":null,"confidence":"high","reason":"无关"}',
            {"C01"},
        )
        self.assertIsNotNone(accepted)
        self.assertIsNone(accepted["selected_candidate_id"])
        rejected = parse_skill_match_decision(
            '{"selected_candidate_id":"C99","confidence":"high","reason":"bad id"}',
            {"C01"},
        )
        self.assertIsNone(rejected)

    def test_skill_lookup_uses_current_subtask_not_history_or_global_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            library = Path(__file__).with_name("default_skill_library.json")
            (workspace / "skill_library.json").write_text(
                library.read_text(encoding="utf-8"), encoding="utf-8"
            )
            prefix = "原始任务: 判断空白页。\n历史审计: 第 2 页正文为空。\n"
            current = (
                "刚完成的 GUI/视觉 子任务:\n"
                "当前执行步骤: 关闭挡住工作簿的对话框。\n"
                "验收标准: 对话框消失。\n"
                "executor 自然语言输出: 已关闭。\n"
            )
            query = current_skill_query(prefix + current, role="gui_auditor")
            self.assertNotIn("空白页", query)
            self.assertFalse(retrieve_skill_hints(workspace, query, role="gui_auditor")[0])
            blank = current.replace("对话框消失", "若整页确为空，需确认目标页完整可见")
            blank = blank.replace("executor 自然语言输出: 已关闭", "executor 自然语言输出: 第2页正文为空，仅见页脚")
            query = current_skill_query(prefix + blank, role="gui_auditor")
            hints, _ = retrieve_skill_hints(workspace, query, role="gui_auditor")
            self.assertEqual([hint["skill_id"] for hint in hints], ["gui_visible_emptiness_verification_v1"])

    def test_auditor_skill_query_includes_current_round_executor_evidence(self) -> None:
        prompt = """历史审计: 第2页正文为空。
刚完成的 GUI/视觉 子任务:
当前执行步骤: 读取 memo 第2页并报告可见要求。
验收标准: 页面内容清晰可读。
executor 自然语言输出: 第2页正文区域为空白，仅见页脚；未见明确要求。
Executor 动作与截图证据:
- 动作 1: CLICK 参数={\"x\": 10, \"y\": 20}
  动作级判断记录: decision=COMPLETE; observed_change=页码为2 of 2，页面正文为空白。
  动作级判断剩余缺口: 无可读正文。
  动作后截图: /tmp/huge-and-irrelevant-path.png
"""
        query = current_skill_query(prompt, role="gui_auditor")
        self.assertIn("正文区域为空白", query)
        self.assertIn("动作级判断记录", query)
        self.assertNotIn("历史审计", query)
        self.assertNotIn("huge-and-irrelevant-path", query)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            library = Path(__file__).with_name("default_skill_library.json")
            (workspace / "skill_library.json").write_text(
                library.read_text(encoding="utf-8"), encoding="utf-8"
            )
            hints, stats = retrieve_skill_hints(workspace, query, role="gui_auditor")
            self.assertTrue(stats["matched"])
            self.assertEqual(hints[0]["skill_id"], "gui_visible_emptiness_verification_v1")
            self.assertIn("为空", stats["matched_keywords"][0])

    def test_long_executor_summary_does_not_truncate_late_skill_evidence(self) -> None:
        prompt = (
            "刚完成的 GUI/视觉 子任务:\n"
            "当前执行步骤: 阅读当前文档页面。\n"
            "验收标准: 读取页面内容。\n"
            "executor 自然语言输出: " + "无关观察。" * 1200 + "\n"
            "Executor 动作与截图证据:\n"
            "  动作级判断记录: observed_change=页面正文为空白，仅见页脚。\n"
        )
        query = current_skill_query(prompt, role="gui_auditor")
        self.assertGreater(len(query), 4000)
        self.assertIn("页面正文为空白", query)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            library = Path(__file__).with_name("default_skill_library.json")
            (workspace / "skill_library.json").write_text(
                library.read_text(encoding="utf-8"), encoding="utf-8"
            )
            hints, stats = retrieve_skill_hints(workspace, query, role="gui_auditor")
            self.assertTrue(stats["matched"])
            self.assertEqual(hints[0]["skill_id"], "gui_visible_emptiness_verification_v1")
            self.assertIn("为空", stats["matched_keywords"][0])

    def test_blank_page_evidence_skill_is_retrieved_for_relevant_gui_task(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            library = Path(__file__).with_name("default_skill_library.json")
            (workspace / "skill_library.json").write_text(
                library.read_text(encoding="utf-8"), encoding="utf-8"
            )

            hints, stats = retrieve_skill_hints(
                workspace,
                "确认 PDF 第 2 页是否为空：当前页面空白，重开后仍白屏。",
                role="gui_auditor",
            )

            self.assertTrue(stats["matched"])
            self.assertEqual(hints[0]["skill_id"], "gui_visible_emptiness_verification_v1")
            rendered = render_skill_context(hints, role="gui_auditor")
            self.assertIn("from the screenshot before considering task completion", rendered)
            self.assertIn("executor claims", rendered)
            self.assertIn("as a separate conclusion", rendered)
            self.assertIn("SCREENSHOT-FIRST CLASSIFICATION ORDER", rendered)
            self.assertIn("Even a clearly readable footer by itself is not CONTENT_VISIBLE", rendered)
            self.assertIn("a complete page with only a footer is EMPTY_VISIBLE", rendered)
            self.assertIn("all four physical page edges", rendered)
            self.assertIn("Do not mistake the viewport/window edge", rendered)
            self.assertIn("do not replace the current-page class with UNKNOWN", rendered)
            self.assertIn("never claim that hidden PDF data", rendered)

            executor_hints, _ = retrieve_skill_hints(
                workspace,
                "确认 PDF 第 2 页是否为空：当前页面空白，重开后仍白屏。",
                role="gui_executor",
            )
            self.assertFalse(executor_hints)

    def test_executor_evidence_skill_matches_target_page_presentation_step(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            library = Path(__file__).with_name("default_skill_library.json")
            (workspace / "skill_library.json").write_text(
                library.read_text(encoding="utf-8"), encoding="utf-8"
            )
            query = (
                "在查看器中显示目标页面，调整视图使页面完整可见，"
                "让主视图显示文档内容并交付截图证据。"
            )
            hints, stats = retrieve_skill_hints(
                workspace, query, role="gui_executor"
            )
            self.assertTrue(stats["matched"])
            hint_ids = [hint["skill_id"] for hint in hints]
            self.assertIn("gui_target_evidence_acquisition_v1", hint_ids)
            self.assertIn("task_conditioned_gui_reasoning_v1", hint_ids)
            rendered = render_skill_context(hints, role="gui_executor")
            self.assertIn("main content area", rendered)
            self.assertIn("Do not infer that a page is empty", rendered)

    def test_default_visual_reasoning_skill_is_retrieved_for_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            library = Path(__file__).with_name("default_skill_library.json")
            (workspace / "skill_library.json").write_text(
                library.read_text(encoding="utf-8"), encoding="utf-8"
            )
            hints, stats = retrieve_skill_hints(
                workspace,
                "修复第2页右下卡片正文溢出，检查文字与文本框边界关系。",
                role="gui_auditor",
            )
            self.assertTrue(stats["matched"])
            self.assertIn(
                "task_conditioned_gui_reasoning_v1",
                [hint["skill_id"] for hint in hints],
            )

    def test_default_auditor_skill_survives_custom_library_merge(self) -> None:
        default = {
            "schema_version": 2,
            "skills": [{"skill_id": "blank-check", "enabled": True}],
        }
        custom = {
            "schema_version": 2,
            "skills": [{"skill_id": "task-specific", "enabled": True}],
        }
        merged = merge_skill_library_payloads(default, custom)
        self.assertEqual(
            [skill["skill_id"] for skill in merged["skills"]],
            ["blank-check", "task-specific"],
        )

    def test_mmskills_adaptively_selects_one_capability_for_current_subtask(self) -> None:
        library = (
            Path(__file__).parents[2]
            / "third_party/MMSkills/skills_library/ubuntu/gui_audit"
        )
        overflow = retrieve_mmskills(
            library,
            "当前步骤检查第2页文本框，确认文字是否溢出所属卡片。",
            limit=2,
        )
        empty = retrieve_mmskills(
            library,
            "判断当前完整页面正文是否为空，截图仅见页脚。",
            limit=2,
        )
        unrelated = retrieve_mmskills(
            library,
            "关闭遮挡窗口并确认目标应用恢复显示。",
            limit=2,
        )
        self.assertEqual(
            [item["name"] for item in overflow],
            ["Inspect Task-Relevant Visual Relationships"],
        )
        self.assertEqual(
            [item["name"] for item in empty],
            ["Verify Visible Content Absence"],
        )
        self.assertEqual(unrelated, [])

if __name__ == "__main__":
    unittest.main()
