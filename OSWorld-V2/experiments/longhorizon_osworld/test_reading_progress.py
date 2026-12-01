import tempfile
import unittest
from pathlib import Path

from experiments.longhorizon_osworld.reading_progress import (
    ReadingProgressLedger,
    enforce_reading_completion_review,
    parse_review_control,
    scope_for_step,
    step_context_from_prompt,
)


class ReadingProgressLedgerTests(unittest.TestCase):
    def test_executor_facts_persist_across_load_and_deduplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            image = workspace / "screens" / "page.png"
            image.parent.mkdir()
            image.write_bytes(b"image")
            path = workspace / "reading_progress.json"
            ledger = ReadingProgressLedger()
            first = ledger.record_observations(
                scope_id="S0001",
                goal="Read the relevant document content",
                round_index=1,
                action_index=2,
                notes=[{"fact": "Q1 is dated 25 May", "source": "Visible document heading"}],
                coverage_updates=[{
                    "unit": "Visible section: Q1",
                    "status": "covered",
                    "summary": "Question and date are readable",
                    "evidence": "Document view",
                }],
                evidence_paths=[image],
                workspace=workspace,
            )
            ledger.save(path)
            loaded = ReadingProgressLedger.load(path)
            second = loaded.record_observations(
                scope_id="S0001",
                goal="Read the relevant document content",
                round_index=2,
                action_index=1,
                notes=[{"fact": "Q1 is dated 25 May", "source": "Visible document heading"}],
                evidence_paths=[image],
                workspace=workspace,
            )
            loaded.save(path)
            reloaded = ReadingProgressLedger.load(path)
            summary = reloaded.summary("S0001")
            self.assertEqual(len(first), 2)
            self.assertEqual(len(second), 1)
            self.assertEqual(summary["observation_count"], 2)
            self.assertEqual(summary["unverified_count"], 2)
            self.assertEqual(summary["observations"][0]["evidence_refs"], ["screens/page.png"])

    def test_observation_does_not_become_verified_without_explicit_review(self):
        ledger = ReadingProgressLedger()
        item = ledger.record_observations(
            scope_id="S2",
            goal="Inspect content",
            round_index=1,
            action_index=1,
            notes=[{"fact": "Observed value 42", "source": "Visible row"}],
        )[0]
        summary = ledger.summary("S2")
        self.assertEqual(item["verification"], "unverified")
        self.assertEqual(summary["verified_count"], 0)

    def test_review_only_confirms_named_records_and_preserves_gaps(self):
        ledger = ReadingProgressLedger()
        records = ledger.record_observations(
            scope_id="S3",
            goal="Read sections",
            round_index=1,
            action_index=1,
            coverage_updates=[
                {"unit": "Section A", "status": "covered", "summary": "A read"},
                {"unit": "Section B", "status": "partial", "summary": "B clipped"},
            ],
        )
        ledger.record_review(
            scope_id="S3",
            goal="Read sections",
            round_index=1,
            role="gui_auditor",
            decision="INCOMPLETE",
            confirmed_ids=[records[0]["observation_id"]],
            remaining_gaps=["Section B is incomplete"],
        )
        summary = ledger.summary("S3")
        self.assertEqual(summary["verified_count"], 1)
        self.assertEqual(summary["observations"][0]["verification"], "auditor_confirmed")
        self.assertEqual(summary["observations"][1]["verification"], "unverified")
        self.assertEqual(summary["remaining_gaps"], ["Section B is incomplete"])

    def test_action_feedback_survives_round_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reading_progress.json"
            ledger = ReadingProgressLedger()
            ledger.record_feedback(
                scope_id="S5",
                goal="Inspect requested content",
                round_index=3,
                action_index=7,
                decision="CONTINUE",
                quality="LOW_PROGRESS",
                observed_change="Moved to another visible section",
                remaining_gap="The lower portion remains clipped",
                next_strategy="Adjust scroll and inspect the missing portion",
            )
            ledger.save(path)
            loaded = ReadingProgressLedger.load(path)
            context = loaded.render_context("S5", role="gui_executor")
            self.assertIn("lower portion remains clipped", context)
            self.assertIn("another visible section", context)

    def test_prompt_rendering_gives_manager_compact_summary_and_executor_evidence(self):
        ledger = ReadingProgressLedger()
        ledger.record_observations(
            scope_id="S4",
            goal="Inspect requested information",
            round_index=1,
            action_index=1,
            notes=[{"fact": "A visible fact", "source": "Section heading"}],
        )
        manager_context = ledger.render_context("S4", role="manager")
        executor_context = ledger.render_context("S4", role="gui_executor")
        self.assertIn("observation_count", manager_context)
        self.assertNotIn('"observations":', manager_context)
        self.assertIn("A visible fact", executor_context)
        self.assertIn("unverified", executor_context)

    def test_review_control_parser_and_step_context(self):
        review = parse_review_control(
            'Status: incomplete\nREADING_PROGRESS_REVIEW: '
            '{"decision":"INCOMPLETE","confirmed_ids":["abc"],"remaining_gaps":["next section"]}'
        )
        self.assertEqual(review["decision"], "INCOMPLETE")
        self.assertEqual(scope_for_step("S0001", "goal"), "S0001")
        self.assertEqual(
            step_context_from_prompt("当前步骤ID: S0002\n当前执行步骤: Read the next section"),
            ("S0002", "Read the next section"),
        )

    def test_reading_completion_requires_explicit_review_but_other_tasks_do_not(self):
        report = (
            'Status: complete\n结果已完成\nREADING_PROGRESS_REVIEW: '
            '{"decision":"COMPLETE","confirmed_ids":["a"],"remaining_gaps":[]}'
        )
        gated = enforce_reading_completion_review(
            report,
            content_coverage_active=True,
            report_is_complete=True,
            review_decision="INCOMPLETE",
        )
        self.assertTrue(gated.startswith("Status: incomplete"))
        self.assertIn("当前步骤保持未完成", gated)

        accepted = enforce_reading_completion_review(
            report,
            content_coverage_active=True,
            report_is_complete=True,
            review_decision="COMPLETE",
            required_coverage_ids=["a"],
            confirmed_ids=["a"],
        )
        self.assertEqual(accepted, report)
        incomplete_review = enforce_reading_completion_review(
            report,
            content_coverage_active=True,
            report_is_complete=True,
            review_decision="COMPLETE",
            required_coverage_ids=["a", "b"],
            confirmed_ids=["a"],
        )
        self.assertTrue(incomplete_review.startswith("Status: incomplete"))
        self.assertEqual(parse_review_control(incomplete_review)["decision"], "INCOMPLETE")
        ordinary_task = enforce_reading_completion_review(
            report,
            content_coverage_active=False,
            report_is_complete=True,
            review_decision="UNCERTAIN",
        )
        self.assertEqual(ordinary_task, report)

    def test_two_round_reading_flow_carries_forward_only_the_gap_then_completes(self):
        ledger = ReadingProgressLedger()
        first = ledger.record_observations(
            scope_id="S-read",
            goal="Read the requested material",
            round_index=1,
            action_index=2,
            coverage_updates=[{
                "unit": "Visible section A",
                "status": "covered",
                "summary": "Section A content was read",
                "evidence": "Screenshot 1",
            }],
        )
        section_a_id = first[0]["observation_id"]
        ledger.record_review(
            scope_id="S-read",
            goal="Read the requested material",
            round_index=1,
            role="gui_auditor",
            decision="INCOMPLETE",
            confirmed_ids=[section_a_id],
            remaining_gaps=["Visible section B has not been read"],
        )

        next_executor_context = ledger.render_context("S-read", role="gui_executor")
        manager_context = ledger.render_context("S-read", role="manager")
        self.assertIn("Visible section A", next_executor_context)
        self.assertIn("Visible section B has not been read", next_executor_context)
        self.assertIn("避免重复已确认内容", next_executor_context)
        self.assertIn("auditor_confirmed", next_executor_context)
        self.assertIn("Visible section B has not been read", manager_context)

        second = ledger.record_observations(
            scope_id="S-read",
            goal="Read the requested material",
            round_index=2,
            action_index=1,
            coverage_updates=[{
                "unit": "Visible section B",
                "status": "covered",
                "summary": "Section B content was read",
                "evidence": "Screenshot 2",
            }],
        )
        section_b_id = second[0]["observation_id"]
        records = ledger.summary("S-read")["observations"]
        coverage_ids = [item["observation_id"] for item in records]
        final_report = "Status: complete\nRequested material has been read"
        gated = enforce_reading_completion_review(
            final_report,
            content_coverage_active=True,
            report_is_complete=True,
            review_decision="COMPLETE",
            required_coverage_ids=coverage_ids,
            confirmed_ids=[section_a_id, section_b_id],
            remaining_gaps=[],
        )
        self.assertEqual(gated, final_report)


if __name__ == "__main__":
    unittest.main()
