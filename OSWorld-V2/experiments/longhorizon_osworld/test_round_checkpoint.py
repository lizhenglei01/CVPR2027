from __future__ import annotations

import unittest

from experiments.longhorizon_osworld.round_checkpoint import application_save_decision


PROFILE = {
    "likely_score_bearing_parts": [{"part_id": "P01", "description": "complete the target change"}]
}


def plan(*, phase: str, progress: str) -> str:
    return (
        'EXPECTED_PART_IDS=["P01"]\n'
        f"SUBTASK_PHASE={phase}\n"
        f"EXPECTED_PART_PROGRESS={progress}\n"
        "下一步: GUI任务\n"
    )


class ConditionalApplicationSaveTests(unittest.TestCase):
    def test_read_only_or_observation_round_does_not_trigger_save(self) -> None:
        eligible, reason, _ = application_save_decision(
            plan_text=plan(phase="observation", progress="complete"),
            subtask_score={"status": "PASS", "target_status": "PASS", "preserved_constraints": "PASS"},
            score_expectation_profile=PROFILE,
        )
        self.assertFalse(eligible)
        self.assertEqual(reason, "not_score_bearing_attempt")

    def test_incomplete_predicted_part_does_not_trigger_save(self) -> None:
        eligible, reason, _ = application_save_decision(
            plan_text=plan(phase="score_bearing_attempt", progress="step"),
            subtask_score={"status": "PASS", "target_status": "PASS", "preserved_constraints": "PASS"},
            score_expectation_profile=PROFILE,
        )
        self.assertFalse(eligible)
        self.assertEqual(reason, "predicted_part_not_complete")

    def test_save_requires_audited_pass_for_predicted_complete_target(self) -> None:
        eligible, reason, mapping = application_save_decision(
            plan_text=plan(phase="score_bearing_attempt", progress="complete"),
            subtask_score={"status": "PASS", "target_status": "PASS", "preserved_constraints": "PASS"},
            score_expectation_profile=PROFILE,
        )
        self.assertTrue(eligible)
        self.assertEqual(reason, "audited_score_bearing_target_complete")
        self.assertEqual(mapping["expected_part_ids"], ["P01"])

    def test_unknown_or_failed_subtask_does_not_trigger_save(self) -> None:
        eligible, reason, _ = application_save_decision(
            plan_text=plan(phase="score_bearing_attempt", progress="complete"),
            subtask_score={"status": "PASS", "target_status": "UNKNOWN", "preserved_constraints": "PASS"},
            score_expectation_profile=PROFILE,
        )
        self.assertFalse(eligible)
        self.assertEqual(reason, "subtask_not_fully_passed")


if __name__ == "__main__":
    unittest.main()
