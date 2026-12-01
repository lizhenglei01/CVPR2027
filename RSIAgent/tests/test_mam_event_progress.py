"""Facts survive semantic failures; only independently checked repairs count."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from mam.budget import BudgetController
from core.run_budget import AgentBudget
from mam.event_progress import EventProgressLedger
from mam.monitor import OnlineMonitor
from mam.progress import ProgressTracker
from mam.types import MAMConfig


class EventProgressTests(unittest.TestCase):
    def setUp(self):
        self.cfg = MAMConfig(trigger_policy="event")
        self.ledger = EventProgressLedger("Create smooth animation.", self.cfg)

    def program(self, step, code, exit_code=0):
        return self.ledger.observe(
            dict(
                kind="program",
                iters=step,
                code=code,
                stdout="",
                exit_code=exit_code,
                infra_fail=False,
            )
        )

    def check(self, step, verdict="wrong", repair=None, fresh=True, distinct=True):
        event = dict(
            kind="verification",
            iters=step,
            remaining=100,
            verdict=verdict,
            findings=f"Inspection {step}: the animation remains static.",
        )
        ref = self.ledger.observe(event)
        claim = dict(
            goal_id="G1",
            instruction_quote="Create smooth animation.",
            status="unsatisfied" if verdict == "wrong" else "unknown",
            category="task",
            report_quote=event["findings"],
        )
        if repair is not None:
            claim["repair_review"] = dict(
                problem_binding=dict(target_quote='animation', property_quote='static'),
                action_indices=repair,
                is_repair=True,
                method="change the animation mechanism",
                inspection_fresh=fresh,
                distinct_from_previous=distinct,
                reason="These executed edits target the animation "
                "and replace its previous construction mechanism.",
            )
        self.ledger.update(ref, [claim])
        return event

    def test_facts_are_saved_even_when_semantics_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = MAMConfig(trigger_policy="event", progress_parse_reports=False)
            tracker = ProgressTracker(
                "Create smooth animation.",
                cfg,
                Path(directory),
                SimpleNamespace(),
                BudgetController(cfg),
            )
            tracker.observe(
                dict(
                    kind="program",
                    iters=1,
                    remaining=100,
                    code="change_animation()",
                    stdout="[exit 0]",
                )
            )
            tracker.observe(
                dict(
                    kind="verification",
                    iters=2,
                    remaining=100,
                    verdict="wrong",
                    findings="The animation is still static.",
                )
            )
            data = json.loads((Path(directory) / "progress_ledger.json").read_text())
            attempt = data["attempt_records"][0]
            self.assertTrue(attempt["verifier_reported_failure"])
            self.assertEqual(attempt["actions"][0]["action_event_id"], "E1")
            self.assertEqual(attempt["verifier_event_id"], "E2")
            self.assertEqual(attempt["evidence_status"], "pending_semantic_association")
            self.assertIsNone(attempt["timestamp"])
            self.assertEqual(
                len(
                    (Path(directory) / "execution_facts.jsonl").read_text().splitlines()
                ),
                2,
            )
            self.assertEqual(data["raw_wrong_count"], 1)

    def test_new_distinct_repairs_use_program_assigned_ids(self):
        self.check(1)
        first = self.program(2, "configure_transition()")
        self.check(3, repair=[0])
        second = self.program(4, "configure_timeline()")
        event = self.check(5, repair=[0])
        goal = self.ledger.goals["G1"]
        self.assertEqual(goal["failed_repairs"], 2)
        self.assertEqual(
            [a["action_event_ids"] for a in goal["failed_attempts"]],
            [[first], [second]],
        )
        self.assertEqual(
            [a["verifier_event_id"] for a in goal["failed_attempts"]], ["E3", "E5"]
        )
        self.assertEqual(
            OnlineMonitor(self.cfg).observe(event, self.ledger.risk(event)),
            "goal_specific_semantic_stagnation",
        )

    def test_two_checks_without_new_repair_do_not_count(self):
        self.check(1)
        self.program(2, "configure_transition()")
        self.check(3, repair=[0])
        event = self.check(4, repair=[0])
        self.assertEqual(self.ledger.goals["G1"]["failed_repairs"], 1)
        self.assertFalse(self.ledger.risk(event)["goal_ids"])
        self.assertEqual(
            self.ledger.attempts[-1]["associations"][0]["status"], "pending"
        )

    def test_failed_unknown_and_cosmetic_actions_never_count(self):
        self.check(1)
        self.program(2, "configure_transition()", exit_code=1)
        self.check(3, repair=[0])
        self.program(4, "configure_transition()", exit_code=None)
        self.check(5, repair=[0])
        self.assertEqual(self.ledger.goals["G1"]["failed_repairs"], 0)
        self.program(6, "configure_transition()")
        self.check(7, repair=[0])
        self.program(8, "configure_transition( )")
        self.check(9, repair=[0])
        self.assertEqual(self.ledger.goals["G1"]["failed_repairs"], 1)

    def test_stale_report_or_identical_observation_never_counts_twice(self):
        self.check(1)
        self.program(2, "configure_transition()")
        self.check(3, repair=[0])
        self.program(4, "configure_timeline()")
        self.check(5, repair=[0], fresh=False)
        self.assertEqual(self.ledger.goals["G1"]["failed_repairs"], 1)
        old = self.ledger.reports[-2]["findings"]
        self.program(6, "configure_keyframes()")
        event = dict(
            kind="verification", iters=7, remaining=100, verdict="wrong", findings=old
        )
        ref = self.ledger.observe(event)
        self.ledger.update(
            ref,
            [
                dict(
                    goal_id="G1",
                    instruction_quote="Create smooth animation.",
                    status="unsatisfied",
                    category="task",
                    report_quote=old,
                    repair_review=dict(
                        problem_binding=dict(target_quote='animation', property_quote='static'),
                        action_indices=[0],
                        is_repair=True,
                        inspection_fresh=True,
                        distinct_from_previous=True,
                        method="construct keyframes instead",
                        reason="A substantively different interpolation mechanism.",
                    ),
                )
            ],
        )
        self.assertEqual(self.ledger.goals["G1"]["failed_repairs"], 1)

    def test_unverified_suspends_count_but_preserves_history(self):
        self.check(1)
        self.program(2, "configure_transition()")
        self.check(3, repair=[0])
        event = self.check(4, verdict="unverified")
        goal = self.ledger.goals["G1"]
        self.assertEqual(goal["status"], "unknown")
        self.assertEqual(goal["failed_repairs"], 0)
        self.assertEqual(len(goal["failure_history"]), 1)
        self.assertFalse(
            OnlineMonitor(self.cfg).observe(event, self.ledger.risk(event))
        )

    def test_exhausted_mapping_cannot_authorize_diagnosis_from_raw_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = MAMConfig(trigger_policy="event", progress_parse_reports=True)
            tracker = ProgressTracker(
                "Create smooth animation.",
                cfg,
                Path(directory),
                SimpleNamespace(),
                BudgetController(cfg),
            )
            active = self.enterContext(AgentBudget(None, rounds=20))
            active.turns = 20
            for i in (1, 3):
                tracker.observe(
                    dict(
                        kind="program",
                        iters=i,
                        remaining=100,
                        code=f"change_animation({i})",
                        stdout="[exit 0]",
                    )
                )
                event = dict(
                    kind="verification",
                    iters=i + 1,
                    remaining=100,
                    verdict="wrong",
                    findings=f"Inspection {i} reports static animation.",
                )
                review = tracker.observe(event)
            self.assertFalse(review["fallback_diagnosis"])
            self.assertEqual(tracker.ledger.goals["G1"]["failed_repairs"], 0)
            self.assertEqual(
                OnlineMonitor(cfg).observe(event, review),
                "",
            )
            event = dict(
                kind="verification",
                iters=5,
                remaining=100,
                verdict="wrong",
                findings="The same state was inspected again.",
            )
            self.assertFalse(tracker.observe(event)["fallback_diagnosis"])
            self.assertEqual(len(tracker.ledger.attempts), 3)


if __name__ == "__main__":
    unittest.main()
