from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.longhorizon_osworld.task_facts import (
    check_plan_bindings,
    confirmed_facts,
    merge_review_facts,
)


class TaskFactLedgerTests(unittest.TestCase):
    def test_confirmed_relation_is_not_replaced_by_later_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "task_facts.json"
            merge_review_facts(path, [{
                "fact_id": "F001",
                "subject": "Hey, I'm your virtual assistant.",
                "relation": "spoken_by",
                "object": "Siri",
                "basis": "The sentence is the assistant introducing itself.",
                "evidence_refs": ["task", "screenshot"],
                "confidence": "high",
            }], round_index=1)
            state = merge_review_facts(path, [{
                "fact_id": "F001",
                "subject": "Hey, I'm your virtual assistant.",
                "relation": "spoken_by",
                "object": "Steve Jobs",
                "basis": "A conflicting later interpretation.",
                "evidence_refs": ["task"],
                "confidence": "high",
            }], round_index=2)
            self.assertEqual(confirmed_facts(path)[0]["object"], "Siri")
            self.assertEqual(len(state["conflicts"]), 1)

    def test_plan_must_echo_exact_confirmed_binding(self) -> None:
        fact = {
            "fact_id": "F001",
            "subject": "Hey, I'm your virtual assistant.",
            "relation": "spoken_by",
            "object": "Siri",
        }
        good = (
            'TASK_FACT_BINDINGS=[{"fact_id":"F001","subject":"Hey, I\'m your virtual assistant.",'
            '"relation":"spoken_by","object":"Siri"}]'
        )
        bad = (
            'TASK_FACT_BINDINGS=[{"fact_id":"F001","subject":"Hey, I\'m your virtual assistant.",'
            '"relation":"spoken_by","object":"Steve Jobs"}]'
        )
        self.assertTrue(check_plan_bindings(good, [fact])[0])
        self.assertFalse(check_plan_bindings(bad, [fact])[0])
        self.assertFalse(check_plan_bindings("no binding line", [fact])[0])


if __name__ == "__main__":
    unittest.main()
