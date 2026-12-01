#!/usr/bin/env python3
"""Small dependency-light smoke tests for the task-agnostic Progress Gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from progress_gate_v1 import EXECUTE, OBSERVE, RECOVER, ProgressGateV1


def row(step: int, response: str, action: str = "computer(action='screenshot')") -> dict:
    return {"step_num": step, "response": response, "action": action, "info": {}}


class ProgressGateSmokeTest(unittest.TestCase):
    def test_insufficient_information_stays_observe(self) -> None:
        gate = ProgressGateV1(tempfile.mkdtemp())
        decision = gate.update(row(1, "I need to inspect the current screen."))
        self.assertEqual(decision.state, OBSERVE)

    def test_covered_plan_moves_to_execute(self) -> None:
        gate = ProgressGateV1(tempfile.mkdtemp())
        texts = [
            "The task goal is to update the target document.",
            "The requirements specify the required format and constraints.",
            "The data facts and target values are confirmed.",
            "The target state is a table in the document.",
            "I will now enter the values into the target table.",
            "I will inspect the target table before editing.",
            "The current screen shows the same target table.",
            "The current screen shows the same target table.",
        ]
        decisions = [gate.update(row(i + 1, text)) for i, text in enumerate(texts)]
        self.assertIn(EXECUTE, [decision.state for decision in decisions])

    def test_failed_mutation_enters_recovery(self) -> None:
        gate = ProgressGateV1(tempfile.mkdtemp())
        for i, text in enumerate([
            "The goal is to update the document.",
            "The requirements and facts are confirmed.",
            "The target state is a table; I will enter the values.",
            "The target table remains visible.",
        ], 1):
            gate.update(row(i, text))
        decision = gate.update(row(5, "The input failed with a server error.", "computer(action='type', text='x')"))
        self.assertEqual(decision.state, RECOVER)


if __name__ == "__main__":
    unittest.main()
