import tempfile
import unittest
from pathlib import Path

from mam.controller import Controller
from mam.field_evidence import FieldEvidenceChecker
from mam.smoke import FakeInstaller, FakeVM
from mam.types import MAMConfig


class FieldEvidenceTests(unittest.TestCase):
    def test_negative_field_claim_requests_targeted_evidence(self):
        review = FieldEvidenceChecker().inspect({
            "kind": "verification",
            "verdict": "pass",
            "findings": "The candidate marks receipts as not provided. No material discrepancy found.",
        })
        self.assertTrue(review["request_evidence"])
        self.assertEqual(review["signals"], ["negative_field_claim_requires_source"])
        self.assertEqual(review["fields"][0]["field"], "receipts")

    def test_non_field_negative_statement_is_ignored(self):
        review = FieldEvidenceChecker().inspect({
            "kind": "verification", "verdict": "pass",
            "findings": "No material discrepancy found.",
        })
        self.assertFalse(review["request_evidence"])

    def test_controller_does_not_override_verifier_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = MAMConfig(field_evidence_check_enabled=True)
            actor = type("Actor", (), {"max_resumes": 1, "model": "test"})()
            controller = Controller("Fill the form.", FakeVM(), actor,
                                    Path(directory), cfg)
            controller.installer = FakeInstaller(controller.installer.vm, controller.store)
            decision = controller({
                "kind": "verification", "iters": 4, "remaining": 20,
                "verdict": "pass",
                "findings": "The candidate marks receipts as not provided.",
                "doubts": "", "items": [],
            })
            self.assertEqual(decision["action"], "CONTINUE")
            self.assertEqual(decision["feedback"], "")


if __name__ == "__main__":
    unittest.main()
