"""Repeated Verifier uncertainty never grants MAM task-review authority."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from mam.controller import Controller
from mam.types import MAMConfig


class UnknownIdentityTests(unittest.TestCase):
    def controller(self, root, model):
        return Controller('Send each requested file.', None,
                          SimpleNamespace(max_resumes=1, model='unused'), Path(root),
                          MAMConfig(evidence_aware_verifier=True,
                                    evolution_enabled=False), model=model)

    def unknown(self, controller, step, target, prop):
        return controller({
            'kind': 'verification', 'iters': step, 'remaining': 100,
            'verdict': 'unverified', 'findings': 'Association remains unverified.',
            'requirement_evidence': {'requirements': [{
                'status': 'UNKNOWN',
                'instruction_quote': 'Send each requested file.',
                'target': target, 'property': prop, 'evidence': [],
                'reason': 'No direct association evidence.',
                'next_check': 'Check the source record.',
            }]},
        })

    def test_repeated_unknown_does_not_force_retry_or_stop(self):
        model = Mock()
        with tempfile.TemporaryDirectory() as root:
            controller = self.controller(root, model)
            targets = [
                "Sofia's product_strategy_slide.docx attachment",
                "Sofia's product_strategy_slide.docx",
                "Sofia's delivered product_strategy_slide.docx on thread abc",
            ]
            properties = [
                "Product strategy slide used in the review referred to as last quarter's",
                "Slide used in the review Sofia calls last quarter's",
                "The slide used in the review referred to as last quarter's",
            ]
            decisions = []
            for index, (target, prop) in enumerate(zip(targets, properties), 1):
                if index > 1:
                    controller({'kind': 'program', 'iters': index * 2 - 1,
                                'remaining': 100, 'code': f'inspect_{index}()',
                                'stdout': f'new inspection {index}', 'exit_code': 0})
                decisions.append(self.unknown(controller, index * 2, target, prop))
            self.assertEqual([row['action'] for row in decisions],
                             ['CONTINUE', 'CONTINUE', 'CONTINUE'])
            self.assertTrue(all(not row['feedback'] for row in decisions))
            model.json.assert_not_called()

    def test_different_property_of_same_document_gets_own_checks(self):
        model = Mock()
        with tempfile.TemporaryDirectory() as root:
            controller = self.controller(root, model)
            first = self.unknown(controller, 2, 'report.docx', 'effective bold')
            second = self.unknown(controller, 4, 'report.docx', 'effective italic')
            self.assertEqual([first['action'], second['action']], ['CONTINUE', 'CONTINUE'])
            model.json.assert_not_called()

    def test_original_requirement_evidence_is_in_replay_event(self):
        with tempfile.TemporaryDirectory() as root:
            controller = self.controller(root, Mock())
            self.unknown(controller, 2, 'report.docx', 'effective bold')
            rows = [json.loads(line) for line in
                    (Path(root) / 'events.jsonl').read_text().splitlines()]
            observation = next(row for row in rows
                               if row.get('kind') == 'observation'
                               and row.get('event', {}).get('kind') == 'verification')
            self.assertEqual(observation['event']['requirement_evidence']
                             ['requirements'][0]['target'], 'report.docx')


if __name__ == '__main__':
    unittest.main()
