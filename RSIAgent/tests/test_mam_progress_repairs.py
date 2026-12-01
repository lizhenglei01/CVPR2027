import base64
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mam.adapters import ModelAdapter
from mam.budget import BudgetController
from core.run_budget import AgentBudget
from mam.controller import Controller
from mam.offline import look_observations
from mam.progress import ProgressLedger, ProgressTracker
from mam.types import MAMConfig
from mam.smoke import ScriptedModel


class ProgressRepairTests(unittest.TestCase):
    def real_ledger(self):
        data = json.loads((Path(__file__).parent / 'fixtures/mam/task025_progress_real.json').read_text())
        ledger = ProgressLedger(data['instruction'], MAMConfig(trigger_policy='goal'))
        for event in data['events']:
            ref = ledger.observe(event)
            if ref in data['annotations']:
                for claim in data['annotations'][ref]:
                    if claim.get('attempt'):
                        claim['attempt']['problem_binding'] = dict(
                            target_quote='Form 8843', property_quote='blank')
                ledger.update(ref, data['annotations'][ref])
        return ledger

    def test_actual_t025_reports_do_not_infer_one_problem_from_a_broad_goal(self):
        ledger = self.real_ledger()
        attempts = ledger.goals['G2']['failed_attempts']
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]['outcome_source'], 'original_verifier')
        self.assertFalse(ledger.risk(ledger.events['E33'])['goal_ids'])
        self.assertTrue(any('prior Verifier' in row['reason']
                            for row in ledger.rejections))

    def test_old_or_unverified_report_cannot_be_failed_outcome(self):
        ledger = self.real_ledger()
        attempt = ledger.goals['G2']['failed_attempts'][-1]
        claim = dict(method=attempt['method'],
                     repair=dict(ref=attempt['repair_ref'], quote=attempt['repair_quote']),
                     outcome=dict(ref='E30', quote=ledger.events['E30']['findings']))
        with self.assertRaisesRegex(ValueError, 'current failed inspection'):
            ledger._attempt(ledger.goals['G2'], claim, 'E33')
        claim['outcome'] = dict(ref='E33', quote=ledger.events['E33']['findings'])
        ledger.events['E33']['verdict'] = 'unverified'
        with self.assertRaisesRegex(ValueError, 'current failed inspection'):
            ledger._attempt(ledger.goals['G2'], claim, 'E33')

    def test_shared_budget_preserves_history_without_new_alarm(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = MAMConfig(trigger_policy='goal', progress_parse_reports=True)
            tracker = ProgressTracker('Fill the PDFs.', cfg, Path(directory),
                                      SimpleNamespace(), BudgetController(cfg))
            tracker.ledger = self.real_ledger()
            active = self.enterContext(AgentBudget(None, rounds=20))
            active.turns = 20
            tracker.observe(dict(kind='verification', iters=36, remaining=100, verdict='wrong',
                                 findings='The required checkbox is still blank.'))
            self.assertEqual(len(tracker.ledger.goals['G2']['failed_attempts']), 1)
            self.assertEqual(tracker.ledger.goals['G2']['status'], 'unsatisfied')
            self.assertFalse(tracker.last_review['goal_ids'])
            self.assertEqual(tracker.skipped[-1]['reason'], 'insufficient_budget')
            tracker.observe(dict(kind='verification', iters=37, remaining=100, verdict='unverified',
                                 findings='The completed fields cannot be inspected.'))
            self.assertEqual(tracker.ledger.goals['G2']['status'], 'unknown')
            self.assertFalse(tracker.last_review['goal_ids'])
            self.assertEqual(len(tracker.ledger.goals['G2']['failure_history']), 1)

    def test_retry_same_prefix_is_bounded_and_accounted(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = MAMConfig(trigger_policy='goal', progress_parse_reports=True)
            budget = BudgetController(cfg)
            calls = []
            def respond(system, data, role):
                budget.charge_call()
                calls.append(data)
                if len(calls) == 1:
                    raise TimeoutError('temporary relay timeout')
                return dict(annotations=[])
            tracker = ProgressTracker('Fill the PDFs.', cfg, Path(directory),
                                      SimpleNamespace(json=respond), budget)
            tracker.observe(dict(kind='verification', iters=10, remaining=100, verdict='wrong',
                                 findings='A required field remains blank.'))
            self.assertEqual(calls[0], calls[1])
            self.assertEqual((tracker.calls, tracker.errors, budget.calls), (2, 1, 2))
            self.assertTrue((Path(directory)/'progress_parsing/E1_attempt1_error.json').exists())

    def test_restore_exact_historical_attachments_not_later_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = b'\x89PNG\r\n\x1a\nexact archived attachment'
            item = dict(data=base64.b64encode(pixels).decode(),
                        sha256=hashlib.sha256(pixels).hexdigest())
            (root/'transcript.json').write_text(json.dumps(dict(messages=[
                dict(role='assistant', content='LOOK original'),
                dict(role='user', content='Attached original image', _rsiagent_images=[item]),
                dict(role='assistant', content='LOOK later'),
                dict(role='user', content='Later observation')])) )
            result = look_observations(root, root/'images')
            text, paths = result['LOOK original'][0]
            self.assertEqual(Path(paths[0]).read_bytes(), pixels)
            self.assertEqual(result['LOOK later'][0][1], [])
            item['sha256'] = 'wrong-digest'
            (root/'transcript.json').write_text(json.dumps(dict(messages=[
                dict(role='assistant', content='LOOK original'),
                dict(role='user', content='Attached original image', _rsiagent_images=[item])])) )
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                look_observations(root, root/'images')

    def test_json_fences_parse_but_invalid_response_is_preserved(self):
        adapter = ModelAdapter('unused', SimpleNamespace(), BudgetController(MAMConfig()))
        with patch.object(adapter, 'chat', return_value='```json\n{"annotations": []}\n```'):
            self.assertEqual(adapter.json('extract', {}, 'progress'), {'annotations': []})
        with patch.object(adapter, 'chat', return_value='{"annotations" []}'):
            with self.assertRaises(json.JSONDecodeError) as error:
                adapter.json('extract', {}, 'progress')
            self.assertEqual(error.exception.raw_response, '{"annotations" []}')

    def test_offline_gate_never_installs_into_vm(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = MAMConfig()
            controller = Controller('Repair the saved animation.', None,
                SimpleNamespace(max_resumes=1), directory, cfg, model=SimpleNamespace(),
                offline_validation_only=True)
            model = ScriptedModel(controller.budget)
            controller.model = model
            controller.memory.model = model
            controller.evidence = SimpleNamespace(anchor=lambda quotes, events: ['real_anchor'])
            controller.installer = SimpleNamespace(install=lambda *args: self.fail('No VM install offline'))
            for i in (1, 3, 5):
                if i > 1:
                    controller(dict(kind='program', iters=i-1, remaining=100,
                                    code=f'repair_method_{i}()', stdout='repair attempted',
                                    exit_code=0))
                controller(dict(kind='verification', iters=i, remaining=100,
                    verdict='wrong', findings='A verified reusable procedure is missing.'))
            kinds = [json.loads(line)['kind'] for line in
                     (Path(directory)/'events.jsonl').read_text().splitlines()]
            self.assertIn('offline_candidate_validated', kinds)
            self.assertNotIn('local_gate_passed_and_loaded', kinds)
            self.assertFalse(controller.store.active()['memory'])


if __name__ == '__main__':
    unittest.main()
