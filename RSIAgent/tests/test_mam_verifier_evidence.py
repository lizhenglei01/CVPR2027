"""Report evidence integrity, same-loop feedback, and default-off isolation."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from config.settings import Config
from core.loop import LoopResult, run_with_resume
from core.trace import ArtifactSink
from core.verifier import Findings, carry_findings, verify_independent
from mam.controller import Controller
from mam.offline import artifact_events
from mam.runtime import run_online
from mam.smoke import FakeVM
from mam.types import MAMConfig
from mam.verifier_policy import (MARKER, REPORT_CONTRACT, aligned_findings,
                                 assess_report, current_observations)


TASK = 'Set the title in bold.'
OBSERVATION = 'Title effective bold=true'


def report(status='SATISFIED', quote=OBSERVATION, **updates):
    row = dict(instruction_quote=TASK, target='title paragraph', property='effective bold',
               method='Resolve applied paragraph/run style and direct overrides',
               status=status, reason='Observed effective property of the requested target',
               evidence=[{'quote': quote}], next_check='')
    row.update(updates)
    return 'VERDICT: PASS\n' + MARKER + '\n' + json.dumps(
        dict(requirements=[row], uncovered_requirements=[]))


def observations():
    return [{'role': 'user', 'content': TASK},
            {'role': 'assistant', 'content': json.dumps({'probes': ['read target']})},
            {'role': 'user', 'content': OBSERVATION}]


class VerifierEvidenceTests(unittest.TestCase):
    def test_fresh_target_evidence_accepts_without_another_model(self):
        result = assess_report(TASK, 'pass', report(), [OBSERVATION])
        self.assertEqual(result['verdict'], 'pass')
        self.assertFalse(result['semantic_correctness_verified_by_code'])
        self.assertFalse(result['coverage_verified'])

    def test_missing_json_preserves_verifier_pass_and_raw_report(self):
        result = assess_report(TASK, 'pass', 'Report says done', [OBSERVATION])
        self.assertEqual(result['verdict'], 'pass')
        self.assertEqual(result['raw_report'], 'Report says done')
        self.assertTrue(result['validation_errors'])

    def test_structured_unknown_cannot_override_terminal_verdict(self):
        witness = 'styles.xml contains one unused bold style'
        result = assess_report(TASK, 'pass', report(
            status='UNKNOWN', quote=witness,
            reason='Global style existence does not establish applied title formatting',
            next_check='Resolve the title runs and their effective styles'), [witness])
        self.assertEqual(result['verdict'], 'pass')
        self.assertFalse(result['validation_errors'])

    def test_structured_violation_cannot_override_terminal_verdict(self):
        witness = 'Title effective bold=false'
        result = assess_report(TASK, 'pass', report(status='VIOLATED', quote=witness), [witness])
        self.assertEqual(result['verdict'], 'pass')

    def test_missing_quote_cannot_override_verifier_wrong(self):
        result = assess_report(TASK, 'wrong', report(status='VIOLATED'), [])
        self.assertEqual(result['verdict'], 'wrong')
        self.assertEqual(result['requirements'][0]['status'], 'VIOLATED')
        self.assertTrue(result['validation_errors'])

    def test_invented_requirement_is_logged_without_rejudging(self):
        result = assess_report(TASK, 'pass', report(instruction_quote='Use a red font'), [OBSERVATION])
        self.assertEqual(result['verdict'], 'pass')

    def test_bad_bindings_do_not_rewrite_requirement_status(self):
        payload = json.loads(report().split(MARKER)[1])
        payload['requirements'].append(dict(payload['requirements'][0],
                                           evidence=[{'quote': 'not observed anywhere'}]))
        result = assess_report(TASK, 'pass', MARKER + json.dumps(payload), [OBSERVATION])
        self.assertEqual([r['status'] for r in result['requirements']], ['SATISFIED', 'SATISFIED'])

    def test_empty_inventory_does_not_override_verifier_pass(self):
        for payload in ({'requirements': [], 'uncovered_requirements': []},
                        {'requirements': json.loads(report().split(MARKER)[1])['requirements'],
                         'uncovered_requirements': [TASK]}):
            self.assertEqual(assess_report(TASK, 'pass', MARKER + json.dumps(payload),
                                          [OBSERVATION])['verdict'], 'pass')

    def test_original_nonpass_cannot_be_upgraded(self):
        self.assertEqual(assess_report(TASK, 'unverified', report(), [OBSERVATION])['verdict'],
                         'unverified')

    def test_opening_and_report_echo_are_not_tool_evidence(self):
        history = [{'role': 'user', 'content': OBSERVATION},
                   {'role': 'assistant', 'content': json.dumps(
                       {'program': {'lang': 'verifier-report', 'code': report()}})},
                   {'role': 'user', 'content': OBSERVATION}]
        self.assertEqual(current_observations(history), [])

    def test_malformed_json_does_not_override_verifier_pass(self):
        for payload in ('null', '[]', '{"requirements":[],"uncovered_requirements":123}',
                        '{"requirements":['):
            result = assess_report(TASK, 'pass', MARKER + payload, [OBSERVATION])
            self.assertEqual(result['verdict'], 'pass')

    def test_baseline_call_contract_and_return_are_unchanged(self):
        cfg, sink, session = Config(), Mock(), []
        returned = ('pass', Findings('Original report'))
        with patch('core.verifier._verify_independent', return_value=returned) as original:
            actual = verify_independent(TASK, object(), cfg, sink, 4, session=session,
                                        context='original context')
        self.assertIs(actual, returned)
        self.assertIs(original.call_args.args[2], cfg)
        self.assertIs(original.call_args.args[3], sink)
        self.assertEqual(original.call_args.kwargs['context'], 'original context')
        self.assertFalse(cfg.verifier_requirement_evidence)

    def test_online_report_does_not_run_citation_validation(self):
        cfg = Config(verifier_requirement_evidence=True)
        session = observations()
        with patch('core.verifier._verify_independent', return_value=('pass', report())), \
                patch('mam.verifier_policy.assess_report', side_effect=AssertionError('Online citation audit')):
            verdict, findings = verify_independent(TASK, object(), cfg, session=session)
        self.assertEqual(verdict, 'pass')
        self.assertNotIn('validation_errors', findings.requirement_evidence)

    def test_same_verifier_returns_and_saves_structured_items(self):
        cfg = Config(verifier_requirement_evidence=True)
        with tempfile.TemporaryDirectory() as directory:
            sink = ArtifactSink(directory)
            def investigate(instruction, vm, config, proxy, turn_no, **kwargs):
                self.assertIn(REPORT_CONTRACT, kwargs['context'])
                kwargs['session'].extend(observations())
                raw = Findings(report())
                raw.items = (('Verifier item', 'met', 'Verifier evidence'),)
                raw.doubts = 'Verifier note'
                proxy.save_verify2(turn_no, 'pass', raw, kwargs['session'])
                return 'pass', raw
            with patch('core.verifier._verify_independent', investigate):
                verdict, findings = verify_independent(TASK, object(), cfg, sink, 4)
            saved = json.loads((Path(directory) / 'iter_04/verify2.json').read_text())
            self.assertEqual(verdict, 'pass')
            self.assertEqual(saved['requirement_evidence']['verdict'], verdict)
            self.assertEqual(findings.items, (('Verifier item', 'met', 'Verifier evidence'),))
            self.assertEqual(findings.doubts, 'Verifier note')
            self.assertEqual(str(findings), report())
            self.assertEqual(carry_findings('rewritten', findings).requirement_evidence,
                             findings.requirement_evidence)

    def test_offline_replay_preserves_requirement_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            iteration = run / 'iter_01'
            iteration.mkdir()
            (iteration / 'verify2.json').write_text(json.dumps({
                'verdict': 'unverified', 'findings': 'Target not checked',
                'doubts': 'Need target evidence', 'items': [],
                'requirement_evidence': {
                    'verdict': 'unverified',
                    'requirements': [{'status': 'UNKNOWN', 'target': 'title'}],
                },
            }))
            events = artifact_events(run)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]['requirement_evidence']['verdict'], 'unverified')
            self.assertEqual(events[0]['requirement_evidence']['requirements'][0]['target'],
                             'title')

    def test_runtime_enables_only_a_mam_configuration_copy(self):
        original = Config(independent_verify=True, practice_mode=False)
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'mam.json'
            config.write_text(json.dumps({'evidence_aware_verifier': True}))
            controller = Mock()
            controller.finish.return_value = {}
            with patch('mam.runtime.Controller', return_value=controller), \
                    patch('core.loop.run_with_resume', return_value=(SimpleNamespace(), [])) as loop:
                run_online(TASK, FakeVM(), original, ArtifactSink(directory), str(config))
            used = loop.call_args.args[2]
            self.assertIsNot(used, original)
            self.assertTrue(used.verifier_requirement_evidence)
            self.assertTrue(used.verifier_unverified_evidence)
            self.assertFalse(original.verifier_requirement_evidence)

    def test_unknown_never_forces_retry_stop_or_evolution(self):
        for policy in ('legacy', 'goal', 'event'):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as directory:
                model = Mock()
                controller = Controller(TASK, FakeVM(), Config(), Path(directory),
                                        MAMConfig(evidence_aware_verifier=True,
                                                  trigger_policy=policy), model=model)
                for step in range(1, 8):
                    # Missing notes, changing notes, repeated notes and low remaining
                    # budget must not grant MAM a second task-verdict authority.
                    event = dict(kind='verification', iters=step, remaining=1,
                                 verdict='unverified', findings='Verifier cannot confirm')
                    if step > 1:
                        event['requirement_evidence'] = {'requirements': [{
                            'status': 'UNKNOWN', 'target': 'title', 'property': 'bold'}]}
                    self.assertEqual(controller(event),
                                     dict(action='CONTINUE', reason='', feedback=''))
                model.json.assert_not_called()
                self.assertIsNone(controller.store.active()['skill'])
                records = (Path(directory) / 'events.jsonl').read_text()
                self.assertNotIn('verifier_evidence_budget_decision', records)
                self.assertNotIn('unknown_recheck_review', records)

    def test_first_anchored_violation_enters_root_cause_without_forcing_evolution(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Mock()
            model.json.return_value = {
                'layer': 'none', 'confidence': 0.95,
                'reason': 'The target property is directly wrong; ordinary repair is enough.',
                'evidence': ['Title effective bold=false'],
                'prediction': 'The title will be bold after direct repair.',
                'actor_feedback': 'Apply bold to the title paragraph and recheck it.',
            }
            controller = Controller(TASK, FakeVM(), Config(), Path(directory),
                                    MAMConfig(evidence_aware_verifier=True), model=model)
            alignment = {
                'verdict': 'wrong',
                'requirements': [{
                    'instruction_quote': TASK,
                    'target': 'title paragraph',
                    'property': 'effective bold',
                    'method': 'Inspect applied run style',
                    'status': 'VIOLATED',
                    'reason': 'Observed effective bold=false on the target.',
                    'evidence': [{'quote': 'Title effective bold=false'}],
                    'next_check': 'Apply bold and inspect the target again.',
                }],
            }
            event = {
                'kind': 'verification', 'iters': 4, 'remaining': 100,
                'verdict': 'wrong', 'findings': 'Title effective bold=false',
                'items': [], 'requirement_evidence': alignment,
            }
            decision = controller(event)
            self.assertEqual(decision['action'], 'RETRY')
            self.assertEqual(decision['reason'], 'requirement_violated')
            self.assertIn('VIOLATED REQUIREMENT 1:', decision['feedback'])
            self.assertIn('Direct evidence:', decision['feedback'])
            self.assertIn('Apply bold', decision['feedback'])
            self.assertEqual(model.json.call_count, 1)
            controller({'kind': 'program', 'iters': 8, 'remaining': 96,
                         'code': "print('repair')", 'stdout': 'repair attempted',
                         'exit_code': 0})
            decision = controller({**event, 'iters': 9, 'remaining': 91})
            self.assertEqual(decision['action'], 'RETRY')
            self.assertEqual(model.json.call_count, 2)
            controller({'kind': 'program', 'iters': 10, 'remaining': 90,
                         'code': "print('different repair')", 'stdout': 'repair attempted',
                         'exit_code': 0})
            decision = controller({**event, 'iters': 11, 'remaining': 89})
            self.assertEqual(decision['action'], 'RETRY')
            self.assertEqual(model.json.call_count, 3)
            self.assertEqual(controller.budget.evolutions, 0)
            payload = model.json.call_args.args[1]
            self.assertEqual(payload['requirement_evidence'], alignment)
            rows = [json.loads(line) for line in
                    (Path(directory) / 'events.jsonl').read_text().splitlines()]
            self.assertTrue(any(row['kind'] == 'root_cause_diagnosed' and
                                row['trigger'] == 'requirement_violated' for row in rows))

    def test_goal_policy_analyzes_unmapped_wrong_without_counting_failed_skill(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Mock()
            model.json.return_value = dict(layer='none', confidence=0.95,
                reason='An ordinary formatting omission.', evidence=[],
                prediction='Inspect effective bold.', actor_feedback='Repair the title.')
            controller = Controller(TASK, FakeVM(), Config(), Path(directory),
                                    MAMConfig(evidence_aware_verifier=True,
                                              trigger_policy='goal',
                                              progress_parse_reports=False), model=model)
            alignment = {'requirements': [{
                'instruction_quote': TASK, 'target': 'title paragraph',
                'property': 'effective bold', 'status': 'VIOLATED',
                'reason': 'Title effective bold=false',
                'evidence': [{'quote': 'Title effective bold=false'}],
            }]}
            for step, code in ((4, None), (9, 'repair_one()'), (14, 'repair_two()')):
                if code:
                    controller(dict(kind='program', iters=step-1, remaining=50,
                                    code=code, stdout='done', exit_code=0))
                decision = controller(dict(kind='verification', iters=step,
                                           remaining=50, verdict='wrong',
                                           findings='Title effective bold=false',
                                           requirement_evidence=alignment))
                self.assertEqual(decision['action'], 'RETRY')
            self.assertEqual(model.json.call_count, 3)
            self.assertEqual(controller.budget.evolutions, 0)
            self.assertEqual(controller.progress.ledger.goals['G1']['failed_attempts'], [])
            self.assertIsNone(controller.store.active()['skill'])

    def test_repeated_wrong_look_and_failed_or_same_program_are_not_two_repairs(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Mock()
            model.json.return_value = dict(layer='none', confidence=0.95,
                reason='An ordinary formatting omission.', evidence=[],
                prediction='Inspect effective bold.', actor_feedback='Repair the title.')
            controller = Controller(TASK, FakeVM(), Config(), Path(directory),
                                    MAMConfig(evidence_aware_verifier=True), model=model)
            alignment = {'requirements': [{
                'instruction_quote': TASK, 'target': 'title paragraph',
                'property': 'effective bold', 'status': 'VIOLATED',
                'reason': 'Title effective bold=false',
                'evidence': [{'quote': 'Title effective bold=false'}],
            }]}
            def wrong(step):
                return controller(dict(kind='verification', iters=step,
                                       remaining=50, verdict='wrong',
                                       findings='Title effective bold=false',
                                       requirement_evidence=alignment))
            wrong(4)
            controller(dict(kind='look', iters=5, remaining=50,
                            observation='Title effective bold=false'))
            wrong(6)
            controller(dict(kind='program', iters=7, remaining=50,
                            code='repair()', stdout='[exit 1]', exit_code=1))
            wrong(8)
            controller(dict(kind='program', iters=9, remaining=50,
                            code='repair()', stdout='[exit 0]', exit_code=0))
            wrong(10)
            controller(dict(kind='program', iters=11, remaining=50,
                            code='repair( )', stdout='[exit 0]', exit_code=0))
            self.assertEqual(wrong(12)['action'], 'RETRY')
            self.assertEqual(model.json.call_count, 4)
            self.assertEqual(controller.budget.evolutions, 0)
            self.assertEqual(list(controller.violation_counts.values()), [1])

    def test_unverified_is_not_accepted_by_the_legacy_late_budget_rule(self):
        cfg = Config(model='test', max_iters=10, max_resumes=0, history_keep_pairs=0,
                     independent_verify=True, verifier_requirement_evidence=True,
                     unverified_accept=1, max_consec_done=2, wall_clock_secs=3600,
                     split_done_gate=False, done_witness_gates=False, strict_one_action=False)
        reply = json.dumps({'done': {'checks': [{'desc': 'Title bold', 'probe': 'echo PASS'}]}})
        with tempfile.TemporaryDirectory() as directory, \
                patch('core.loop.chat', return_value=reply), \
                patch('core.loop.verify_independent', return_value=('unverified', 'Missing target evidence')):
            result, _ = run_with_resume(TASK, FakeVM(), cfg, ArtifactSink(directory))
        self.assertNotEqual(result.status, 'done')

    def test_verifier_unknown_feedback_reaches_actor_without_mam_recheck(self):
        cfg = Config(model='test', max_iters=30, max_resumes=0, history_keep_pairs=0,
                     independent_verify=True, verifier_requirement_evidence=True,
                     verifier_unverified_evidence=True, verifier_continuity=True,
                     unverified_accept=1, max_consec_done=2, wall_clock_secs=3600,
                     split_done_gate=False, done_witness_gates=False,
                     strict_one_action=False)
        alignment = {
            'verdict': 'unverified',
            'requirements': [{
                'instruction_quote': TASK,
                'target': 'title paragraph',
                'property': 'effective bold',
                'reason': 'The saved report did not inspect the target run formatting.',
                'next_check': 'Resolve the target text and inspect its effective run style.',
                'status': 'UNKNOWN',
                'evidence': [],
            }],
        }
        findings = Findings('Target evidence is missing')
        findings.requirement_evidence = alignment
        actor_requests = []
        replies = iter([
            json.dumps({'program': {'lang': 'python', 'code': "print('inspect target')"}}),
            json.dumps({'done': {'checks': [{'desc': 'Title bold rechecked',
                                              'probe': 'test -e /tmp/title && echo PASS'}]}}),
            json.dumps({'done': {'checks': [{'desc': 'Title bold final',
                                              'probe': 'test -e /tmp/title && echo PASS'}]}}),
        ])

        def actor(_model, _system, user, **_kwargs):
            actor_requests.append(user)
            return next(replies)

        with tempfile.TemporaryDirectory() as directory, \
                patch('core.loop.chat', side_effect=actor), \
                patch('core.loop.verify_independent',
                      side_effect=[('unverified', findings), ('pass', Findings('Confirmed'))]):
            controller = Controller(TASK, FakeVM(), cfg, Path(directory) / 'mam',
                                    MAMConfig(evidence_aware_verifier=True), model=Mock())
            result, _ = run_with_resume(TASK, FakeVM(), cfg, ArtifactSink(directory),
                                        event_handler=controller)

        self.assertEqual(result.status, 'done')
        self.assertTrue(any('Target evidence is missing' in request for request in actor_requests))
        self.assertFalse(any('MAM targeted evidence review' in request for request in actor_requests))
        self.assertEqual(controller.budget.evolutions, 0)
        self.assertEqual(controller.model.json.call_count, 0)

    def test_violation_feedback_reaches_same_actor_before_evolution(self):
        cfg = Config(model='test', max_iters=30, max_resumes=0, history_keep_pairs=0,
                     independent_verify=True, verifier_requirement_evidence=True,
                     verifier_unverified_evidence=True, verifier_continuity=True,
                     unverified_accept=1, max_consec_done=2, wall_clock_secs=3600,
                     split_done_gate=False, done_witness_gates=False,
                     strict_one_action=False)
        alignment = {
            'verdict': 'wrong',
            'requirements': [{
                'instruction_quote': TASK,
                'target': 'title paragraph',
                'property': 'effective bold',
                'reason': 'The target paragraph is visibly not bold.',
                'next_check': 'Apply bold to the target paragraph and inspect it again.',
                'status': 'VIOLATED',
                'evidence': [{'quote': 'Title effective bold=false'}],
            }],
        }
        findings = Findings('Title effective bold=false')
        findings.requirement_evidence = alignment
        actor_requests = []
        replies = iter([
            json.dumps({'program': {'lang': 'python', 'code': "print('inspect target')"}}),
            json.dumps({'done': {'checks': [{'desc': 'Title bold first check',
                                              'probe': 'test -e /tmp/title && echo PASS'}]}}),
            json.dumps({'program': {'lang': 'python', 'code': "print('repair target')"}}),
            json.dumps({'done': {'checks': [{'desc': 'Title bold repair',
                                              'probe': 'test -e /tmp/title && echo PASS'}]}}),
            json.dumps({'program': {'lang': 'python', 'code': "print('final target check')"}}),
            json.dumps({'done': {'checks': [{'desc': 'Title bold final',
                                              'probe': 'test -e /tmp/title && echo PASS'}]}}),
        ])

        def actor(_model, _system, user, **_kwargs):
            actor_requests.append(user)
            return next(replies)

        model = Mock()
        model.json.return_value = {
            'layer': 'none', 'confidence': 0.95,
            'reason': 'The target is directly wrong; ordinary repair is sufficient.',
            'evidence': ['Title effective bold=false'],
            'prediction': 'The target will be bold after direct repair.',
            'actor_feedback': 'Apply bold to the title paragraph and recheck it.',
        }
        with tempfile.TemporaryDirectory() as directory, \
                patch('core.loop.chat', side_effect=actor), \
                patch('core.loop.verify_independent',
                      side_effect=[('wrong', findings), ('wrong', findings),
                                    ('pass', Findings('Confirmed'))]):
            controller = Controller(TASK, FakeVM(), cfg, Path(directory) / 'mam',
                                    MAMConfig(evidence_aware_verifier=True), model=model)
            run_with_resume(TASK, FakeVM(), cfg, ArtifactSink(directory),
                            event_handler=controller)

        detailed = next((request for request in actor_requests
                         if 'The Verifier reported a requirement violation.'
                         in request), None)
        self.assertIsNotNone(detailed)
        self.assertIn('Observed contradiction: The target paragraph is visibly not bold.',
                      detailed)
        self.assertTrue(any('Apply bold to the target paragraph and inspect it again.' in request
                            for request in actor_requests))
        self.assertEqual(model.json.call_count, 2)
        self.assertEqual(controller.budget.evolutions, 0)


if __name__ == '__main__':
    unittest.main()
