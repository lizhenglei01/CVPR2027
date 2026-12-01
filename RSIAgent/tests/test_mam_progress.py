"""Goal-specific accounting, evidence independence and opt-in isolation."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from mam.budget import BudgetController
from mam.controller import Controller
from mam.monitor import OnlineMonitor
from mam.progress import ProgressLedger, ProgressTracker, requirement_goals
from mam.types import MAMConfig
from core.run_budget import AgentBudget
from mam.smoke import FakeInstaller, FakeVM, ScriptedModel
from mam.replay import CachedExtractor, replay_case
import json


INSTRUCTION = 'Create a smooth animation. Save the presentation.'


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.cfg = MAMConfig(trigger_policy='goal', progress_parse_reports=False)
        self.ledger = ProgressLedger(INSTRUCTION, self.cfg)

    def report(self, step, status='unsatisfied', verdict='wrong', attempt=None,
               goal_id='G1', quote=None):
        quote = quote or f'Inspection at step {step} confirms abrupt static poses.'
        event = dict(kind='verification', iters=step, remaining=100,
                     verdict=verdict, findings=quote)
        ref = self.ledger.observe(event)
        claim = dict(goal_id=goal_id, instruction_quote=self.ledger.goals[goal_id]['requirement'],
                     status=status, category='task', report_quote=quote)
        if attempt:
            claim['attempt'] = dict(attempt, problem_binding=dict(
                target_quote='poses', property_quote='static'))
        self.ledger.update(ref, [claim])
        return event

    def attempt(self, step, code, observed, method, prior=None):
        repair = self.ledger.observe(dict(kind='program', iters=step, code=code,
                                          stdout='completed [exit 0]', infra_fail=False))
        outcome = self.ledger.observe(dict(kind='look', iters=step+1, observation=observed))
        value = dict(method=method, repair=dict(ref=repair, quote=code),
                     outcome=dict(ref=outcome, quote=observed))
        if prior:
            value['distinct_from_previous'] = dict(
                prior_repair=prior['repair'], reason='The new method replaces transition '
                'metadata with timeline animation rather than changing parameters.')
        return value

    def stagnation(self):
        self.report(10)
        first = self.attempt(11, 'configure_transition()', 'Playback shows pose A then pose B.',
                             'configure transition metadata')
        self.report(14, attempt=first)
        second = self.attempt(15, 'configure_timeline()', 'Playback now shows pose C then pose D.',
                              'configure timeline animation', first)
        event = self.report(18, attempt=second)
        return event

    def test_goals_are_exact_requirement_spans_not_inferred_methods(self):
        goals = requirement_goals(INSTRUCTION)
        self.assertEqual([g['instruction_quote'] for g in goals.values()],
                         ['Create a smooth animation.', 'Save the presentation.'])
        self.assertTrue(all(g['instruction_quote'] in INSTRUCTION and not g['inferred']
                            for g in goals.values()))
        path_requirement = 'Save the video (i.e. /home/user/Desktop/video.mp4). Keep resolution.'
        self.assertEqual(len(requirement_goals(path_requirement)), 2)
        ref = self.ledger.observe(dict(kind='verification', iters=1, verdict='wrong',
                                       findings='Install a special plugin before proceeding.'))
        result = self.ledger.update(ref, [dict(goal_id='G1', instruction_quote='Install a plugin',
            status='unsatisfied', report_quote='Install a special plugin before proceeding.')])
        self.assertTrue(result['rejected'])
        self.assertEqual(self.ledger.goals['G1']['status'], 'unknown')

    def test_default_online_config_requires_goal_bound_diagnosis(self):
        config = MAMConfig.load(Path(__file__).resolve().parents[1] /
                                'config/osworld/mam.online.json')
        self.assertEqual(config.trigger_policy, 'goal')
        self.assertTrue(config.progress_parse_reports)
        self.assertTrue(config.evidence_aware_verifier)
        self.assertEqual(config.max_unknown_rechecks, 2)

    def test_distinct_repairs_with_new_outcomes_trigger_same_goal_only(self):
        event = self.stagnation()
        review = self.ledger.risk(event)
        self.assertEqual(review['goal_ids'], ['G1'])
        self.assertEqual(OnlineMonitor(self.cfg).observe(event, review),
                         'goal_specific_semantic_stagnation')
        self.assertEqual(self.ledger.goals['G2']['status'], 'unknown')

    def test_two_failed_reports_without_repair_evidence_do_not_trigger(self):
        self.report(10)
        event = self.report(20)
        self.assertFalse(self.ledger.risk(event)['goal_ids'])
        self.assertTrue(self.ledger.last['rejected'])

    def test_unknown_and_environment_are_not_skill_failure(self):
        self.stagnation()
        event = self.report(20, verdict='unverified')
        self.assertEqual(self.ledger.goals['G1']['status'], 'unknown')
        self.assertFalse(self.ledger.goals['G1']['failed_attempts'])
        self.assertFalse(self.ledger.risk(event)['goal_ids'])
        ref = self.ledger.observe(dict(kind='verification', iters=22, verdict='wrong',
                                       findings='The reference video cannot load because the network is down.'))
        self.ledger.update(ref, [dict(goal_id='G1', instruction_quote='Create a smooth animation.',
            status='unsatisfied', category='environment',
            report_quote='The reference video cannot load because the network is down.')])
        self.assertEqual(self.ledger.goals['G1']['status'], 'unknown')
        self.assertEqual(self.ledger.last['environment'], ['G1'])

    def test_reused_observation_and_cosmetic_code_change_do_not_count(self):
        self.report(10)
        first = self.attempt(11, 'configure_transition()', 'Playback shows pose A then pose B.',
                             'configure transition metadata')
        self.report(14, attempt=first)
        repeated = self.attempt(15, 'configure_transition( )', 'Playback shows different static poses.',
                                'rename the same transition procedure', first)
        self.report(18, attempt=repeated)
        self.assertEqual(len(self.ledger.goals['G1']['failed_attempts']), 1)
        reused = self.attempt(19, 'configure_timeline()', 'Playback shows pose A then pose B.',
                             'configure timeline animation', first)
        event = self.report(22, attempt=reused)
        self.assertFalse(self.ledger.risk(event)['goal_ids'])

    def test_same_screenshot_cannot_be_reused_as_independent_outcome(self):
        self.report(10)
        first = self.attempt(11, 'configure_transition()', 'Playback shows pose A then pose B.',
                             'configure transition metadata')
        self.ledger.events[first['outcome']['ref']]['image_paths'] = ['/a/framehash.png']
        self.report(14, attempt=first)
        second = self.attempt(15, 'configure_timeline()', 'The same screenshot has different commentary.',
                              'configure timeline animation', first)
        self.ledger.events[second['outcome']['ref']]['image_paths'] = ['/b/framehash.png']
        event = self.report(18, attempt=second)
        self.assertFalse(self.ledger.risk(event)['goal_ids'])

    def test_future_or_pre_repair_evidence_is_rejected(self):
        self.report(10)
        old = self.ledger.observe(dict(kind='look', iters=11, observation='Old playback is static.'))
        repair = self.ledger.observe(dict(kind='program', iters=12, code='configure_timeline()'))
        event = self.report(14, attempt=dict(method='configure timeline animation',
            repair=dict(ref=repair, quote='configure_timeline()'),
            outcome=dict(ref=old, quote='Old playback is static.')))
        self.assertFalse(self.ledger.risk(event)['goal_ids'])
        self.assertTrue(self.ledger.last['rejected'])
        ref = self.ledger.observe(dict(kind='verification', iters=16, verdict='wrong', findings='Still static.'))
        future = self.ledger.observe(dict(kind='program', iters=17, code='future_action()'))
        with self.assertRaises(ValueError):
            self.ledger._anchor(dict(ref=future, quote='future_action()'), ('code',), ref)

    def test_goal_failures_do_not_mix_and_pass_resets(self):
        self.report(10)
        self.report(12, goal_id='G2')
        self.assertFalse(self.ledger.goals['G1']['failed_attempts'])
        self.stagnation()
        event = self.report(25, status='satisfied', verdict='pass', quote='Observed continuous animation.')
        self.assertFalse(self.ledger.risk(event)['goal_ids'])
        self.assertEqual(self.ledger.goals['G1']['last_confirmed_progress'], 25)

    def test_suppression_needs_cooldown_and_new_attempt(self):
        event = self.stagnation()
        self.ledger.mark_diagnosed(['G1'], event['iters'])
        self.assertEqual(self.ledger.risk(event)['suppressed_goal_ids'], ['G1'])
        self.assertFalse(self.ledger.risk(dict(kind='verification', iters=100))['goal_ids'])

    def test_goal_policy_distinguishes_wrong_from_unverified(self):
        monitor = OnlineMonitor(self.cfg)
        for verdict in ['wrong', 'unverified', 'wrong']:
            self.assertFalse(monitor.observe(dict(kind='verification', verdict=verdict)))
        legacy = OnlineMonitor(MAMConfig())
        self.assertFalse(legacy.observe(dict(kind='verification', verdict='wrong')))
        self.assertFalse(legacy.observe(dict(kind='verification', verdict='unverified')))
        self.assertFalse(legacy.observe(dict(kind='verification', verdict='wrong')))
        self.assertFalse(legacy.observe(dict(kind='verification', verdict='wrong')))
        legacy.observe(dict(kind='program', code='repair_one()', stdout='done', exit_code=0))
        self.assertFalse(legacy.observe(dict(kind='verification', verdict='wrong')))
        legacy.observe(dict(kind='program', code='repair_two()', stdout='done', exit_code=0))
        self.assertEqual(legacy.observe(dict(kind='verification', verdict='wrong')),
                         'repeated_verification_failure')

    def test_no_per_program_parser_calls_and_raw_report_survives_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = SimpleNamespace(json=lambda *a: (_ for _ in ()).throw(ValueError('bad format')))
            config = MAMConfig(trigger_policy='goal', progress_parse_reports=True)
            tracker = ProgressTracker(INSTRUCTION, config, root, model, BudgetController(config))
            tracker.observe(dict(kind='program', iters=1, remaining=100, code='repair()', stdout='okay'))
            self.assertEqual(tracker.calls, 0)
            tracker.observe(dict(kind='verification', iters=2, remaining=100, verdict='unverified',
                                  findings='Original report remains intact despite invalid parsing.'))
            self.assertEqual(tracker.errors, 2)
            self.assertIn('Original report remains intact', next((root/'verifier_reports').glob('*')).read_text())

    def test_progress_parser_respects_model_and_actor_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            config = MAMConfig(trigger_policy='goal', progress_parse_reports=True)
            budget = BudgetController(config)
            active = self.enterContext(AgentBudget(None, rounds=20))
            active.turns = 6  # Four rounds left after the existing Actor headroom.
            def unexpected(*args):
                self.fail('Parser must not consume reserved evolution budget')
            tracker = ProgressTracker(INSTRUCTION, config, Path(directory),
                                      SimpleNamespace(json=unexpected), budget)
            tracker.observe(dict(kind='verification', iters=2, remaining=100,
                                  verdict='wrong', findings='Unmet requirement without enough budget.'))
            self.assertEqual(tracker.calls, 0)

    def test_old_controller_does_not_construct_progress_tracker(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = Controller(INSTRUCTION, None, SimpleNamespace(max_resumes=1),
                                    directory, MAMConfig(), model=SimpleNamespace())
            self.assertIsNone(controller.progress)

    def test_unverified_is_left_to_verifier_without_mam_intervention(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = Controller(INSTRUCTION, None, SimpleNamespace(max_resumes=1),
                                    directory, self.cfg, model=SimpleNamespace())
            for step in (1, 2):
                response = controller(dict(kind='verification', iters=step, remaining=100,
                    verdict='unverified', findings='Playback could not be observed.', items=[], doubts=''))
                self.assertEqual(response['action'], 'CONTINUE')
            self.assertEqual(controller.budget.calls, 0)
            self.assertEqual(controller.budget.evolutions, 0)

    def test_goal_signal_reaches_original_evolution_gate_and_shared_budget(self):
        self.stagnation()
        events = list(self.ledger.events.values())
        annotations = []
        first, second = self.ledger.goals['G1']['failed_attempts']
        for index, row in enumerate(events):
            if row['kind'] != 'verification':
                continue
            claim = dict(goal_id='G1', instruction_quote='Create a smooth animation.',
                         status='unsatisfied', category='task', report_quote=row['findings'])
            if row['iters'] in (14, 18):
                attempt = first if row['iters'] == 14 else second
                claim['attempt'] = dict(method=attempt['method'],
                    problem_binding=dict(target_quote='poses', property_quote='static'),
                    repair=dict(ref=attempt['repair_ref'], quote=attempt['repair_quote']),
                    outcome=dict(ref=attempt['outcome_ref'], quote=attempt['outcome_quote']),
                    distinct_from_previous=attempt['distinct_from_previous'])
            row['goal_annotations'] = [claim]
        with tempfile.TemporaryDirectory() as directory:
            vm = FakeVM()
            controller = Controller(INSTRUCTION, vm, SimpleNamespace(max_resumes=1),
                                    directory, self.cfg, model=SimpleNamespace())
            model = ScriptedModel(controller.budget)
            original_json = model.json
            def route(system, data, role):
                if role == 'mam_router':
                    model.layer = 'memory' if data['events'][-1]['iters'] == 18 else 'none'
                return original_json(system, data, role)
            model.json = route
            controller.model = model
            controller.memory.model = model
            controller.installer = FakeInstaller(vm, controller.store)
            controller.evidence = SimpleNamespace(anchor=lambda quotes, events: ['test_anchor'])
            with AgentBudget(None, rounds=100) as budget:
                for event in events:
                    response = controller(dict(event, remaining=100))
                self.assertEqual(response['action'], 'EVOLVE_MEMORY')
                self.assertEqual(budget.turns, 5)
            self.assertEqual(controller.budget.evolutions, 1)
            self.assertEqual(controller.budget.diagnoses, 3)
            self.assertTrue(controller.store.active()['memory'])
            self.assertEqual(controller.progress.ledger.goals['G1']['diagnosis']['iters'], 18)

    def test_missing_parse_preserves_failures_without_authorizing_stale_trigger(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = ProgressTracker(INSTRUCTION, self.cfg, Path(directory),
                                      SimpleNamespace(), BudgetController(self.cfg))
            tracker.ledger = self.ledger
            self.stagnation()
            tracker.observe(dict(kind='verification', iters=25, remaining=100,
                                 verdict='wrong', findings='This report has no structured goal mapping.'))
            self.assertEqual(self.ledger.goals['G1']['status'], 'unsatisfied')
            self.assertEqual(len(self.ledger.goals['G1']['failed_attempts']), 2)
            self.assertFalse(tracker.last_review['goal_ids'])

    def test_replay_prefix_ignores_future_events_and_final_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'events.jsonl'
            rows = [dict(event=dict(kind='verification', iters=1, remaining=100,
                        verdict='unverified', findings='Playback is not yet observed.')),
                    dict(event=dict(kind='program', iters=99, remaining=1,
                                    code='FUTURE_SECRET', stdout='future result'))]
            source.write_text('\n'.join(json.dumps(row) for row in rows))
            (root/'result.json').write_text('{"score":1.0,"secret":"must not read"}')
            case = dict(name='prefix', instruction=INSTRUCTION, events=str(source), cutoff_iters=1)
            result = replay_case(case, root/'output', self.cfg,
                                 SimpleNamespace(model='unused'), live=False)
            self.assertEqual(result['prefix_events'], 1)
            self.assertEqual(result['actual_additional_model_calls'], 0)
            self.assertEqual(result['risk_reviews'][0]['action'], 'REQUEST_EVIDENCE')
            self.assertNotIn('FUTURE_SECRET', json.dumps(result))
            self.assertEqual(result['online_evaluator_calls'], 0)
            self.assertIsNone(result['false_intervention_rate'])

    def test_cache_reuses_only_identical_prefix_without_live_model_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            budget = BudgetController(self.cfg)
            calls = []
            def model(*args):
                calls.append(args)
                budget.charge_call()
                return {'annotations': []}
            live = CachedExtractor(SimpleNamespace(json=model), budget, cache, True)
            live.json('extract', {'events': ['prefix A']}, 'mam_progress_extract')
            replay = CachedExtractor(None, budget, cache, False)
            replay.json('extract', {'events': ['prefix A']}, 'mam_progress_extract')
            self.assertEqual(len(calls), 1)
            with self.assertRaises(ValueError):
                replay.json('extract', {'events': ['prefix A', 'future B']}, 'mam_progress_extract')


if __name__ == '__main__':
    unittest.main()
