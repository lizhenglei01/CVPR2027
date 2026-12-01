"""Online MAM control contracts; deterministic and independent of live services."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from config.settings import Config
from core.loop import LoopResult, run_attempt, run_with_resume
from core.run_budget import AgentBudget
from core.trace import ArtifactSink
from core.verifier import Findings
from llm.usage import measured_request, observe_requests
from mam.adapters import EvidenceAdapter, GuestInstaller, ModelAdapter, SkillAdapter
from mam.budget import BudgetController
from mam.controller import Controller
from mam.monitor import OnlineMonitor
from mam.smoke import FakeInstaller, FakeVM, ScriptedModel, run_smoke
from mam.store import VersionStore
from mam.types import MAMConfig
from run_osworld import build_plan


class MAMTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = Config(model='test', max_iters=30, wall_clock_secs=3600,
                          history_keep_pairs=0, independent_verify=False,
                          inspect_extension=0, max_inspect_extensions=0,
                          max_resumes=1, strategy_pivot=False,
                          resume_synthesize_worklog=False, strict_one_action=False)
        self.vm = FakeVM()

    def controller(self, accepted=True, layer='memory'):
        c = Controller('Open a dialog', self.vm, self.cfg, self.root / 'mam', MAMConfig())
        c.model = ScriptedModel(c.budget, layer, accepted)
        c.memory.model = c.model
        c.skill.model = c.model
        c.installer = FakeInstaller(self.vm, c.store)
        return c

    def repeat(self, c, remaining=20):
        decision = None
        for i in range(1, 4):
            decision = c(dict(kind='program', iters=i, remaining=remaining,
                              code='click dialog', stdout='dialog still closed', infra_fail=False))
        return decision

    def test_normal_pass_has_no_model_calls(self):
        c = self.controller()
        decision = c(dict(kind='verification', iters=4, remaining=20, verdict='pass',
                          findings='Confirmed visible', doubts='',
                          items=[['dialog', 'met', 'Dialog title observed']]))
        self.assertEqual(decision['action'], 'CONTINUE')
        self.assertEqual(c.budget.calls, 0)
        self.assertFalse(self.vm.components)

    def test_repeated_failures_trigger_and_infrastructure_does_not(self):
        monitor = OnlineMonitor(MAMConfig())
        self.assertFalse(monitor.observe(dict(kind='verification', verdict='wrong')))
        self.assertFalse(monitor.observe(dict(kind='verification', verdict='unverified')))
        self.assertFalse(monitor.observe(dict(kind='verification', verdict='wrong')))
        self.assertFalse(monitor.observe(dict(kind='verification', verdict='wrong')))
        monitor.observe(dict(kind='program', code='repair_one()', stdout='done', exit_code=0))
        self.assertFalse(monitor.observe(dict(kind='verification', verdict='wrong')))
        monitor.observe(dict(kind='program', code='repair_two()', stdout='done', exit_code=0))
        self.assertEqual(monitor.observe(dict(kind='verification', verdict='wrong')),
                         'repeated_verification_failure')
        for _ in range(8):
            self.assertFalse(monitor.observe(dict(kind='program', code='same', stdout='error',
                                                  infra_fail=True)))
        self.assertEqual(monitor.observe(dict(kind='attempt_end', status='stalled')), 'actor_stalled')

    def test_repeated_program_with_fresh_observation_or_file_change_is_not_stall(self):
        monitor = OnlineMonitor(MAMConfig())
        program = dict(kind='program', code='save()', stdout='done', exit_code=0)
        self.assertFalse(monitor.observe(program))
        monitor.observe(dict(kind='look', observation='first state'))
        self.assertFalse(monitor.observe(program))
        monitor.observe(dict(kind='look', observation='second state'))
        self.assertFalse(monitor.observe(program))
        self.assertFalse(monitor.observe({**program, 'observed_file_change': True}))
        self.assertFalse(monitor.observe(program))

    def test_mam_leaves_verifier_pass_unchanged_even_with_legacy_gap_fields(self):
        c = self.controller()
        c.config.evolution_enabled = False
        event = dict(kind='verification', iters=4, remaining=20, verdict='pass', findings='PASS',
                     doubts='', items=[['saved', 'could-not-confirm', 'No save evidence']])
        self.assertEqual(c(event)['action'], 'CONTINUE')
        self.assertEqual(c(event)['action'], 'CONTINUE')
        self.assertEqual(c.budget.calls, 0)

    def test_memory_persists_then_activates(self):
        c = self.controller()
        decision = self.repeat(c)
        self.assertEqual(decision['action'], 'EVOLVE_MEMORY')
        record = c.store.active()['memory']
        self.assertIn('MEMORY.json', c.store.content(record))
        self.assertIn(record['version'], decision['feedback'])
        self.assertIn('Confirm application readiness', decision['feedback'])
        self.assertIn(record['version'], self.vm.components)
        loaded = [json.loads(line) for line in
                  (c.store.root / 'events.jsonl').read_text().splitlines()]
        self.assertTrue(any(e['kind'] == 'actor_feedback_prepared' and
                            record['version'] in e['active_versions'].values()
                            for e in loaded))
        self.assertEqual(c.budget.calls, 3)
        self.assertIsNotNone(c.pending)
        c(dict(kind='verification', iters=5, remaining=18, verdict='pass', findings='Visible',
               doubts='', items=[]))
        self.assertIsNone(c.pending)

    def test_gate_rejects_without_touching_active_components(self):
        c = self.controller(accepted=False)
        self.assertEqual(self.repeat(c)['action'], 'CONTINUE')
        self.assertIsNone(c.store.active()['memory'])
        self.assertFalse(self.vm.components)
        self.assertEqual(len(list((c.store.root / 'versions' / 'memory').iterdir())), 1)

    def test_harness_is_anchored_and_deferred_without_skill_reroute(self):
        c = self.controller(layer='harness')
        with patch.object(c.evidence, 'anchor', return_value=[{'step': 3}]) as anchor:
            self.assertEqual(self.repeat(c)['action'], 'RETRY')
        anchor.assert_called_once()
        rows = [json.loads(line) for line in (c.store.root / 'events.jsonl').read_text().splitlines()]
        deferred = next(row for row in rows if row['kind'] == 'HARNESS_EVOLUTION_DEFERRED')
        self.assertFalse(deferred['root_cause_confirmed'])
        self.assertFalse(deferred['evolution_supported'])
        self.assertFalse(self.vm.components)
        self.assertFalse(any(row['kind'] == 'candidate_generated' for row in rows))

    def test_unanchored_harness_is_not_recorded_as_supported_diagnosis(self):
        c = self.controller(layer='harness')
        with patch.object(c.evidence, 'anchor', side_effect=ValueError('quote missing')):
            self.assertEqual(self.repeat(c)['action'], 'CONTINUE')
        rows = [json.loads(line) for line in (c.store.root / 'events.jsonl').read_text().splitlines()]
        self.assertTrue(any(row['kind'] == 'evolution_error' for row in rows))
        self.assertFalse(any(row['kind'] == 'HARNESS_EVOLUTION_DEFERRED' for row in rows))

    def test_evidence_quotes_match_raw_xml_and_multiline_output(self):
        # Literal output excerpt from the T058 artifact-139 probe.
        quote = ('EFFECTIVE_CAMERA_ROTATION_XML <a:rot xmlns:a="http://schemas.openxmlformats.org/'
                 'drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/'
                 'officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/'
                 'presentationml/2006/main" lat="840000" lon="0" rev="0"/>')
        adapter = EvidenceAdapter(MAMConfig())
        events = [dict(kind='program', iters=139, stdout=quote + '\n[exit 0]')]
        anchored = adapter.anchor([quote, quote + '\n[exit 0]'], events)
        self.assertEqual(anchored[0][0]['region'], 'online_event:stdout')
        self.assertEqual(anchored[1][0]['step'], 139)
        with self.assertRaises(ValueError):
            adapter.anchor([quote.replace('840000', '999999')], events)

    def test_evidence_json_pair_ignores_only_colon_spacing(self):
        adapter = EvidenceAdapter(MAMConfig())
        events = [dict(kind='program', iters=3,
                       stdout='{"submittedAt": "2026-10-11T04:42:30.143Z"}')]
        anchored = adapter.anchor(
            ['"submittedAt":"2026-10-11T04:42:30.143Z"'], events)
        self.assertEqual(anchored[0]['source'], 'deterministic_json_pair_match')
        self.assertEqual(adapter.last_rejected_quotes, [])
        with self.assertRaises(ValueError):
            adapter.anchor(['"submittedAt":"2026-10-11T04:42:30.144Z"'], events)

    def test_failed_transport_never_promotes(self):
        c = self.controller()
        with patch.object(c.installer, 'install', side_effect=RuntimeError('copy failed')):
            self.assertEqual(self.repeat(c)['action'], 'CONTINUE')
        self.assertIsNone(c.store.active()['memory'])
        self.assertIn('evolution_error', (c.store.root / 'events.jsonl').read_text())

    def test_repeated_failure_after_activation_rolls_back(self):
        c = self.controller()
        self.repeat(c)
        event = dict(kind='verification', iters=5, remaining=18, verdict='wrong',
                     findings='Still closed', doubts='', items=[])
        c(event)
        c(dict(kind='program', iters=6, remaining=17, code='repair_one()',
               stdout='done', exit_code=0, infra_fail=False))
        c(dict(event, iters=7, remaining=16))
        c(dict(kind='program', iters=8, remaining=15, code='repair_two()',
               stdout='done', exit_code=0, infra_fail=False))
        decision = c(dict(event, iters=9, remaining=14))
        self.assertEqual(decision['action'], 'RETRY')
        self.assertIsNone(c.store.active()['memory'])
        self.assertIn('rolled back', decision['feedback'])
        rollback = [json.loads(line) for line in
                    (c.store.root / 'events.jsonl').read_text().splitlines()
                    if '"kind": "rollback"' in line][-1]
        self.assertEqual(rollback['scope'], 'component_pointer_only')
        self.assertEqual(rollback['environment_rollback'], 'not_performed')

    def test_no_evolution_when_actor_budget_insufficient(self):
        c = self.controller()
        self.assertEqual(self.repeat(c, remaining=3)['action'], 'CONTINUE')
        self.assertEqual(c.budget.calls, 0)

    def test_mam_calls_share_total_round_budget(self):
        c = self.controller()
        with AgentBudget(None, rounds=30) as budget:
            budget.turns = 2
            self.repeat(c)
            self.assertEqual(budget.turns, 5)
        c2 = self.controller()
        with AgentBudget(None, rounds=10) as budget:
            budget.turns = 1
            self.repeat(c2)
            self.assertEqual(c2.budget.calls, 0)

    def test_version_integrity_and_path_traversal_rejected(self):
        store = VersionStore(self.root / 'versions')
        with self.assertRaises(ValueError):
            store.candidate('skill', {'../SKILL.md': 'danger'}, {})
        record = store.candidate('memory', {'MEMORY.json': '{}'}, {})
        (Path(record['path']) / 'MEMORY.json').write_text('tampered')
        with self.assertRaises(ValueError):
            store.activate(record)
        self.assertIsNone(store.active()['memory'])

    def test_verified_candidate_can_be_promoted_to_shared_library(self):
        store = VersionStore(self.root / 'run-store')
        record = store.candidate('skill', {'demo/SKILL.md': '# Demo\n'},
                                 {'evolution_mode': 'create_new'})
        destination = self.root / 'shared-skills'
        target = store.promote(record, destination)
        self.assertEqual((target / 'demo' / 'SKILL.md').read_text(), '# Demo\n')
        promotion = json.loads((target / 'promotion.json').read_text())
        self.assertEqual(promotion['source_candidate']['version'], record['version'])
        self.assertTrue((target / 'promotion.json').exists())

    def test_installer_uses_rsi_transport_and_checks_guest_bytes(self):
        store = VersionStore(self.root / 'components')
        record = store.candidate('memory', {'MEMORY.json': '{}'}, {})
        self.vm.run_command = lambda *args, **kwargs: '/home/user'
        self.vm.fetch_file = lambda *args, **kwargs: (b'{}', '')
        with patch('explore.commit.push_dir', return_value=True) as push:
            receipt = GuestInstaller(self.vm, store).install(record)
        self.assertTrue(receipt['verified'])
        self.assertTrue(push.call_args.args[2].startswith('/home/user/.mam/versions/'))
        self.vm.fetch_file = lambda *args, **kwargs: (b'corrupt', '')
        with patch('explore.commit.push_dir', return_value=True):
            with self.assertRaises(RuntimeError):
                GuestInstaller(self.vm, store).install(record)

    def test_immediate_activation_in_real_loop(self):
        result = run_smoke(self.root / 'smoke', verbose=False)
        self.assertEqual(result['actor_iters'], 5)
        self.assertEqual(result['mam_llm_calls'], 3)
        self.assertEqual(result['shared_rounds_consumed'], 8)
        self.assertEqual(result['online_evaluator_calls'], 0)

    def test_resume_reuses_vm_and_deducts_actor_iterations(self):
        calls = []
        def attempt(instruction, vm, cfg, sink, **kwargs):
            calls.append((vm, kwargs))
            return LoopResult(status='stalled' if len(calls) == 1 else 'budget',
                              iters=3 if len(calls) == 1 else 27, turns=3, inspections=[]), []
        hook = lambda event: dict(action='CONTINUE', feedback='')
        with patch('core.loop.run_attempt', attempt):
            result, _ = run_with_resume('Open dialog', self.vm, self.cfg,
                                        ArtifactSink(str(self.root)), event_handler=hook)
        self.assertEqual(result.iters, 30)
        self.assertIs(calls[0][0], calls[1][0])
        self.assertEqual(calls[1][1]['iters_budget'], 27)
        self.assertEqual(calls[1][1]['iter_offset'], 3)

    def test_original_resume_does_not_pass_online_keywords(self):
        calls = []
        def attempt(instruction, vm, cfg, sink, **kwargs):
            calls.append(kwargs)
            return LoopResult(status='stalled' if len(calls) == 1 else 'done',
                              iters=3, inspections=[]), []
        with patch('core.loop.run_attempt', attempt):
            run_with_resume('Open dialog', self.vm, self.cfg, ArtifactSink(str(self.root)))
        self.assertEqual(len(calls), 2)
        self.assertTrue(all('event_handler' not in k and 'iter_offset' not in k for k in calls))

    def test_mam_does_not_rejudge_mocked_verifier_pass(self):
        cfg = Config(model='test', max_iters=12, wall_clock_secs=3600,
                     history_keep_pairs=0, independent_verify=True, budget_conditional_accept=False,
                     unverified_accept=1, max_consec_done=2, inspect_extension=0,
                     max_inspect_extensions=0, max_resumes=0, strict_one_action=False)
        c = self.controller()
        c.config.evolution_enabled = False
        done = json.dumps({'done': {'checks': [{'desc': 'Dialog visible',
                            'probe': 'test -e /tmp/dialog && echo PASS'}]}})
        replies = iter([json.dumps({'program': {'lang': 'bash', 'code': 'open dialog'}}),
                        done, done])
        findings = Findings('Verifier PASS without evidence')
        findings.doubts = 'Dialog title was not observed'
        with patch('core.loop.chat', side_effect=lambda *a, **kw: next(replies)), \
                patch('core.loop.verify_independent', return_value=('pass', findings)):
            result, _ = run_attempt('Open dialog', self.vm, cfg,
                ArtifactSink(str(self.root / 'gap')), event_handler=c)
        self.assertEqual(result.status, 'done')
        self.assertEqual(c.budget.calls, 0)

    def test_structured_stop_never_marks_task_done(self):
        with patch('core.loop.chat') as chat:
            result, _ = run_attempt('Open dialog', self.vm, self.cfg,
                ArtifactSink(str(self.root)), event_handler=lambda e: dict(action='STOP'))
        self.assertEqual(result.status, 'mam_stopped')
        chat.assert_not_called()

    def test_request_telemetry_is_opt_in_and_marks_unknown_usage(self):
        response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=9, completion_tokens=2))
        self.assertIs(measured_request(lambda: response, 'm', 'api'), response)
        records = []
        with observe_requests(records.append):
            measured_request(lambda: response, 'm', 'api')
            measured_request(lambda: 'relay text', 'm', 'codex_relay')
        self.assertEqual(records[0]['input_tokens'], 9)
        self.assertIsNone(records[1]['input_tokens'])
        self.assertEqual(records[1]['status'], 'completed')

    def test_original_experimental_arm_records_roles_without_retry(self):
        from mam.experiment import run_comparison_arm
        from llm.usage import record_turn
        self.cfg.independent_verify = True
        done = json.dumps({'done': {'checks': [{'desc': 'Dialog visible',
                            'probe': 'test -e /tmp/dialog && echo PASS'}]}})
        replies = iter([json.dumps({'program': {'lang': 'bash', 'code': 'open dialog'}}), done])
        def verifier(*args, **kwargs):
            record_turn()
            return 'pass', 'Dialog title observed'
        with patch('core.loop.chat', side_effect=lambda *a, **kw: next(replies)), \
                patch('core.loop.verify_independent', verifier):
            result, _, metrics = run_comparison_arm('Open dialog', self.vm, self.cfg,
                ArtifactSink(str(self.root / 'comparison')), 'original')
        self.assertEqual(result.status, 'done')
        self.assertEqual(metrics['completed_turns_by_role'], {'actor': 2, 'verifier': 1})
        self.assertIsNone(metrics['mam'])

    def test_monitor_retry_control_has_feedback_without_component_generation(self):
        from mam.experiment import Recorder
        recorder = Recorder(self.root / 'control', 'monitor_retry')
        for _ in range(3):
            decision = recorder.event(dict(kind='program', iters=3, remaining=20,
                code='click dialog', stdout='dialog still closed', infra_fail=False))
        self.assertEqual(decision['action'], 'RETRY')
        self.assertIn('No component was evolved', decision['feedback'])
        self.assertEqual(recorder.calls, 0)
        self.assertFalse((recorder.root / 'versions').exists())

    def test_mam_batch_requires_explicit_tasks_and_keeps_baseline_command(self):
        with self.assertRaises(ValueError):
            build_plan('new_mam', 'mam')
        old = build_plan('old', 'baseline', tasks=['task_005'])['jobs'][0]['commands'][0]
        self.assertNotIn('--arm', old)
        mam = build_plan('mam', 'mam', tasks=['task_005'])['jobs'][0]['commands'][0]
        self.assertIn('mam', mam)
        self.assertEqual(mam[mam.index('--max-iters') + 1], '500')

    @unittest.skipUnless(importlib.util.find_spec('backoff'), 'Optional MMG dependencies absent')
    def test_real_mmg_analyzer_refiner_and_harvest_evidence_adapter(self):
        result = run_smoke(self.root / 'mmg_smoke', layer='skill', verbose=False)
        self.assertEqual(result['mam_llm_calls'], 4)
        record = result['active']['skill']
        content = VersionStore(self.root / 'mmg_smoke' / 'mam').content(record)
        self.assertIn('open-application-dialog/SKILL.md', content)
        audit = self.root / 'mmg_smoke' / 'mam' / 'analysis' / '1' / 'reviser_chunks' / 'chunk_1.json'
        self.assertTrue(audit.exists())


if __name__ == '__main__':
    unittest.main()
