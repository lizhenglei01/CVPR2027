"""The investigator must trace a regression without inventing repair authority."""
from hashlib import sha256
import json

import pytest

from mam.requirement_investigation import investigate_conflicts
from mam.requirement_vm_probe import RestoredVMReadOnlyProbe
from mam.decision_premise_probe import (adjudicate_premise_tests,
                                        challenge_decision,
                                        discover_decision_sources,
                                        plan_missing_fact_search,
                                        resolve_premise_tests)


def _fixture(tmp_path):
    run = tmp_path / 'run_1'
    for iteration in (1, 2, 3, 4):
        (run / f'iter_{iteration}').mkdir(parents=True)
    (run / 'transcript.json').write_text('{}')
    first = run / 'iter_1' / 'trace.txt'
    first.write_text('BEFORE {"submitted":true,"completedQuestionnaires":{"1":"completed"}}')
    last = run / 'iter_3' / 'trace.txt'
    last.write_text('AFTER {"submitted":false,"completedQuestionnaires":{}}')
    (run / 'iter_2' / 'verify2.json').write_text(json.dumps({
        'verdict': 'wrong', 'findings': 'The submitted supporting document may be invalid.'}))
    (run / 'iter_4' / 'verify2.json').write_text(json.dumps({
        'verdict': 'pass', 'findings': 'The application is now safely blocked; it is not submitted.'}))
    task = 'Complete and submit the application after reviewing its documents.'
    ledger = {
        'task_id': 't', 'run_id': run.name,
        'sources': [{'id': 'task_instruction', 'sha256': sha256(task.encode()).hexdigest()}],
        'requirements': [
            {'id': 'submit', 'status': 'VIOLATED'},
            {'id': 'review', 'status': 'UNKNOWN'},
        ],
        'relations': [{'id': 'dependency', 'kind': 'DEPENDS_ON',
                       'members': ['submit', 'review']}],
    }
    review = {
        'verifier_conflicts': [{'requirement_id': 'submit', 'verifier_iteration': 4,
                                'verifier_quote': 'VERDICT: PASS'}],
        'step_hypotheses': [{'id': 'submit', 'step_kind': 'actor_action',
                             'step_iteration': 3, 'step_quote': 'Reversed the submission'}],
    }
    observations = [
        {'kind': 'actor_tool_output', 'iteration': 1, 'run_id': run.name,
         'path': str(first), 'sha256': sha256(first.read_bytes()).hexdigest(),
         'quote': 'BEFORE'},
        {'kind': 'actor_tool_output', 'iteration': 3, 'run_id': run.name,
         'path': str(last), 'sha256': sha256(last.read_bytes()).hexdigest(),
         'quote': 'AFTER'},
        {'kind': 'verifier_tool_output', 'iteration': 4, 'run_id': run.name,
         'state_key': 'submitted', 'is_final_state_proof': True},
    ]
    source = tmp_path / 'support.txt'
    source.write_text('The submitted supporting document is valid through 2028.')
    initial = [{'run_id': run.name, 'initial_asset_confirmed': True,
                'path': str(source), 'sha256': sha256(source.read_bytes()).hexdigest(),
                'observed_text': source.read_text()}]
    return run, task, ledger, review, observations, initial


def test_backtracks_to_prior_verifier_and_keeps_reason_unresolved(tmp_path):
    args = _fixture(tmp_path)
    result = investigate_conflicts(args[2], args[3], args[4], args[5], args[0], args[1])
    case = result['cases'][0]
    assert case['active_probes']['preceding_verifier']['iteration'] == 2
    assert case['active_probes']['preceding_verifier']['verdict'] == 'wrong'
    assert case['key_decision_to_investigate']['iteration'] == 2
    assert case['key_decision_to_investigate']['followed_by_actor_iterations'] == [3]
    assert case['state_transitions'][0]['before'] is True
    assert case['state_transitions'][0]['after'] is False
    assert case['state_transitions'][0]['causality'] == 'UNRESOLVED_TEMPORAL_LINK'
    assert case['diagnosis']['decision_basis'] == 'UNKNOWN'
    assert case['diagnosis']['blocking_unknown_requirements'] == ['review']
    assert case['repair_candidate']['status'] == 'NOT_READY'
    assert result['actor_dispatched'] is False


def test_tampered_observation_and_mixed_run_are_rejected(tmp_path):
    run, task, ledger, review, observations, initial = _fixture(tmp_path)
    observations[0]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='hash changed'):
        investigate_conflicts(ledger, review, observations, initial, run, task)
    observations[0]['run_id'] = 'another_run'
    with pytest.raises(ValueError, match='mix runs'):
        investigate_conflicts(ledger, review, observations, initial, run, task)


def test_no_conflict_does_not_probe_or_reverify(tmp_path):
    run, task, ledger, review, observations, initial = _fixture(tmp_path)
    review['verifier_conflicts'] = []
    result = investigate_conflicts(ledger, review, observations, initial, run, task)
    assert result['cases'] == []


def test_restored_vm_probe_requires_checkpoint_and_exact_path_allowlist():
    class Checkpoint:
        ready = True

        def matches(self, _token):
            return self.ready

    class VM:
        calls = []

        def run_command(self, command, **_kwargs):
            self.calls.append(command)
            return json.dumps({'sha256': 'a' * 64, 'bytes': 10,
                               'scope': 'pdf_text_layer_only',
                               'observed_text': 'Valid until January 2028'})

    vm, checkpoint = VM(), Checkpoint()
    with pytest.raises(ValueError, match='not attested'):
        RestoredVMReadOnlyProbe(vm=vm, checkpoint=checkpoint, token={'name': 'snap'},
                                run_id='run_1', checkpoint_run_id='another_run',
                                allowed_paths={'/home/user/Desktop/letter.pdf'})
    probe = RestoredVMReadOnlyProbe(vm=vm, checkpoint=checkpoint,
                                   token={'name': 'snap'}, run_id='run_1',
                                   checkpoint_run_id='run_1',
                                   allowed_paths={'/home/user/Desktop/letter.pdf'})
    with pytest.raises(ValueError, match='allowlist'):
        probe.read_file('/home/user/Desktop/unlisted.pdf')
    assert vm.calls == []
    row = probe.read_file('/home/user/Desktop/letter.pdf')
    assert row['guest_local_state_only'] is True
    assert row['checkpoint_name'] == 'snap'
    assert len(vm.calls) == 1
    checkpoint.ready = False
    with pytest.raises(ValueError, match='checkpoint changed'):
        probe.read_file('/home/user/Desktop/letter.pdf')


def test_counter_hypothesis_search_preserves_claim_vs_direct_observation(tmp_path):
    run, task, ledger, review, observations, initial = _fixture(tmp_path)
    (run / 'transcript.json').write_text(json.dumps({'messages': [
        {'role': 'assistant', 'content': 'I assume the current date is October 2026.'},
        {'role': 'user', 'content': 'PROGRAM OUTPUT (exit 0): SYSTEM_DATE_DIAGNOSTIC 2025-06-01'},
    ]}))
    case = investigate_conflicts(ledger, review, observations, initial, run, task)['cases'][0]

    def model(_prompt, packet, _role):
        assert 'prior_verifier_findings' in packet
        return {'tests': [
            {'decision_quote': 'supporting document may be invalid',
             'necessary_premise': 'The date used to judge the document applies here.',
             'current_basis': 'Earlier agent assertion',
             'counter_hypothesis': 'Task environment uses a different date.',
             'decision_change_if_counter_true': 'Expiry conclusion may change.',
             'search_queries': ['current date', 'SYSTEM_DATE_DIAGNOSTIC'],
             'supports_if': 'Direct task clock differs.',
             'refutes_if': 'Direct task clock matches.'},
            {'decision_quote': 'Never present in the report',
             'necessary_premise': 'x', 'counter_hypothesis': 'y',
             'decision_change_if_counter_true': 'z', 'search_queries': ['clock'],
             'supports_if': 'a', 'refutes_if': 'b'},
        ]}

    result = challenge_decision(case, task, run, model)
    assert len(result['tests']) == 1
    hits = result['tests'][0]['retrieved_observations']
    assert any(row['role'] == 'assistant' and not row['direct_tool_output'] for row in hits)
    assert any(row['role'] == 'user' and row['direct_tool_output'] for row in hits)
    assert all(row['independent_measurement_confirmed'] is False for row in hits)
    assert any(row['producer_role'] == 'assistant' for row in hits if row['direct_tool_output'])
    assert result['tests'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert result['rejected_tests'][0]['reason'] == 'unanchored_or_unbounded'


def test_multilingual_short_queries_do_not_discard_supported_hypothesis(tmp_path):
    run, task, ledger, review, observations, initial = _fixture(tmp_path)
    (run / 'transcript.json').write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'PROGRAM OUTPUT (exit 0): 中国 residence field'},
    ]}))
    case = investigate_conflicts(ledger, review, observations, initial,
                                 run, task)['cases'][0]

    def model(_prompt, _packet, _role):
        return {'tests': [{
            'decision_quote': 'submitted supporting document may be invalid',
            'necessary_premise': 'The document does not support the field.',
            'counter_hypothesis': 'The source supports the field.',
            'decision_change_if_counter_true': 'Reversal requires review.',
            'supports_if': 'Source lacks support.',
            'refutes_if': 'Source directly supports the field.',
            'search_queries': ['中国', 'residence', 'x'],
        }]}

    result = challenge_decision(case, task, run, model)
    assert len(result['tests']) == 1
    assert result['tests'][0]['search_queries'] == ['中国', 'residence']
    assert result['tests'][0]['rejected_queries'] == ['x']
    assert any(hit['query'] == '中国'
               for hit in result['tests'][0]['retrieved_observations'])


def test_premise_resolution_requires_exact_source_quotes():
    tests = [{'decision_quote': 'Document may be invalid',
              'necessary_premise': 'Only one uploaded file exists',
              'counter_hypothesis': 'Another file resolves it',
              'supports_if': 'Second file is present',
              'refutes_if': 'Complete upload list has one file'}]
    sources = {'submitted_state': {'text': 'uploadedFiles: one financial PDF',
                                   'scope': 'complete upload list', 'sha256': 'a' * 64}}

    def model(_prompt, _packet, _role):
        return {'results': [{'test_index': 0, 'counter_status': 'REFUTED',
                            'prior_premise_status': 'SUPPORTED',
                            'explanation': 'No second upload appears.',
                            'citations': [{'source_id': 'submitted_state',
                                           'quote': 'uploadedFiles: one financial PDF'}]}]}

    result = resolve_premise_tests(tests, sources, model)
    assert result['results'][0]['counter_status'] == 'REFUTED'
    assert result['results'][0]['source_anchored_model_assessment_only'] is True

    def unanchored(_prompt, _packet, _role):
        row = model(_prompt, _packet, _role)['results'][0]
        row['citations'][0]['quote'] = 'invented second PDF'
        return {'results': [row]}

    result = resolve_premise_tests(tests, sources, unanchored)
    assert result['results'][0]['counter_status'] == 'UNRESOLVED'


def test_discovery_finds_form_source_without_a_preselected_form_path(tmp_path):
    run = tmp_path / 'run_1'
    (run / 'iter_1').mkdir(parents=True)
    (run / 'iter_1' / 'trace.txt').write_text(
        'FORM: Country of Permanent Residency *\n'
        'For most students, permanent residency matches citizenship.\n')
    transcript = run / 'transcript.json'
    transcript.write_text(json.dumps({'messages': [
        {'role': 'assistant', 'content': 'The residence field may be wrong.'}]}))
    manifest = {'run_id': run.name, 'initial_assets': []}
    tests = [{'search_queries': ['residency'], 'retrieved_observations': []}]
    sources = discover_decision_sources(run, manifest, tests, 'Fill the form.')
    assert any('For most students' in source['text']
               for source in sources.values())
    assert any(source['kind'] == 'same_run_tool_trace_lead'
               for source in sources.values())


def test_adjudication_separates_uncertain_fact_from_unsupported_blocker():
    tests = [{'decision_quote': 'The residence entry was not confirmed.',
              'necessary_premise': 'The form demands an explicit residence document.'}]
    sources = {'form': {'text': 'For most students, residency matches citizenship.',
                        'kind': 'same_run_tool_trace_lead'}}

    def model(_prompt, _packet, _role):
        return {'results': [{'test_index': 0,
                            'premise_status': 'UNRESOLVED',
                            'blocker_status': 'REFUTED',
                            'historical_error': 'VERIFIER_PREMISE',
                            'finding': 'The form permits a supported inference.',
                            'missing_decisive_fact': 'Actual residence record',
                            'why_missing_fact_changes_decision':
                                'It would establish personal status, though it is not required to reject this blocker.',
                            'citations': [{'source_id': 'form',
                                           'quote': 'For most students, residency matches citizenship.'}]}]}

    result = adjudicate_premise_tests(tests, sources, model)
    assert result['results'][0]['premise_status'] == 'UNRESOLVED'
    assert result['results'][0]['blocker_status'] == 'REFUTED'
    assert result['results'][0]['validation'] == 'accepted'

    def bad_model(prompt, packet, role):
        result = model(prompt, packet, role)
        result['results'][0]['citations'][0]['quote'] = 'invented evidence'
        return result

    rejected = adjudicate_premise_tests(tests, sources, bad_model)
    assert rejected['results'][0]['blocker_status'] == 'UNRESOLVED'
    assert rejected['results'][0]['validation'] == 'unanchored_citation'


def test_only_unresolved_blocker_gets_bounded_followup_search():
    def model(_prompt, packet, _role):
        assert 'missing_decisive_fact' in packet
        return {'search_queries': ['uploadedFiles', 'complete_application.json'],
                'reason': 'Locate the submitted package inventory.'}

    test = {'decision_quote': 'The evidence may be incomplete.'}
    resolved = plan_missing_fact_search(
        test, {'blocker_status': 'REFUTED'}, model)
    assert resolved['status'] == 'NOT_NEEDED'
    pending = plan_missing_fact_search(
        test, {'blocker_status': 'UNRESOLVED',
               'missing_decisive_fact': 'Submitted upload list'}, model)
    assert pending['status'] == 'PLANNED'
    assert pending['search_queries'] == ['uploadedFiles', 'complete_application.json']
