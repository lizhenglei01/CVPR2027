from copy import deepcopy
from hashlib import sha256
import json

import pytest

from mam.action_scoped_discovery import (scope_packet, validate_action_scope,
    question_packet, validate_scoped_questions)
from mam.contextual_evidence_graph import make_source_bundle


def fixture():
    instruction = 'Fill the form, upload the original attachment, submit, and preserve the template.'
    policy = 'Choose Alpha or Beta. Set the ledger code to K42.'
    artifact = json.dumps({'code': 'K42', 'choice': 'Alpha', 'attachment': 'original.pdf'})
    bundle = make_source_bundle('generic', 'run', instruction, {
        'policy': {'role': 'initial_asset', 'sha256': sha256(policy.encode()).hexdigest(),
                   'observed_text': '[rule] ' + policy, 'elements': [{'location': 'rule', 'text': policy}]},
        'final': {'role': 'final_artifact', 'sha256': sha256(artifact.encode()).hexdigest(),
                  'observed_text': '[entire_file] ' + artifact,
                  'elements': [{'location': 'entire_file', 'text': artifact}]}})
    task_ref = {'source_id': 'task_instruction', 'quote': instruction}
    policy_ref = {'source_id': 'policy', 'location': 'rule', 'quote': policy}
    target_ref = {'source_id': 'final', 'location': '/code', 'quote': 'K42'}
    def check(cid, dimension, subject):
        return {'id': cid, 'dimension': dimension, 'subject': subject,
                'criterion': 'Meet the cited requirement.', 'source_refs': [policy_ref]}
    raw = {'goals': [{'id': 'g', 'statement': 'Complete the deliverable', 'source_refs': [task_ref]}],
        'deliverables': [{'id': 'd', 'label': 'The required output', 'goal_ids': ['g'], 'source_refs': [task_ref]}],
        'targets': [
            {'id': 'form', 'label': 'Form', 'deliverable_ids': ['d'], 'source_refs': [target_ref],
             'operations': [{'id': 'fill', 'type': 'FILL', 'goal_ids': ['g'], 'source_refs': [task_ref],
                'checks': [check('code', 'FIELD_VALUE', 'ledger code'),
                           check('choice', 'FIELD_VALUE', 'policy choice')]}]},
            {'id': 'attachment', 'label': 'Original attachment', 'deliverable_ids': ['d'], 'source_refs': [task_ref],
             'operations': [{'id': 'upload', 'type': 'UPLOAD', 'goal_ids': ['g'], 'source_refs': [task_ref],
                            'checks': [check('file', 'FILE_IDENTITY', 'original attachment')]}]},
            {'id': 'reference', 'label': 'Policy', 'deliverable_ids': [], 'source_refs': [policy_ref],
             'operations': [{'id': 'read', 'type': 'REFERENCE', 'goal_ids': ['g'],
                             'source_refs': [task_ref], 'checks': []}]}],
        'open_questions': [], 'limitations': []}
    return bundle, raw, task_ref, policy_ref


def questions(task_ref, policy_ref):
    return {'judgments': [
        {'id': 'j1', 'target_id': 'form', 'operation_id': 'fill', 'check_id': 'code',
         'dimension': 'FIELD_VALUE', 'question': 'Does the code meet the policy?',
         'judgment_group': 'ledger_code', 'mode': 'DIRECT_CHECK', 'reason': 'The policy fixes the code.',
         'expected': {'value': 'K42', 'statement': 'The code must be K42.', 'basis': 'EXPLICIT',
                      'source_refs': [policy_ref]}, 'hypotheses': []},
        {'id': 'j2', 'target_id': 'form', 'operation_id': 'fill', 'check_id': 'choice',
         'dimension': 'FIELD_VALUE', 'question': 'Which policy alternative applies?',
         'judgment_group': 'policy_choice', 'mode': 'COMPETING_HYPOTHESES', 'reason': 'Both alternatives are allowed.',
         'hypotheses': [{'value': v, 'statement': 'Select ' + v, 'basis': 'EXPLICIT_OPTION',
                        'source_refs': [policy_ref]} for v in ('Alpha', 'Beta')]}]}


def test_action_scope_is_source_grounded_and_multi_role_objects_are_allowed():
    b, raw, t, _ = fixture()
    reference = deepcopy(raw['targets'][2]['operations'][0]); reference['id'] = 'attachment_reference'
    raw['targets'][1]['operations'].append(reference)
    s = validate_action_scope(b, raw)
    assert not s['validation_errors']
    assert s['targets']['attachment']['operation_ids'] == ['upload', 'attachment_reference']
    assert s['operations']['attachment_reference']['check_ids'] == []
    assert s['scope_semantics_independently_verified'] is False


@pytest.mark.parametrize('mode', ['upload_field', 'reference_checks', 'missing_deliverable', 'invented_action', 'bad_quote'])
def test_action_boundary_and_source_errors_do_not_authorize_checks(mode):
    b, raw, _, _ = fixture()
    if mode == 'upload_field': raw['targets'][1]['operations'][0]['checks'][0]['dimension'] = 'FIELD_VALUE'
    elif mode == 'reference_checks': raw['targets'][2]['operations'][0]['checks'] = deepcopy(raw['targets'][0]['operations'][0]['checks'])
    elif mode == 'missing_deliverable': raw['targets'][1]['deliverable_ids'] = []
    elif mode == 'invented_action': raw['targets'][1]['operations'][0]['type'] = 'REWRITE_ALL'
    else: raw['targets'][1]['operations'][0]['source_refs'][0]['quote'] = 'Not in original sources'
    s = validate_action_scope(b, raw)
    assert s['validation_errors']
    if mode == 'reference_checks': assert 'read' not in s['operations']
    else: assert 'upload' not in s['operations'] and 'file' not in s['checks']


def test_direct_check_does_not_force_competing_hypotheses():
    b, raw, t, p = fixture(); s = validate_action_scope(b, raw)
    result = validate_scoped_questions(b, s, questions(t, p))
    assert not result['validation_errors']
    assert result['judgments'][0]['mode'] == 'DIRECT_CHECK'
    assert result['judgments'][0]['hypotheses'] == []
    assert result['judgments'][0]['expected']['value'] == 'K42'
    assert result['checks_without_questions'] == ['file']


@pytest.mark.parametrize('mode', ['new_target', 'new_operation', 'new_check', 'changed_dimension', 'direct_with_alternatives', 'unknown_hypothesis'])
def test_question_stage_cannot_expand_scope_or_force_alternatives(mode):
    b, raw, t, p = fixture(); s = validate_action_scope(b, raw); q = questions(t, p)
    if mode == 'new_target': q['judgments'][0]['target_id'] = 'other'
    elif mode == 'new_operation': q['judgments'][0]['operation_id'] = 'upload'
    elif mode == 'new_check': q['judgments'][0]['check_id'] = 'unapproved'
    elif mode == 'changed_dimension': q['judgments'][0]['dimension'] = 'FORMAT'
    elif mode == 'direct_with_alternatives': q['judgments'][0]['hypotheses'] = deepcopy(q['judgments'][1]['hypotheses'])
    else: q['judgments'][1]['hypotheses'][0]['value'] = 'UNKNOWN'
    result = validate_scoped_questions(b, s, q)
    assert len(result['validation_errors']) == 1
    assert len(result['judgments']) == 1


def test_upload_still_allows_identity_and_completeness_checks_not_internal_field_edits():
    b, raw, t, p = fixture(); s = validate_action_scope(b, raw)
    q = questions(t, p); row = deepcopy(q['judgments'][0])
    row.update(id='upload_q', target_id='attachment', operation_id='upload', check_id='file',
               dimension='FILE_IDENTITY', question='Is the required original attachment supplied?')
    row['expected'] = {'value': 'original attachment', 'statement': 'Use the required original.',
                       'basis': 'EXPLICIT', 'source_refs': [t]}
    q['judgments'] = [row]
    assert not validate_scoped_questions(b, s, q)['validation_errors']
    row['dimension'] = 'FIELD_VALUE'
    assert validate_scoped_questions(b, s, q)['validation_errors']


def test_preserve_and_submit_have_their_own_narrow_dimensions():
    b, raw, t, _ = fixture()
    op = raw['targets'][0]['operations'][0]
    op['type'] = 'PRESERVE'; op['checks'] = [dict(op['checks'][0], dimension='UNCHANGED')]
    assert 'fill' in validate_action_scope(b, raw)['operations']
    op['type'] = 'SUBMIT'; op['checks'][0]['dimension'] = 'SUBMISSION_STATE'
    assert 'fill' in validate_action_scope(b, raw)['operations']
    op['checks'][0]['dimension'] = 'FIELD_VALUE'
    assert 'fill' not in validate_action_scope(b, raw)['operations']


def test_invalid_or_changed_sources_cannot_be_used_for_question_stage():
    b, raw, _, _ = fixture(); s = validate_action_scope(b, raw)
    b['sources']['policy']['observed_text'] += ' changed'
    with pytest.raises(ValueError): question_packet(b, s)


def test_resource_limits_are_explicit_and_do_not_silently_drop_checks():
    b, raw, _, _ = fixture()
    with pytest.raises(ValueError, match='Target budget'): validate_action_scope(b, raw, max_targets=1)
    with pytest.raises(ValueError, match='Check budget'): validate_action_scope(b, raw, max_checks=1)
    with pytest.raises(ValueError): scope_packet(b, max_targets=True)


def test_runner_passes_only_program_validated_scope_to_second_model_call(tmp_path, monkeypatch):
    import tools.run_action_scoped_discovery as runner
    b, raw, t, p = fixture()
    raw['targets'][1]['operations'][0]['checks'][0]['dimension'] = 'FIELD_VALUE'
    calls = []
    def factory(*args):
        def model(prompt, packet, role):
            calls.append(role)
            if len(calls) == 1: return raw
            assert 'upload' not in packet['validated_scope']['operations']
            assert 'file' not in packet['validated_scope']['checks']
            return questions(t, p)
        return model
    monkeypatch.setattr(runner, 'ModelJSON', factory)
    source = tmp_path / 'sources.json'; source.write_text(json.dumps(b))
    scope, result = runner.run(source, tmp_path / 'result')
    assert len(calls) == 2 and scope['validation_errors']
    assert len(result['judgments']) == 2
    execution = json.loads((tmp_path / 'result/execution.json').read_text())
    assert execution['stage'] == 'QUESTIONS_VALIDATED' and execution['model_calls'] == 2


def test_runner_stops_before_question_call_when_no_authorized_check_survives(tmp_path, monkeypatch):
    import tools.run_action_scoped_discovery as runner
    b, raw, _, _ = fixture(); raw['targets'] = [raw['targets'][2]]
    calls = []
    def factory(*args):
        def model(prompt, packet, role):
            calls.append(role); return raw
        return model
    monkeypatch.setattr(runner, 'ModelJSON', factory)
    source = tmp_path / 'sources.json'; source.write_text(json.dumps(b))
    with pytest.raises(ValueError, match='No validated check scope'):
        runner.run(source, tmp_path / 'result')
    assert len(calls) == 1


@pytest.mark.parametrize('value', [{'first': 'K42', 'second': 'K43'}, ['first.docx', 'second.docx'], 0, False])
def test_direct_check_preserves_structured_expected_values_without_forcing_string(value):
    b, raw, t, p = fixture(); s = validate_action_scope(b, raw); q = questions(t, p)
    q['judgments'][0]['expected']['value'] = value
    result = validate_scoped_questions(b, s, q)
    assert not result['validation_errors']
    assert result['judgments'][0]['expected']['value'] == value


@pytest.mark.parametrize('value', [None, '', [], {}, float('nan')])
def test_empty_or_nonfinite_expected_value_does_not_become_a_valid_direct_check(value):
    b, raw, t, p = fixture(); s = validate_action_scope(b, raw); q = questions(t, p)
    q['judgments'][0]['expected']['value'] = value
    result = validate_scoped_questions(b, s, q)
    assert len(result['validation_errors']) == 1
