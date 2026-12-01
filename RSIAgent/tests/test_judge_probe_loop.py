import hashlib
import json
from pathlib import Path

from mam.judge_probe_loop import ReadOnlyObservationSession, run_judge_probe


def _session(tmp_path):
    run = tmp_path / 'run'
    step = run / 'iter_1'
    step.mkdir(parents=True)
    source = tmp_path / 'final.txt'
    source.write_text('Status: pending\n')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (step / 'turn.txt').write_text(json.dumps({'program': {
        'code': "import hashlib\nfrom pathlib import Path\n"
                "print(hashlib.sha256(Path('final.txt').read_bytes()).hexdigest())"}}))
    trace = step / 'trace.txt'
    trace.write_text(digest + '\n')
    discovered = {'initial_asset_0': {
        'kind': 'attested_initial_asset', 'provenance': str(source),
        'sha256': digest, 'witness_path': str(trace),
        'witness_sha256': hashlib.sha256(trace.read_bytes()).hexdigest()}}
    return ReadOnlyObservationSession(
        run=run, discovered=discovered, output=tmp_path / 'probe_output',
        cutoff_iteration=1)


def test_probe_model_selects_observation_then_judge_uses_direct_quote(tmp_path):
    session = _session(tmp_path)
    calls = []

    def judge(prompt, packet, role, images):
        calls.append(role)
        assert packet['stated_basis'] == ['Actor says status was approved.']
        assert packet['basis_gaps'] == ['Read the saved file.']
        if role == 'egpst_judge_initial':
            return {'status': 'UNKNOWN', 'next_check': 'What is the saved status?',
                    'criteria': [{'id': 'saved_status',
                        'text': 'Saved status is approved',
                        'status': 'UNKNOWN', 'evidence_refs': []}]}
        return {'status': 'REFUTED', 'next_check': None,
                'remaining_unknowns': [],
                'criteria': [{'id': 'saved_status',
                    'text': 'Saved status is approved',
                    'status': 'REFUTED', 'evidence_refs': [{'observation_id':
                    packet['direct_observations'][0]['observation_id'],
                    'quote': 'Status: pending'}]}]}

    def probe(prompt, packet, role, images):
        calls.append(role)
        assert packet['judge_check'] == 'What is the saved status?'
        return {'action': {'name': 'read_source',
                           'source_ref': 'initial_asset_0'}}

    result = run_judge_probe(
        claim='The saved status is approved.', original_task='Save approved.',
        verifier_record='Actor says it was approved.', session=session,
        judge_model=judge, probe_model=probe, max_probes=2,
        stated_basis=['Actor says status was approved.'],
        basis_gaps=['Read the saved file.'])
    assert result['status'] == 'REFUTED'
    assert calls == ['egpst_judge_initial', 'egpst_probe_action',
                     'egpst_judge_update']
    assert result['rounds'][0]['observation']['source_binding']['valid']
    assert result['rounds'][0]['judge_decision']['basis'] == (
        'model_assessment_of_bound_observations')


def test_unanchored_judge_verdict_stays_unknown(tmp_path):
    session = _session(tmp_path)

    def judge(prompt, packet, role, images):
        if role == 'egpst_judge_initial':
            return {'status': 'SUPPORTED', 'next_check': 'Check the saved file',
                    'criteria': [{'id': 'saved_status',
                        'text': 'Saved status is approved',
                        'status': 'UNKNOWN', 'evidence_refs': []}]}
        return {'status': 'SUPPORTED', 'next_check': None,
                'remaining_unknowns': [],
                'criteria': [{'id': 'saved_status',
                    'text': 'Saved status is approved',
                    'status': 'SUPPORTED', 'evidence_refs': [{'observation_id':
                    packet['direct_observations'][0]['observation_id'],
                    'quote': 'Status: approved'}]}]}

    def probe(prompt, packet, role, images):
        return {'action': {'name': 'read_source',
                           'source_ref': 'initial_asset_0'}}

    result = run_judge_probe(
        claim='The saved status is approved.', original_task='Save approved.',
        verifier_record='Actor says it was approved.', session=session,
        judge_model=judge, probe_model=probe, max_probes=1)
    assert result['status'] == 'UNKNOWN'


def test_probe_cannot_read_unlisted_path(tmp_path):
    session = _session(tmp_path)
    try:
        session.observe({'name': 'read_source', 'source_ref': '/etc/passwd'})
    except ValueError:
        pass
    else:
        raise AssertionError('Probe accessed an unlisted path')


def test_composite_claim_cannot_pass_with_one_unknown_part(tmp_path):
    session = _session(tmp_path)
    frozen = [
        {'id': 'file_state', 'text': 'File says pending',
         'status': 'UNKNOWN', 'evidence_refs': []},
        {'id': 'approval', 'text': 'Approval is effective',
         'status': 'UNKNOWN', 'evidence_refs': []},
    ]

    def judge(prompt, packet, role, images):
        if role == 'egpst_judge_initial':
            return {'status': 'UNKNOWN', 'next_check': 'Read file', 'criteria': frozen}
        return {'status': 'SUPPORTED', 'next_check': None,
                'remaining_unknowns': ['Effective approval is not shown'],
                'criteria': [
                    {**frozen[0], 'status': 'SUPPORTED',
                     'evidence_refs': [{'observation_id':
                         packet['direct_observations'][0]['observation_id'],
                         'quote': 'Status: pending'}]},
                    frozen[1]]}

    def probe(prompt, packet, role, images):
        return {'action': {'name': 'read_source',
                           'source_ref': 'initial_asset_0'}}

    result = run_judge_probe(
        claim='File says pending and approval is effective.',
        original_task='Inspect approval.', verifier_record='Verifier says yes.',
        session=session, judge_model=judge, probe_model=probe, max_probes=1)
    assert result['status'] == 'UNKNOWN'
    assert result['rounds'][0]['judge_decision']['criteria'][1]['status'] == 'UNKNOWN'


def test_model_chosen_history_search_is_a_lead_and_excludes_future_messages(tmp_path):
    run = tmp_path / 'history_run'
    run.mkdir()
    verifier_text = 'The comparison date used for this task is disputed.'
    (run / 'transcript.json').write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'TASK:\nCheck the document.'},
        {'role': 'assistant', 'content': 'I used October 11 as the date.'},
        {'role': 'user', 'content': 'Verifier: ' + verifier_text},
        {'role': 'user', 'content': 'Later answer: October 11 was wrong.'},
    ]}))
    session = ReadOnlyObservationSession(
        run=run, discovered={}, output=tmp_path / 'history_probe',
        cutoff_iteration=2, verifier_text=verifier_text)
    target = 'October 11 might not apply to this task.'

    def judge(_prompt, packet, role, _images):
        criteria = [{'id': 'p1', 'text': target, 'status': 'UNKNOWN',
                     'evidence_refs': []}]
        if role == 'egpst_judge_initial':
            assert packet['fixed_criteria'] == [{'id': 'p1', 'text': target}]
            return {'criteria': criteria, 'status': 'UNKNOWN',
                    'next_check': 'Where did October 11 come from?'}
        observed = packet['direct_observations'][0]
        return {'criteria': [{**criteria[0], 'status': 'SUPPORTED',
                             'evidence_refs': [{'observation_id':
                                 observed['observation_id'], 'quote': 'October 11'}]}],
                'status': 'SUPPORTED', 'next_check': None,
                'remaining_unknowns': []}

    def probe(_prompt, packet, _role, _images):
        assert packet['source_catalog'][0]['actions'] == ['search_history']
        return {'action': {'name': 'search_history',
                           'source_ref': 'same_run_transcript',
                           'query': 'October 11'}}

    result = run_judge_probe(
        claim=target, original_task='Check the document.',
        verifier_record=verifier_text, session=session,
        judge_model=judge, probe_model=probe, max_probes=1,
        fixed_criteria=[{'id': 'p1', 'text': target}])
    assert result['status'] == 'UNKNOWN'
    observation = result['rounds'][0]['observation']
    assert observation['source_binding']['valid']
    assert observation['evidence_grade'] == 'lead'
    assert 'Later answer' not in observation['text']
    assert 'I used October 11' in observation['text']
    assert result['rounds'][0]['judge_decision']['criteria'][0]['status'] == 'UNKNOWN'
