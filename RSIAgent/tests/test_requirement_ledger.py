"""Meaningful boundaries for source logic, coverage, and archived evidence."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json

import pytest

from mam.requirement_evidence import read_public_artifact
from mam.requirement_history import read_run_observations
from mam.requirement_ledger import (ArtifactEvidence, RequirementLedger,
                                    Source, ledger_from_json, locate_quote)
from mam.requirement_validator import audit_coverage, coverage_packet
from mam.requirement_review import review_artifacts


def _row(identity, quote, *, kind='OBLIGATION'):
    return {'id': identity, 'kind': kind, 'target': identity,
            'predicate': quote, 'evidence_needed': 'Read final artifact',
            'source_refs': [{'source_id': 'task_instruction', 'quote': quote}]}


def test_or_and_conditional_do_not_turn_each_alternative_into_a_duty():
    source = Source('task_instruction', 'Choose email or SMS. If registered, verify address.')
    raw = {'requirements': [
        _row('email', 'email'), _row('sms', 'SMS'),
        _row('registered', 'registered', kind='CONDITION'),
        _row('address', 'verify address')],
        'relations': [
            {'id': 'channel', 'kind': 'OR', 'members': ['email', 'sms'],
             'source_refs': [{'source_id': 'task_instruction', 'quote': 'email or SMS'}]},
            {'id': 'conditional_address', 'kind': 'IF',
             'members': ['registered', 'address'],
             'source_refs': [{'source_id': 'task_instruction',
                              'quote': 'If registered, verify address'}]}]}
    ledger = ledger_from_json('t', 'run', [source], raw)
    ledger.requirements['email'].status = 'SATISFIED'
    ledger.requirements['sms'].status = 'VIOLATED'
    ledger.requirements['registered'].status = 'VIOLATED'  # guard is false
    ledger.requirements['address'].status = 'UNKNOWN'
    assert ledger.logical_state() == 'SATISFIED'
    assert ledger.serialize()['task_completion_claim_allowed'] is False
    ledger.requirements['registered'].status = 'SATISFIED'
    assert ledger.logical_state() == 'UNKNOWN'


def test_ledger_rejects_invented_source_and_duplicate_quote():
    source = Source('task_instruction', 'Save report. Save report.')
    raw = {'requirements': [_row('R1', 'Use red font')], 'relations': []}
    with pytest.raises(ValueError, match='Source quote'):
        ledger_from_json('t', 'run', [source], raw)
    raw['requirements'][0]['source_refs'][0]['quote'] = 'Save report.'
    with pytest.raises(ValueError, match='exactly once'):
        ledger_from_json('t', 'run', [source], raw)
    raw['requirements'][0]['source_refs'][0].update(start=0, end=12)
    ledger_from_json('t', 'run', [source], raw)


def test_unreviewed_original_passage_keeps_coverage_unknown():
    source = Source('task_instruction', 'Make a title.\nInclude an explanation.')
    ledger = ledger_from_json('t', 'run', [source], {
        'requirements': [_row('R1', 'Make a title.')], 'relations': []})
    units = coverage_packet(ledger)['units']
    review = {'unit_reviews': [{'unit_id': units[0]['id'], 'kind': 'REQUIREMENT',
                                'requirement_ids': ['R1'], 'reason': 'mapped'}],
              'missing_requirements': [], 'unsupported_requirements': [],
              'relation_issues': []}
    audit = audit_coverage(ledger, review)
    assert audit['state'] == 'UNKNOWN'
    assert any(row['kind'] == 'unreviewed_source_unit' for row in audit['issues'])
    ledger.requirements['R1'].status = 'SATISFIED'
    assert ledger.serialize()['task_completion_claim_allowed'] is False


def test_unit_review_cannot_claim_an_unrelated_requirement_covers_a_passage():
    source = Source('task_instruction', 'Make a title.\nInclude an explanation.')
    ledger = ledger_from_json('t', 'run', [source], {
        'requirements': [_row('R1', 'Make a title.')], 'relations': []})
    units = coverage_packet(ledger)['units']
    review = {'unit_reviews': [
        {'unit_id': units[0]['id'], 'kind': 'REQUIREMENT',
         'requirement_ids': ['R1'], 'reason': 'title'},
        {'unit_id': units[1]['id'], 'kind': 'REQUIREMENT',
         'requirement_ids': ['R1'], 'reason': 'claimed same requirement'}],
        'missing_requirements': [], 'unsupported_requirements': [],
        'relation_issues': []}
    audit = audit_coverage(ledger, review)
    assert audit['state'] == 'UNKNOWN'
    assert any(issue['kind'] == 'unanchored_unit_mapping' for issue in audit['issues'])


def test_unconfirmed_historical_copy_and_partial_search_stay_unknown():
    source = Source('task_instruction', 'Include chart.')
    row = _row('R1', 'Include chart.')
    ledger = ledger_from_json('t', 'archived_run', [source],
                              {'requirements': [row], 'relations': []})
    basis = dict(id='E1', run_id='archived_run', path='/archive/report.pptx',
                 sha256='a' * 64, method='pptx_read', scope='one slide',
                 observed_text='No chart on slide 1', provenance='reconstructed',
                 target='R1')
    evidence = ArtifactEvidence(**basis, complete_for_predicate=False,
                                original_submission_confirmed=False)
    assert ledger.bind('R1', evidence, assessment='VIOLATED',
                       evidence_quote='No chart on slide 1', reason='Only one slide checked') == 'UNKNOWN'
    assert ledger.serialize()['evidence'][0]['run_id'] == 'archived_run'


def test_pptx_reader_keeps_slide_and_object_boundaries(tmp_path: Path):
    path = tmp_path / 'quiz.pptx'
    xml = ('<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
           'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
           '<p:sp><a:t>Physics Quiz</a:t></p:sp>'
           '<p:sp><a:t>A) Force</a:t></p:sp></p:sld>')
    with ZipFile(path, 'w') as archive:
        archive.writestr('ppt/slides/slide1.xml', xml)
    reading = read_public_artifact(path)
    assert reading['read_complete']
    assert len(reading['elements']) == 2
    assert reading['elements'][0]['text'] == 'Physics Quiz'
    assert reading['elements'][1]['text'] == 'A) Force'
    assert 'slide1.xml#object2' in reading['observed_text']


def test_evidence_review_binds_confirmed_quote_but_rejects_unconfirmed_copy():
    source = Source('task_instruction', 'Include the title Physics Quiz.')
    ledger = ledger_from_json('t', 'run', [source], {
        'requirements': [_row('R1', 'Include the title Physics Quiz.')], 'relations': []})
    reading = {'path': '/archive/report.pptx', 'sha256': 'a' * 64,
               'method': 'pptx_text', 'scope': 'all_slides', 'read_complete': True,
               'observed_text': '[slide1] Physics Quiz', 'original_submission_confirmed': False}

    def model(_prompt, _packet, _role):
        return {'reviews': [{'id': 'R1', 'state': 'SATISFIED',
                             'artifact_index': 0, 'evidence_quote': 'Physics Quiz',
                             'complete_for_predicate': True, 'reason': 'Title text appears'}]}

    review_artifacts(ledger, [reading], model)
    assert ledger.requirements['R1'].status == 'UNKNOWN'
    reading['original_submission_confirmed'] = True
    ledger = ledger_from_json('t', 'run', [source], {
        'requirements': [_row('R1', 'Include the title Physics Quiz.')], 'relations': []})
    review_artifacts(ledger, [reading], model)
    assert ledger.requirements['R1'].status == 'SATISFIED'


def test_same_run_history_records_reversal_without_certifying_final_state(tmp_path: Path):
    run = tmp_path / 'run_1'
    (run / 'iter_02').mkdir(parents=True)
    (run / 'iter_03').mkdir()
    first = run / 'iter_02' / 'trace.txt'
    last = run / 'iter_03' / 'trace.txt'
    first.write_text('The application was submitted and a receipt appeared.')
    last.write_text('The application was withdrawn; final status is not submitted.')
    rows = [
        {'kind': 'actor_tool_output', 'path': 'iter_02/trace.txt',
         'quote': 'receipt appeared', 'sha256': sha256(first.read_bytes()).hexdigest()},
        {'kind': 'terminal_observation', 'path': 'iter_03/trace.txt',
         'quote': 'final status is not submitted',
         'sha256': sha256(last.read_bytes()).hexdigest()},
    ]
    observations = read_run_observations(run, rows)
    source = Source('task_instruction', 'Submit the application.')
    ledger = ledger_from_json('t', run.name, [source], {
        'requirements': [_row('R1', 'Submit the application.')], 'relations': []})

    def model(_prompt, packet, _role):
        assert len(packet['run_observations']) == 2
        return {'reviews': [], 'observation_leads': [
            {'id': 'R1', 'observation_index': 1,
             'evidence_quote': 'final status is not submitted',
             'next_check': 'Read an attested terminal snapshot',
             'reason': 'Later tool output contradicts the earlier receipt.'}]}

    result = review_artifacts(ledger, [], model, observations)
    assert ledger.requirements['R1'].status == 'UNKNOWN'
    assert result['observation_leads'][0]['status_effect'] == 'none_history_lead_only'
    verifier = run / 'iter_03' / 'verify2.json'
    verifier.write_text(json.dumps({'transcript': [
        {'role': 'assistant', 'content': 'read_browser_state()'},
        {'role': 'user', 'content': 'PROGRAM OUTPUT (exit 0): {"submitted":true}'},
        {'role': 'assistant', 'content': 'read_browser_state()'},
        {'role': 'user', 'content': 'PROGRAM OUTPUT (exit 0): {"submitted":false}'}]}))
    direct = {'kind': 'verifier_tool_output', 'path': 'iter_03/verify2.json',
              'quote': '"submitted":false', 'state_key': 'submitted',
              'probe_quote': 'read_browser_state()',
              'terminal_state_attested': True, 'scope': 'final_browser_state',
              'sha256': sha256(verifier.read_bytes()).hexdigest()}
    final = read_run_observations(run, [direct])[0]
    assert final['is_final_state_proof'] is True
    assert '"submitted":true' not in final['excerpt']
    direct['path'] = 'iter_02/verify2.json'
    with pytest.raises((ValueError, FileNotFoundError)):
        read_run_observations(run, [direct])
    rows[1]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='hash'):
        read_run_observations(run, rows)
    rows[1]['path'] = '../outside/trace.txt'
    with pytest.raises((ValueError, FileNotFoundError)):
        read_run_observations(run, rows)


def test_confirmed_terminal_state_can_bind_but_unconfirmed_cannot(tmp_path: Path):
    source = Source('task_instruction', 'Submit the application.')
    raw = {'requirements': [_row('R1', 'Submit the application.')], 'relations': []}
    path = tmp_path / 'terminal_state.json'
    path.write_text('{"submitted": false}')
    reading = read_public_artifact(path)
    reading.update(evidence_kind='terminal_state', terminal_state_confirmed=False,
                   original_submission_confirmed=False)

    def model(_prompt, _packet, _role):
        return {'reviews': [{'id': 'R1', 'artifact_index': 0,
                             'state': 'VIOLATED', 'evidence_quote': '"submitted": false',
                             'complete_for_predicate': True, 'reason': 'Final state is unsigned.'}]}

    ledger = ledger_from_json('t', 'run', [source], raw)
    review_artifacts(ledger, [reading], model)
    assert ledger.requirements['R1'].status == 'UNKNOWN'
    reading['terminal_state_confirmed'] = True
    ledger = ledger_from_json('t', 'run', [source], raw)
    review_artifacts(ledger, [reading], model)
    assert ledger.requirements['R1'].status == 'VIOLATED'

    def optimistic_model(_prompt, _packet, _role):
        return {'reviews': [{'id': 'R1', 'artifact_index': 0,
                             'state': 'SATISFIED', 'evidence_quote': '"submitted": false',
                             'complete_for_predicate': True,
                             'reason': 'Incorrect broad completion inference.'}]}

    ledger = ledger_from_json('t', 'run', [source], raw)
    review_artifacts(ledger, [reading], optimistic_model)
    assert ledger.requirements['R1'].status == 'UNKNOWN'


def test_shadow_runner_accepts_same_run_terminal_state_and_history(tmp_path: Path,
                                                                    monkeypatch):
    from tools import run_requirement_ledger_shadow as shadow

    run = tmp_path / 'run_1'
    (run / 'iter_01').mkdir(parents=True)
    (run / 'transcript.json').write_text(json.dumps({
        'messages': [{'role': 'user', 'content': 'TASK:\nSubmit the application.'}]}))
    state = run / 'terminal_state.json'
    state.write_text('{"submitted": false}')
    initial = tmp_path / 'packet.txt'
    initial.write_text('Original applicant information')
    initial_hash = sha256(initial.read_bytes()).hexdigest()
    trace = run / 'iter_01' / 'trace.txt'
    trace.write_text('The submission button was clicked, but no receipt appeared.\n'
                     f'ORIGINAL_HASH packet.txt {initial_hash}')
    trace_hash = sha256(trace.read_bytes()).hexdigest()
    verifier = run / 'iter_01' / 'verify2.json'
    verifier.write_text('{"verdict":"VERDICT: PASS"}')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({
        'task_id': 't', 'run_id': run.name, 'run': str(run),
        'terminal_states': [{'path': str(state), 'run_id': run.name,
                             'archived_original_sha256': sha256(state.read_bytes()).hexdigest(),
                             'terminal_state_attested': True,
                             'provenance': 'same_run_terminal_getter'}],
        'initial_assets': [{'path': str(initial), 'source_run_id': run.name,
                            'archived_initial_sha256': initial_hash,
                            'initial_file_attested': True, 'designated_by': 'application',
                            'provenance': 'same_run_setup',
                            'same_run_hash_witness': {
                                'path': 'iter_01/trace.txt', 'sha256': trace_hash,
                                'quote': f'ORIGINAL_HASH packet.txt {initial_hash}'}}],
        'run_observations': [{'kind': 'actor_tool_output', 'path': 'iter_01/trace.txt',
                              'quote': 'no receipt appeared',
                              'sha256': trace_hash},
                             {'kind': 'verifier_claim', 'path': 'iter_01/verify2.json',
                              'quote': 'VERDICT: PASS',
                              'sha256': sha256(verifier.read_bytes()).hexdigest()}]}))

    def extract(_task_id, _run_id, sources, _model):
        ledger = ledger_from_json('t', run.name, sources, {
            'requirements': [_row('R1', 'Submit the application.')], 'relations': []})
        return ledger, {}, {}

    class FakeModel:
        def __init__(self, *_args):
            pass

        def __call__(self, _prompt, data, _role):
            assert data['task_sources'][0]['text'] == 'Submit the application.'
            return {'reviews': [{'id': 'R1', 'artifact_index': 0,
                                 'state': 'VIOLATED', 'evidence_quote': '"submitted": false',
                                 'complete_for_predicate': True,
                                 'reason': 'Terminal getter says not submitted.'}],
                    'observation_leads': [{'id': 'R1', 'observation_index': 0,
                                           'evidence_quote': 'no receipt appeared',
                                           'next_check': 'Inspect final application state',
                                           'reason': 'No receipt was seen.'}],
                    'step_hypotheses': [{'id': 'R1', 'observation_index': 0,
                                         'step_quote': 'no receipt appeared',
                                         'terminal_artifact_index': 0,
                                         'terminal_quote': '"submitted": false',
                                         'mechanism': 'Submission did not persist.',
                                         'next_check': 'Check the application action.'}]}

    monkeypatch.setattr(shadow, 'extract_ledger', extract)
    monkeypatch.setattr(shadow, 'ModelJSON', FakeModel)
    output = tmp_path / 'output'
    summary = shadow.run(manifest, output, model='unused', backend='codex_relay')
    ledger = json.loads((output / 'requirement_ledger.json').read_text())
    review = json.loads((output / 'evidence_review.json').read_text())
    assert summary['confirmed_terminal_states'] == 1
    assert summary['history_observations'] == 2
    assert summary['initial_assets'] == 1
    assert ledger['requirements'][0]['status'] == 'VIOLATED'
    assert review['observation_leads'][0]['status_effect'] == 'none_history_lead_only'
    assert review['step_hypotheses'][0]['causal_status'] == 'UNRESOLVED_EVIDENCE_LINK'
    assert review['verifier_conflicts'][0]['requirement_id'] == 'R1'
    assert json.loads((output / 'initial_asset_readings.json').read_text())[0][
        'initial_asset_confirmed'] is True
