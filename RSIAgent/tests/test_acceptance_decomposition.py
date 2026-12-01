"""Candidate provenance, unresolved applicability and original logic boundaries."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json

import pytest

from mam.acceptance_decomposition import decompose_acceptance, validate_acceptance_candidates
from mam.acceptance_evidence import read_acceptance_artifact
from mam.requirement_ledger import Source


TASK = 'Restyle the new pages to match the supplied deck. Keep old pages unchanged.'


def _sources():
    # Deliberately repeated values, disambiguated by the actual object location.
    assets = {'initial_0': {'role': 'initial_asset', 'path': '/source.pptx',
        'sha256': 'a' * 64, 'scope': 'objects', 'read_complete': True,
        'elements': [{'location': 'object:1', 'text': 'linked true'},
                     {'location': 'object:2', 'text': 'linked true'}],
        'observed_text': '[object:1] linked true\n[object:2] linked true'},
        'final_0': {'role': 'final_artifact', 'path': '/final.pptx',
        'sha256': 'b' * 64, 'scope': 'objects', 'read_complete': True,
        'elements': [{'location': 'object:1', 'text': 'linked false'}],
        'observed_text': '[object:1] linked false'}}
    sources = [Source('task_instruction', TASK)] + [
        Source(k, v['observed_text'], v['role'], v['path']) for k, v in assets.items()]
    return sources, assets


def _raw():
    return {'requirements': [{'id': 'r1', 'kind': 'OBLIGATION',
        'basis_type': 'INFERRED', 'target': 'New reference objects',
        'predicate': 'Consider preserving reference interaction behavior',
        'evidence_needed': 'Read object relationships and establish applicability',
        'task_scope_quote': 'Restyle the new pages to match the supplied deck.',
        'source_refs': [{'source_id': 'initial_0', 'location': 'object:2', 'quote': 'linked true'}],
        'derivation': 'The reference has this behavior; compare its relevance to matching.',
        'applicability_questions': ['Does the requested matching include interaction?'],
        'alternative_interpretations': ['Matching may concern only visual styling.']}],
        'relations': [], 'limitations': []}


def test_reference_candidates_remain_unresolved_and_quote_location_is_exact():
    sources, assets = _sources()
    result = validate_acceptance_candidates('t', 'run', sources, assets, _raw())
    row = result['items'][0]
    assert row['basis_type'] == 'INFERRED'
    assert row['status'] == row['applicability'] == 'UNKNOWN'
    ref = row['source_refs'][0]
    assert ref['start'] == assets['initial_0']['observed_text'].rindex('linked true')
    assert result['completion_claim_allowed'] is False
    assert result['coverage']['state'] == 'UNKNOWN'
    assert result['semantic_support_verified'] is False


def test_displayed_record_locations_are_accepted_without_claiming_field_semantics():
    sources, assets = _sources()
    raw = _raw()
    raw['requirements'][0]['source_refs'][0]['location'] = '[object:2].property'
    result = validate_acceptance_candidates('t', 'run', sources, assets, raw)
    ref = result['items'][0]['source_refs'][0]
    assert sources[1].text[ref['start']:ref['end']] == 'linked true'
    assert 'location' not in ref  # Only the validated raw-source span is authoritative.
    raw['requirements'][0]['source_refs'][0]['location'] = '[nonexistent].property'
    with pytest.raises(ValueError, match='does not match'):
        validate_acceptance_candidates('t', 'run', sources, assets, raw)


@pytest.mark.parametrize('mutation,match', [
    ('unanchored', 'Quote does not match'),
    ('inferred_no_assets', 'INFERRED item needs'),
    ('final_only', 'INFERRED item needs'),
    ('explicit_asset_only', 'EXPLICIT item lacks'),
    ('no_scope', 'Source quote'),
    ('no_question', 'INFERRED item needs'),
    ('resolved', 'cannot score'),
])
def test_unsupported_candidates_cannot_be_promoted(mutation, match):
    sources, assets = _sources()
    raw = _raw()
    row = raw['requirements'][0]
    if mutation == 'unanchored': row['source_refs'][0]['quote'] = 'invented value'
    if mutation == 'inferred_no_assets':
        row['source_refs'] = [{'source_id': 'task_instruction', 'quote': TASK}]
    if mutation == 'final_only':
        row['source_refs'] = [{'source_id': 'final_0', 'location': 'object:1', 'quote': 'linked false'}]
    if mutation == 'explicit_asset_only': row['basis_type'] = 'EXPLICIT'
    if mutation == 'no_scope': row['task_scope_quote'] = 'Use a particular format.'
    if mutation == 'no_question': row['applicability_questions'] = []
    if mutation == 'resolved': row['status'] = 'VIOLATED'
    with pytest.raises(ValueError, match=match):
        validate_acceptance_candidates('t', 'run', sources, assets, raw)


def test_extraction_sees_actual_artifact_content_and_never_prior_verdicts():
    _, assets = _sources()
    calls = []

    def model(prompt, packet, role):
        calls.append(packet)
        assert packet['task_instruction'] == TASK
        assert packet['artifact_sources'][0]['observed_text'].endswith('linked true')
        assert packet['artifact_sources'][1]['observed_text'].endswith('linked false')
        assert set(packet) == {'task_id', 'run_id', 'task_instruction', 'artifact_sources'}
        return _raw()

    result, _, _ = decompose_acceptance('t', 'run', TASK, assets, model)
    assert len(calls) == 1
    assert result['items'][0]['basis_type'] == 'INFERRED'


def test_or_and_guard_relationships_are_preserved_and_cycles_rejected():
    task = 'Use email or SMS. If registered, verify address.'
    source = Source('task_instruction', task)
    rows = []
    for identity, text, kind in [('mail', 'email', 'OBLIGATION'), ('sms', 'SMS', 'OBLIGATION'),
                                  ('guard', 'registered', 'CONDITION'), ('address', 'verify address', 'OBLIGATION')]:
        rows.append({'id': identity, 'kind': kind, 'basis_type': 'EXPLICIT',
                     'target': identity, 'predicate': text, 'evidence_needed': 'Read source',
                     'source_refs': [{'source_id': 'task_instruction', 'quote': text}],
                     'task_scope_quote': task})
    relations = [{'id': 'either', 'kind': 'OR', 'members': ['mail', 'sms'],
                  'source_refs': [{'source_id': 'task_instruction', 'quote': 'email or SMS'}]},
                 {'id': 'condition', 'kind': 'IF', 'members': ['guard', 'address'],
                  'source_refs': [{'source_id': 'task_instruction', 'quote': 'If registered, verify address'}]}]
    raw = {'requirements': rows, 'relations': relations}
    result = validate_acceptance_candidates('t', 'run', [source], {}, raw)
    assert [r['kind'] for r in result['relations']] == ['OR', 'IF']
    circular = deepcopy(raw)
    circular['relations'][0]['members'] = ['either', 'mail']
    with pytest.raises(ValueError, match='Cyclic'):
        validate_acceptance_candidates('t', 'run', [source], {}, circular)


def _pptx(path):
    p = 'http://schemas.openxmlformats.org/presentationml/2006/main'
    a = 'http://schemas.openxmlformats.org/drawingml/2006/main'
    r = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    rel = 'http://schemas.openxmlformats.org/package/2006/relationships'
    # Physical names are intentionally not page order.
    with ZipFile(path, 'w') as z:
        z.writestr('ppt/presentation.xml', f'<p:presentation xmlns:p="{p}" xmlns:r="{r}"><p:sldIdLst><p:sldId r:id="b"/><p:sldId r:id="a"/></p:sldIdLst></p:presentation>')
        z.writestr('ppt/_rels/presentation.xml.rels', f'<Relationships xmlns="{rel}"><Relationship Id="a" Target="slides/slide2.xml"/><Relationship Id="b" Target="/ppt/slides/slide8.xml"/></Relationships>')
        for number, text, link in [(8, 'Reference', '<a:hlinkClick r:id="url"/>'), (2, 'New', '')]:
            z.writestr(f'ppt/slides/slide{number}.xml', f'<p:sld xmlns:p="{p}" xmlns:a="{a}" xmlns:r="{r}"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:rPr u="sng" sz="900"><a:solidFill><a:srgbClr val="0000FF"/></a:solidFill>{link}</a:rPr><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>')
        z.writestr('ppt/slides/_rels/slide8.xml.rels', f'<Relationships xmlns="{rel}"><Relationship Id="url" Target="https://example.org/paper" TargetMode="External" Type="{r}/hyperlink"/></Relationships>')


def test_pptx_inventory_reads_real_page_order_and_object_properties_without_mutation(tmp_path):
    path = tmp_path / 'sample.pptx'
    _pptx(path)
    before = path.read_bytes()
    reading = read_acceptance_artifact(path)
    assert reading['sha256'] == sha256(before).hexdigest()
    assert path.read_bytes() == before
    assert reading['read_complete'] is True
    assert '"slide_count":2' in reading['elements'][0]['text']
    first = next(x for x in reading['elements'] if x['location'] == 'slide:1/object:1')
    second = next(x for x in reading['elements'] if x['location'] == 'slide:2/object:1')
    assert 'Reference' in first['text'] and 'https://example.org/paper' in first['text']
    assert 'New' in second['text'] and '"explicit_hyperlinks":[]' in second['text']
    assert reading['limitations']


def test_non_pptx_reuses_existing_bounded_reader(tmp_path):
    p = tmp_path / 'spec.txt'
    p.write_text('A supplied value: 12 units.')
    reading = read_acceptance_artifact(p)
    assert '12 units' in reading['observed_text']
    assert reading['method'] == 'bounded_local_file_read_v1'


def test_cli_keeps_artifacts_unchanged_and_saves_candidate_sources(tmp_path, monkeypatch):
    from tools import run_acceptance_decomposition_shadow as cli
    initial, final = tmp_path / 'initial.txt', tmp_path / 'final.txt'
    initial.write_text('Reference content')
    final.write_text('Output content')
    config = {'task_id': 't', 'run_id': 'run', 'task_instruction': TASK,
              'initial_assets': [{'path': str(initial), 'designated_by': 'supplied deck'}],
              'final_artifacts': [{'path': str(final)}]}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(config))
    calls = []

    class FakeModel:
        def __init__(self, *args): pass

        def __call__(self, prompt, packet, role):
            calls.append(packet)
            return {'requirements': [{'id': 'r1', 'kind': 'OBLIGATION', 'basis_type': 'EXPLICIT',
                'target': 'old pages', 'predicate': 'Keep old pages unchanged.',
                'evidence_needed': 'Compare before and after', 'task_scope_quote': TASK,
                'source_refs': [{'source_id': 'task_instruction', 'quote': 'Keep old pages unchanged.'}]}],
                'relations': []}

    monkeypatch.setattr(cli, 'ModelJSON', FakeModel)
    output = tmp_path / 'output'
    summary = cli.run(manifest, output, model='test', backend='codex_relay', layout='flat')
    result = json.loads((output / 'candidate_acceptance_items.json').read_text())
    assert summary['explicit'] == 1 and len(calls) == 1
    assert initial.read_text() == 'Reference content' and final.read_text() == 'Output content'
    assert result['sources'][1]['artifact_sha256'] == sha256(initial.read_bytes()).hexdigest()
    assert result['items'][0]['status'] == 'UNKNOWN'
    assert json.loads((output / 'execution.json').read_text())['history_supplied'] is False
    assert (output / 'call_01_input.json').exists()


def test_cli_rejects_score_feedback_before_reading_or_calling_model(tmp_path):
    from tools.run_acceptance_decomposition_shadow import run
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'task_id': 't', 'score': 0.5}))
    with pytest.raises(ValueError, match='Unexpected input fields'):
        run(manifest, tmp_path / 'out', model='test', backend='codex_relay')
