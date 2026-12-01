from pathlib import Path
import hashlib
import json

from mam.bounded_evidence import EvidenceReader, acquire_original_sources
from mam.evidence_context import ContextContract
from mam.evidence_planner import Obligation, normalize_selector, run_verification_loop
from mam.eg_pst import (_value_matches_formula_literals, adjudicate_claim,
                        investigate_claim, search_countermodels)


def test_relation_selects_different_read_only_tools_and_binds_sources(tmp_path: Path):
    first = tmp_path / 'first.txt'
    second = tmp_path / 'second.txt'
    first.write_text('Amount: 18000\n')
    second.write_text('Amount: 18000\n')
    reader = EvidenceReader(tmp_path / 'observations', 'same_run', [first, second])
    obligations = [
        Obligation('field', 'field_value', ({'path': str(first), 'selector': {
            'op': 'number', 'args': [{'op': 'regex',
            'pattern': r'Amount: (\d+)', 'group': 1}]}},),
            'amount', 'source_bytes', 2, 'amount'),
        Obligation('identity', 'bytes_equal',
            ({'path': str(first)}, {'path': str(second)}),
            'two files', 'source_bytes', 5, 'same_bytes'),
    ]
    result = run_verification_loop(obligations, reader,
                                   contract=ContextContract('same_run'))
    assert [(row['plan']['tool'], row['state']) for row in result['records']] == [
        ('hash_compare', 'SUPPORTED'), ('read_field', 'SUPPORTED')]
    assert result['records'][1]['observation']['value'] == 18000
    assert all(row['observation']['source_binding']['valid'] for row in result['records'])


def test_probe_failure_is_not_a_negative_fact(tmp_path: Path):
    file = tmp_path / 'file.txt'
    file.write_text('No amount is present')
    reader = EvidenceReader(tmp_path / 'observations', 'same_run', [file])
    obligation = Obligation('amount', 'field_value', ({'path': str(file),
        'selector': {'op': 'regex', 'pattern': r'Amount: (\d+)', 'group': 1}},),
        'amount', 'source_bytes', 1, 'amount')
    result = run_verification_loop([obligation], reader,
                                   contract=ContextContract('same_run'))
    assert result['records'][0]['state'] == 'PROBE_ERROR'
    assert result['task_completion_judged'] is False


def test_bounded_search_cannot_become_factual_proof():
    formula = {'op': 'var', 'name': 'same_bytes'}
    bounded = search_countermodels(formula, [], {'same_bytes': [True]})
    assert bounded['status'] == 'TRUE_ON_BOUNDED_DOMAIN'
    assert bounded['factual_proof'] is False
    assert adjudicate_claim(formula, [])['status'] == 'UNKNOWN'
    checked = [{'variable': 'same_bytes', 'value': True, 'status': 'SUPPORTED',
                'source': 'observation_1,observation_2', 'quote': 'hashes',
                'provenance_valid': True, 'applicability_valid': True,
                'check_executed': True}]
    assert adjudicate_claim(formula, checked)['status'] == 'SUPPORTED'


def test_claim_integration_uses_actual_probe_not_model_assertion(tmp_path: Path,
                                                              monkeypatch):
    run = tmp_path / 'run_a'
    iteration = run / 'iter_3'
    iteration.mkdir(parents=True)
    (run / 'transcript.json').write_text(json.dumps({
        'messages': [{'role': 'user', 'content': 'TASK:\nCompare the files.'}]}))
    verifier = iteration / 'verify2.json'
    verifier.write_text('The files are identical.')
    files = [tmp_path / 'a.txt', tmp_path / 'b.txt']
    for file in files:
        file.write_text('same content')
    digest = hashlib.sha256(files[0].read_bytes()).hexdigest()
    witness = iteration / 'trace.txt'
    (iteration / 'turn.txt').write_text(json.dumps({'program': {
        'code': "import hashlib\nfrom pathlib import Path\n"
                "print(hashlib.sha256(Path('a.txt').read_bytes()).hexdigest())"}}))
    witness.write_text(digest + '\n')
    witness_digest = hashlib.sha256(witness.read_bytes()).hexdigest()
    manifest = {'run_id': run.name, 'initial_assets': [
        {'path': str(file), 'archived_initial_sha256': digest,
         'same_run_hash_witness': {'path': 'iter_3/trace.txt',
                                   'sha256': witness_digest,
                                   'quote': digest}} for file in files]}
    monkeypatch.setattr('mam.decision_premise_probe.investigate_judgment_basis',
        lambda *args: {'basis_recovery': {'verifier_basis': []},
                       'challenges': []})

    def model_json(prompt, packet, label):
        return {'formula': {'op': 'var', 'name': 'same_bytes'},
                'variables': [{'name': 'same_bytes', 'meaning': 'Same bytes',
                               'dimension': 'source_content', 'evidence': [],
                               'candidate_values': []}],
                'verification_probes': [{
                    'id': 'file_identity', 'variable': 'same_bytes',
                    'dimension': 'source_content', 'relation': 'bytes_equal',
                    'operands': [{'source_ref': 'initial_asset_0'},
                                 {'source_ref': 'initial_asset_1'}]}]}

    result = investigate_claim('The files are identical.', verifier, run,
                               model_json, run_manifest=manifest,
                               evidence_output=tmp_path / 'evidence')
    assert result['status'] == 'SUPPORTED'
    assert result['verification']['records'][0]['plan']['tool'] == 'hash_compare'
    assert result['evidence'][-1]['check_executed'] is True
    assert result['countermodels']['factual_proof'] is False


def test_legacy_initial_asset_without_witness_fields_recovers_computed_hash(tmp_path):
    run = tmp_path / 'archived_run'
    step = run / 'iter_2'
    step.mkdir(parents=True)
    original = tmp_path / 'original.txt'
    original.write_text('Original source')
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    (step / 'turn.txt').write_text(json.dumps({'program': {
        'code': 'import hashlib\nfrom pathlib import Path\n'
                "print(hashlib.sha256(Path('original.txt').read_bytes()).hexdigest())"}}))
    (step / 'trace.txt').write_text(digest + '\n')
    discovered = {'initial_asset_0': {
        'kind': 'attested_initial_asset', 'provenance': str(original),
        'sha256': digest}}
    reader = acquire_original_sources(run, discovered, tmp_path / 'checks', 2)
    assert any(s['method'] == 'fresh_text_read' for s in reader.sources.values())
    assert reader.errors == []


def test_legacy_initial_asset_does_not_accept_echoed_hash(tmp_path):
    run = tmp_path / 'archived_run'
    step = run / 'iter_2'
    step.mkdir(parents=True)
    original = tmp_path / 'original.txt'
    original.write_text('Original source')
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    (step / 'turn.txt').write_text(json.dumps({'program': {'code': f"print('{digest}')"}}))
    (step / 'trace.txt').write_text(digest + '\n')
    discovered = {'initial_asset_0': {
        'kind': 'attested_initial_asset', 'provenance': str(original),
        'sha256': digest}}
    reader = acquire_original_sources(run, discovered, tmp_path / 'checks', 2)
    assert not any(s['method'] == 'fresh_text_read' for s in reader.sources.values())
    assert 'No recognized same-run computed hash witness' in reader.errors[0]['reason']


def test_missing_field_selector_triggers_source_preview_then_selection(tmp_path,
                                                                      monkeypatch):
    run = tmp_path / 'run_b'
    step = run / 'iter_2'
    step.mkdir(parents=True)
    (run / 'transcript.json').write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'TASK:\nRead the amount.'}]}))
    record = step / 'verify2.json'
    record.write_text('The amount is present.')
    original = tmp_path / 'record.txt'
    original.write_text('Funding amount: 18000 USD')
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    (step / 'turn.txt').write_text(json.dumps({'program': {
        'code': "import hashlib\nfrom pathlib import Path\n"
                "print(hashlib.sha256(Path('record.txt').read_bytes()).hexdigest())"}}))
    witness = step / 'trace.txt'
    witness.write_text(digest + '\n')
    manifest = {'run_id': run.name, 'initial_assets': [{
        'path': str(original), 'archived_initial_sha256': digest,
        'same_run_hash_witness': {'path': 'iter_2/trace.txt',
            'sha256': hashlib.sha256(witness.read_bytes()).hexdigest(),
            'quote': digest}}]}
    monkeypatch.setattr('mam.decision_premise_probe.investigate_judgment_basis',
        lambda *args: {'basis_recovery': {'verifier_basis': []},
                       'challenges': []})
    calls = []

    def model_json(prompt, packet, role):
        calls.append(role)
        if role == 'mam_egpst_field_selector_after_probe':
            return {'selectors': [{'obligation_id': 'amount_probe',
                'source_quote': 'Funding amount: 18000 USD',
                'selector': r'number(regex("Funding amount: (\d+) USD", group=1))'}]}
        return {'formula': {'op': 'eq', 'args': [
                    {'op': 'var', 'name': 'amount'}, 18000]},
                'variables': [{'name': 'amount', 'meaning': 'Funding amount',
                    'dimension': 'source_content', 'evidence': [],
                    'candidate_values': []}],
                'verification_probes': [{'id': 'amount_probe',
                    'variable': 'amount', 'dimension': 'source_content',
                    'relation': 'field_value',
                    'operands': [{'source_ref': 'initial_asset_0'}]}]}

    result = investigate_claim('The amount is present.', record, run,
                               model_json, run_manifest=manifest,
                               evidence_output=tmp_path / 'observations')
    assert calls == ['mam_egpst_claim_formalization',
                     'mam_egpst_field_selector_after_probe']
    assert [(x['plan']['tool'], x['state']) for x in
            result['verification']['records']] == [
                ('read_source', 'UNKNOWN'), ('read_field', 'SUPPORTED')]
    assert result['status'] == 'SUPPORTED'


def test_string_selector_is_parsed_without_executing_code():
    assert normalize_selector(r'number(regex("Amount: (\d+)", group=1))') == {
        'op': 'number', 'args': [{'op': 'regex',
                                  'pattern': r'Amount: (\d+)', 'group': 1}]}
    try:
        normalize_selector("__import__('os').system('echo forbidden')")
    except ValueError:
        pass
    else:
        raise AssertionError('Arbitrary function call was accepted')


def test_raw_date_text_cannot_be_bound_as_iso_date_fact():
    formula = {'op': 'eq', 'args': [{'op': 'var', 'name': 'end_date'},
                                    '2025-01-03']}
    assert not _value_matches_formula_literals(formula, 'end_date',
                                                '2025 年01 03_ H')
    assert not _value_matches_formula_literals(formula, 'end_date',
                                                ['2025-01-03', '2025-03-01'])
