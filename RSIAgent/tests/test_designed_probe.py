"""A model-written probe runs on all scoped sources, with exact quote checks."""
import json
from pathlib import Path

from mam.designed_probe import _execute_generated, _validate_findings, run_designed_probe


def test_generated_tools_can_have_different_capabilities(tmp_path):
    corpus = {'sources': [{'source_id': 's1', 'text':
               'The document ends on January 1, 2026 and costs $80.'}],
              'hypotheses': [{'premise_id': 'p1'}]}
    date_code = ("import re\n"
                 "def inspect(source, hypotheses):\n"
                 "    return [{'hypothesis_id':'p1','source_id':source['source_id'],"
                 "'quote':m.group(0),'fact':'date'} for m in re.finditer("
                 "r'January \\d+, \\d{4}', source['text'])]\n")
    price_code = ("import re\n"
                  "def inspect(source, hypotheses):\n"
                  "    return [{'hypothesis_id':'p1','source_id':source['source_id'],"
                  "'quote':m.group(0),'fact':'price'} for m in re.finditer("
                  "r'\\$\\d+', source['text'])]\n")
    dates = _execute_generated(date_code, corpus, tmp_path / 'dates')
    prices = _execute_generated(price_code, corpus, tmp_path / 'prices')
    assert [x['quote'] for x in dates['findings']] == ['January 1, 2026']
    assert [x['quote'] for x in prices['findings']] == ['$80']
    assert dates['sources_examined'] == prices['sources_examined'] == ['s1']


def test_sandbox_cannot_read_host_files(tmp_path):
    corpus = {'sources': [{'source_id': 's1', 'text': 'Example'}],
              'hypotheses': [{'premise_id': 'p1'}]}
    code = ("def inspect(source, hypotheses):\n"
            "    open('/etc/passwd').read()\n"
            "    return []\n")
    output = _execute_generated(code, corpus, tmp_path / 'sandbox')
    assert output['findings'] == []
    assert output['errors'][0]['error_type'] == 'FileNotFoundError'


def test_unanchored_generated_finding_is_rejected():
    corpus = {'sources': [{'source_id': 's1', 'kind': 'task_asset',
                           'role': 'original_asset', 'sha256': 'a' * 64,
                           'state_scope': 'bytes', 'text': 'Total $80'}],
              'source_errors': []}
    hypotheses = [{'premise_id': 'p1'}]
    raw = {'findings': [
        {'hypothesis_id': 'p1', 'source_id': 's1', 'quote': 'Total $80',
         'fact': 'price'},
        {'hypothesis_id': 'p1', 'source_id': 's1', 'quote': 'Total $800',
         'fact': 'invented price'}],
        'sources_examined': ['s1'], 'errors': []}
    result = _validate_findings(raw, corpus, hypotheses)
    assert len(result['findings']) == 1
    assert len(result['rejected']) == 1
    assert result['full_source_pass']


def test_model_designed_probe_to_judge_without_keyword_search(tmp_path):
    run = tmp_path / 'run_1'
    step = run / 'iter_2'
    step.mkdir(parents=True)
    findings = 'The saved total is $80, according to the recorded checkout.'
    record = step / 'verify2.json'
    record.write_text(json.dumps({'findings': findings}))
    (run / 'transcript.json').write_text(json.dumps({'system': 'Run protocol.',
        'messages': [
            {'role': 'user', 'content': 'TASK:\nCheck the total.'},
            {'role': 'user', 'content': 'PROGRAM OUTPUT (exit 0): Total $80'},
            {'role': 'user', 'content': 'Verifier report: ' + findings},
            {'role': 'user', 'content': 'Future answer: Total $90'},
        ]}))
    atomic = {'mode': 'atomic_premises', 'challenges': [{
        'premise_id': 'p1', 'challenge_kind': 'value',
        'counter_hypothesis': 'The recorded total may not be $80.',
        'basis': {'quote': 'The saved total is $80'}}]}
    calls = []

    def designer(_prompt, packet, role):
        calls.append(role)
        assert 'source_catalog' in packet
        assert 'search_queries' not in packet
        return {'capability_name': 'amount_inventory', 'design_reason':
                'Read complete source text', 'known_limits': [],
                'python_code': ("import re\n"
                                "def inspect(source, hypotheses):\n"
                                "    return [{'hypothesis_id':'p1',"
                                "'source_id':source['source_id'],"
                                "'quote':m.group(0),'fact':'amount'} "
                                "for m in re.finditer(r'\\$\\d+', source['text'])]\n")}

    def judge(_prompt, packet, role):
        calls.append(role)
        assert packet['coverage']['source_count'] == 5
        assert all(x['quote'] != '$90' for x in packet['validated_findings'])
        evidence = next(x for x in packet['validated_findings']
                        if x['quote'] == '$80')
        return {'assessments': [{'hypothesis_id': 'p1', 'status': 'REFUTED',
                'reason': 'Observed amount matches',
                'evidence_ids': [evidence['evidence_id']], 'missing_fact': ''}]}

    result = run_designed_probe(
        atomic_result=atomic, manifest={'run': str(run), 'run_id': run.name},
        verifier_record=record, output=tmp_path / 'out',
        design_model=designer, judge_model=judge)
    assert calls == ['mam_dynamic_probe_design', 'mam_dynamic_probe_judge']
    assert result['judgments'][0]['status'] == 'REFUTED'
    assert result['cutoff_message_index'] == 2
    assert result['sandboxed']


def test_oversized_generated_probe_is_repaired_once(tmp_path):
    run = tmp_path / 'run_2'
    step = run / 'iter_1'
    step.mkdir(parents=True)
    findings = 'The bill contains $80 and needs review.'
    record = step / 'verify2.json'
    record.write_text(json.dumps({'findings': findings}))
    (run / 'transcript.json').write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'TASK:\nReview the bill.'},
        {'role': 'user', 'content': 'Verifier: ' + findings},
    ]}))
    atomic = {'mode': 'atomic_premises', 'challenges': [{
        'premise_id': 'p1', 'challenge_kind': 'value',
        'counter_hypothesis': 'The amount may differ from $80.',
        'basis': {'quote': 'contains $80'}}]}
    design_calls = []

    def designer(_prompt, packet, role):
        design_calls.append(role)
        if len(design_calls) == 1:
            return {'capability_name': 'too_many', 'python_code':
                "def inspect(source, hypotheses):\n"
                "    return [{'hypothesis_id':'p1','quote':'$80','fact':'x'}] * 101 "
                "if '$80' in source['text'] else []\n"}
        assert 'previous_tool_error' in packet
        return {'capability_name': 'bounded_amount', 'python_code':
            "def inspect(source, hypotheses):\n"
            "    return [{'hypothesis_id':'p1','quote':'$80','fact':'amount'}] "
            "if '$80' in source['text'] else []\n"}

    def judge(_prompt, packet, _role):
        evidence = packet['validated_findings'][0]
        return {'assessments': [{'hypothesis_id': 'p1', 'status': 'REFUTED',
            'reason': 'Value observed', 'evidence_ids': [evidence['evidence_id']],
            'missing_fact': ''}]}

    result = run_designed_probe(
        atomic_result=atomic, manifest={'run': str(run), 'run_id': run.name},
        verifier_record=record, output=tmp_path / 'repair_out',
        design_model=designer, judge_model=judge)
    assert result['tool_attempts'] == 2
    assert design_calls == ['mam_dynamic_probe_design', 'mam_dynamic_probe_repair']
