from copy import deepcopy
from hashlib import sha256
import pytest
from mam.contextual_evidence_graph import make_source_bundle
from mam.field_evidence_cards import build_cards,literal_reference_values
from mam.object_evidence_scoring import fingerprint


def fixture():
    text='"Example User": {cost: "147", fund: "400"}'
    b=make_source_bundle('generic','run','Use the provided records.',{'record':{
        'role':'initial_asset','sha256':sha256(text.encode()).hexdigest(),
        'observed_text':'[record] '+text,'elements':[{'location':'record','text':text}]}})
    fields=[{'id':'f'+str(i),'target_node_id':'row'+str(i),'control_id':'dataset.field:cost',
        'judgment_group':'cost','latest_attempted_value':'147','writes':[]} for i in range(2)]
    scope={'run_id':'run','fields':fields}
    raw={'evidence':[{'id':'e','source_ref':{'source_id':'record','quote':text,'location':'record'}}],
        'facts':[{'id':'fact','evidence_ids':['e'],'upstream_fact_ids':[]}],
        'assessments':[{'field_id':f['id'],'evidence_id':'e','strength':1} for f in fields],
        'proofs':[{'field_id':f['id'],'all_of':['fact']} for f in fields]}
    return scope,b,raw


def test_repeated_field_is_one_query_candidate_not_two_factual_verdicts():
    s,b,r=fixture();a=build_cards(s,b,r)
    assert a['summary']['fields']==2 and a['summary']['unique_query_signatures']==1
    assert a['summary']['literal_comparisons']==2
    assert all(c['exact_string_match'] for c in a['literal_comparisons'])
    assert all(not c['scope_applicability_verified'] for c in a['literal_comparisons'])
    assert not a['new_semantic_judgments'] and a['new_model_calls']==0


def test_different_values_or_different_question_cannot_share_query():
    for change in ['value','dimension']:
        s,b,r=fixture()
        if change=='value':s['fields'][1]['latest_attempted_value']='148'
        else:s['fields'][1]['judgment_group']='other'
        assert build_cards(s,b,r)['summary']['unique_query_signatures']==2


def test_unrelated_unused_evidence_is_not_attached_to_first_field():
    s,b,r=fixture();r['evidence'].append({'id':'unused','source_ref':r['evidence'][0]['source_ref']})
    a=build_cards(s,b,r)
    assert all([e['id'] for e in c['evidence']]==['e'] for c in a['cards'])


def test_bad_quote_is_pending_not_invented_or_confirmed():
    s,b,r=fixture();r['evidence'][0]['source_ref']['quote']='not present'
    a=build_cards(s,b,r)
    assert all(c['evidence_status']=='NOT_LOCATED' for c in a['cards'])
    assert a['summary']['invalid_evidence_candidates']==1


def test_cache_is_reused_only_for_same_scope_and_evidence_snapshot():
    s,b,r=fixture();cached={'run_id':'run','scope_fingerprint':fingerprint(s),
        'bundle_fingerprint':fingerprint(b),'field_results':[{'field_id':'f0','state':'EVIDENCE_SUFFICIENT'}]}
    a=build_cards(s,b,r,cached)
    assert a['summary']['cached_evidence_sufficient_fields']==1
    assert a['pending_field_ids']==['f1']
    cached['run_id']='another'
    with pytest.raises(ValueError,match='cached'):build_cards(s,b,r,cached)


def test_literal_reference_parser_never_executes_expressions_or_treats_text_as_code():
    assert literal_reference_values('"User": {cost: __import__("os").system("no")}', 'cost')==[]
    assert literal_reference_values('"User": {cost: "{malicious: text}"}', 'cost')[0]['value']=='{malicious: text}'


def test_cards_do_not_expose_previous_strength_or_rationale():
    s,b,r=fixture();a=build_cards(s,b,r)
    assert all('strength' not in str(c) and 'hypothesis_id' not in str(c) for c in a['cards'])
