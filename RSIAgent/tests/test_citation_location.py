from copy import deepcopy
from hashlib import sha256
import json
import pytest
from mam.citation_location import json_path_pointer, anchor_context
from mam.contextual_evidence_graph import make_source_bundle
from mam.filled_field_batch import _batch_refs


def test_bounded_jsonpath_normalizes_without_interpreting_descriptive_strings():
    assert json_path_pointer('reports[0].header.name')=='/reports/0/header/name'
    assert json_path_pointer('$.reports[0].name')=='/reports/0/name'
    for value in ['PDF field name','first occurrence','a..b','a[*].name','a[0]; evil()', 'a.[0].b']:
        assert json_path_pointer(value)==value


def test_json_field_normalization_disambiguates_same_name_at_two_fields():
    text=json.dumps({'reports':[{'name':'Alpha','header':{'name':'Alpha'}}]},ensure_ascii=False,indent=2)
    b=make_source_bundle('generic','run','Read names.',{'record':{
        'role':'final_artifact','sha256':sha256(text.encode()).hexdigest(),
        'observed_text':'[data] '+text,'elements':[{'location':'data','text':text}]}})
    refs=[_batch_refs([{'source_id':'record','quote':'"name": "Alpha"','location':path}],b)[0]
          for path in ['reports[0].name','reports[0].header.name']]
    assert refs[0]['start']!=refs[1]['start']
    for ref in refs:assert b['sources']['record']['observed_text'][ref['start']:ref['end']]==ref['quote']
    with pytest.raises(ValueError):_batch_refs([{'source_id':'record','quote':'Alpha','location':'reports[1].name'}],b)


def test_repeated_quote_requires_exact_context_instead_of_first_hit():
    text='From HONG KONG\nTo HONG KONG'
    ref={'source_id':'s','quote':'HONG KONG','exact_context':'To HONG KONG'}
    out=anchor_context(ref,text)
    assert out['start']==text.rindex('HONG KONG')
    for context in ['HONG KONG','To HONG','invented HONG KONG']:
        with pytest.raises(ValueError):anchor_context(dict(ref,exact_context=context),text)


def test_explicit_wrong_offsets_cannot_be_overridden_by_context():
    b={'sources':{'s':{'observed_text':'From Alpha\nTo Alpha','elements':[],'kind':'tool_observation'}}}
    with pytest.raises(ValueError):_batch_refs([{'source_id':'s','quote':'Alpha','start':0,'end':5,
        'exact_context':'To Alpha'}],b)
