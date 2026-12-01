from copy import deepcopy
from hashlib import sha256

from mam.contextual_evidence_graph import make_source_bundle
from tools.run_joint_subgroups import validate


def fixture():
    text='Reference and target objects are present.'
    bundle=make_source_bundle('generic','run','Match target to reference.',{
        'asset':{'role':'initial_asset','sha256':sha256(text.encode()).hexdigest(),
                 'observed_text':text,'elements':[]}})
    majors=[{'id':g,'label':g,'operation':'EDIT' if g=='a' else 'PRESERVE',
             'scope':g,'requirement_refs':[]} for g in ['a','b']]
    raw={'groups':[{'id':g,'subgroups':[{'category_key':'object_role','label':label,
        'scope':g,'source_refs':[{'source_id':'asset','quote':text}],'uncertainties':[]}]}
        for g,label in [('a','名称甲'),('b','名称乙')]]}
    return bundle,majors,raw


def test_shared_key_does_not_force_names_to_match_or_alter_original_output():
    bundle,majors,raw=fixture();before=deepcopy(raw)
    result=validate(bundle,majors,raw)
    row=result['category_comparison'][0]
    assert row['shared'] and not row['exact_label_consistency']
    assert raw==before
    assert [g['subgroups'][0]['label'] for g in result['groups']]==['名称甲','名称乙']


def test_bad_citation_is_reported_without_removing_the_subgroup():
    bundle,majors,raw=fixture()
    raw['groups'][0]['subgroups'][0]['source_refs'][0]['quote']='not observed'
    result=validate(bundle,majors,raw)
    assert len(result['groups'][0]['subgroups'])==1 and len(result['citation_errors'])==1
    assert not result['groups'][0]['subgroups'][0]['source_refs']
