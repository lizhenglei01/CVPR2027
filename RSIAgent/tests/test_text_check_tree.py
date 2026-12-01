from copy import deepcopy
from hashlib import sha256
import pytest
from mam.contextual_evidence_graph import make_source_bundle
from tools.run_text_check_tree import validate


def fixture():
    text='Reference property: blue.'
    b=make_source_bundle('generic','run','Match the provided reference.',{'ref':{
        'role':'initial_asset','sha256':sha256(text.encode()).hexdigest(),
        'observed_text':'[record] '+text,'elements':[{'location':'record','text':text}]}})
    task={'source_id':'task_instruction','quote':'Match the provided reference.'}
    source={'source_id':'ref','quote':text,'location':'record'}
    raw={'groups':[{'id':'edit','label':'调整成品','operation':'EDIT','requirement_refs':[task],
        'subgroups':[{'id':'appearance','label':'外观','items':[{'id':'color','label':'参照颜色',
        'scope':'指定对象','requirement_kind':'DERIVED','requirement_refs':[task],
        'evidence_refs':[source],'applicability_note':'参照关系需核查','missing_evidence':[]}]}]}]}
    return b,raw


def test_explicit_subgroups_and_text_refs_remain_candidates_not_verdicts():
    b,raw=fixture();r=validate(b,raw)
    item=r['groups'][0]['subgroups'][0]['items'][0]
    assert r['leaves']==1 and item['verdict']=='NOT_ASSESSED'
    assert item['evidence_refs'][0]['quote']=='Reference property: blue.'
    assert not item['semantic_applicability_verified']


def test_bad_evidence_quote_preserves_item_with_missing_evidence():
    b,raw=fixture();raw['groups'][0]['subgroups'][0]['items'][0]['evidence_refs'][0]['quote']='fabricated'
    r=validate(b,raw)
    assert len(r['validation_errors'])==1 and r['leaves']==1
    assert r['groups'][0]['subgroups'][0]['items'][0]['missing_evidence']


def test_duplicate_leaf_or_unbounded_expansion_rejected():
    b,raw=fixture();items=raw['groups'][0]['subgroups'][0]['items']
    items.append(deepcopy(items[0]))
    with pytest.raises(ValueError,match='Duplicate'):validate(b,raw)
    b,raw=fixture();items=raw['groups'][0]['subgroups'][0]['items'];base=deepcopy(items[0]);items.clear()
    for i in range(41):items.append({**deepcopy(base),'id':str(i)})
    with pytest.raises(ValueError,match='budget'):validate(b,raw)
