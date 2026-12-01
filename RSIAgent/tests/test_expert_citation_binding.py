from hashlib import sha256
import json
import pytest
from mam.contextual_evidence_graph import make_source_bundle
from mam.expert_citation_binding import bind_expert_ref


def bundle(text):
    return make_source_bundle('task','run','original instruction',{'s':{
        'role':'final_artifact','sha256':sha256(text.encode()).hexdigest(),
        'observed_text':text,'elements':[]}})


def test_tagged_json_anchors_named_record_instead_of_first_duplicate():
    text='PREVIEW {"email":"same"}\nSUBMITTED [{"email":"same"}]'
    ref={'source_id':'s','quote':'"email":"same"','location':'SUBMITTED[0].email'}
    bound,audit=bind_expert_ref(ref,bundle(text))
    assert bound['start']>text.index('SUBMITTED')
    assert audit['method']=='tagged_json_field' and audit['quote_changed'] is False


def test_unique_addressed_json_record_ignores_same_text_in_embedded_xml():
    text=json.dumps({'worksheets':[{'cells':[{'address':'A6','value':'note text'}]}],
                     'zip_member':'<t>note text</t>'})
    ref={'source_id':'s','quote':'note text','location':'sheets[0].cells[address=A6].value'}
    bound,audit=bind_expert_ref(ref,bundle(text))
    assert text[bound['start']:bound['end']]=='note text'
    assert audit['method']=='unique_addressed_json_record'


def test_repeated_addresses_and_repeated_labels_remain_unresolved():
    for text,location in [
        (json.dumps({'sheets':[[{'address':'A6','value':'same'}],[{'address':'A6','value':'same'}]]}),
         'sheets[0].cells[address=A6].value'),
        ('RECORD [{"v":"same"}]\nRECORD [{"v":"same"}]','RECORD[0].v')]:
        with pytest.raises(ValueError):
            bind_expert_ref({'source_id':'s','quote':'same','location':location},bundle(text))
