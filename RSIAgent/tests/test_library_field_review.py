from copy import deepcopy
import pytest
from mam.library_field_review import select_materials
from mam.filled_field_batch import _batch_refs


def test_model_selects_named_text_and_registered_history_without_clipping():
    packet={'batch_id':'a','materials':{'asset_catalog':[{'asset_id':'asset','source_id':'text'}],
        'sources':[]},'assigned_fields':[{'id':'f'}]}
    bundle={'sources':{'text':{'kind':'initial_asset','path':'named.txt','observed_text':'X'*15000+'MIDDLE'},
                        'obs':{'kind':'tool_observation','path':'trace.txt','observed_text':'output'}}}
    result=select_materials(packet,{'asset_ids':['asset'],'history_iterations':[2]},bundle,{2:['obs']})
    assert result['materials']['sources'][0]['observed_text'].endswith('MIDDLE')
    assert len(result['materials']['sources'][0]['observed_text'])==15006
    assert packet['materials']['sources']==[]
    with pytest.raises(ValueError):select_materials(packet,{'asset_ids':['outside'],'history_iterations':[]},bundle,{})
    with pytest.raises(ValueError):select_materials(packet,{'asset_ids':[],'history_iterations':[3]},bundle,{2:['obs']})


def test_raw_json_library_field_paths_bind_without_a_synthetic_prefix():
    text='{"accounts":[{"name":"Alpha"},{"name":"Alpha"}]}'
    bundle={'sources':{'s':{'kind':'initial_asset','observed_text':text,
        'elements':[{'location':'entire_file','text':text}]}}}
    ref=_batch_refs([{'source_id':'s','location':'accounts[1].name','quote':'"name":"Alpha"'}],bundle)[0]
    assert text[ref['start']:ref['end']]=='"name":"Alpha"'
    assert ref['start']>text.index('Alpha')
