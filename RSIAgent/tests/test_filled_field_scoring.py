from copy import deepcopy
import pytest
from mam.filled_field_scoring import dataset_attempts, collect_assignments, bind_fields, validate_field_result


def fixture():
    manifest={'run_id':'run','batches':[
        {'batch_id':'b1','iteration':1,'program_line':2,'source_ref':{'sha256':'h'},
         'inputs':[{'control_id':'amount','attempted_value':'10','assignment_quote':'amount=10'}]},
        {'batch_id':'b2','iteration':2,'program_line':3,'source_ref':{'sha256':'h2'},
         'inputs':[{'control_id':'amount','attempted_value':'12','assignment_quote':'amount=12'}]}]}
    graph={'run_id':'run','nodes':[{'id':'record'}]}
    raw={'bindings':[{'batch_id':b,'target_node_id':'record','reason':'record-linked write'} for b in ('b1','b2')],
         'dimensions':[{'id':'receipt_amount','control_ids':['amount'],'reason':'same predicate'}]}
    return manifest,graph,raw


def test_corrections_merge_only_same_record_control_and_keep_both_sources():
    m,g,r=fixture();s=bind_fields(m,g,r)
    assert len(s['fields'])==1
    f=s['fields'][0]
    assert f['latest_attempted_value']=='12' and len(f['writes'])==2
    assert f['writes'][0]['source_ref']['sha256']=='h'
    assert f['runtime_success_verified'] is False


@pytest.mark.parametrize('mode',['cross_run','omission','duplicate','wrong_target','missing_dimension'])
def test_binding_cannot_expand_or_silently_drop_scope(mode):
    m,g,r=fixture()
    if mode=='cross_run':g['run_id']='other'
    if mode=='omission':r['bindings'].pop()
    if mode=='duplicate':r['bindings'].append(deepcopy(r['bindings'][0]))
    if mode=='wrong_target':r['bindings'][0]['target_node_id']='invented'
    if mode=='missing_dimension':r['dimensions']=[]
    with pytest.raises(ValueError):bind_fields(m,g,r)


def test_header_exclusion_is_explicit_not_propagated_to_all_records():
    m,g,r=fixture();r['bindings'][0]['target_node_id']=None
    scope=bind_fields(m,g,r)
    assert len(scope['excluded_batches'])==1
    assert len(scope['fields'][0]['writes'])==1


def test_dataset_rows_are_expanded_from_literals_without_execution():
    code='''print(ev(s,"let common={cost:'7',fund:'9'},natural={'1':'100','2':'200'};for(let e of document.querySelectorAll('.alloc-input')){let v=e.dataset.field==='account'?natural[e.dataset.line]:common[e.dataset.field];if(v!==undefined){e.value=v;}}"))'''
    rows=dataset_attempts(code)
    assert len(rows)==2
    assert [x['static_context']['dataset_line'] for x in rows]==['1','2']
    assert [i['attempted_value'] for i in rows[1]['inputs']]==['200','7','9']
    assert all(not i['particular_assignment_executed'] for r in rows for i in r['inputs'])


def test_syntax_failure_is_reported_not_treated_as_no_input(tmp_path):
    p=tmp_path/'iter_1';p.mkdir();(p/'program.py').write_text("broken = '")
    result=collect_assignments(tmp_path)
    assert result['batches']==[] and len(result['parse_errors'])==1
    assert result['parser_completeness_guaranteed'] is False


def test_model_cannot_score_a_field_outside_actor_write_scope():
    raw={'analysis':{'objects':[{'id':'system_computed','target_node_id':'record'}]}}
    with pytest.raises(ValueError,match='Unassigned'):
        validate_field_result({}, {}, [{'id':'actor_field','target_node_id':'record'}],raw)


def test_model_cannot_assign_field_to_another_record():
    fields=[{'id':'actor_field','target_node_id':'record','judgment_group':'amount'}]
    raw={'analysis':{'objects':[{'id':'actor_field','target_node_id':'other'}]}}
    with pytest.raises(ValueError,match='owning'):
        validate_field_result({}, {}, fields,raw)
