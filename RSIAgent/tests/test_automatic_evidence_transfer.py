from copy import deepcopy
from hashlib import sha256

import pytest

from mam.contextual_evidence_graph import make_source_bundle
from mam.object_evidence_scoring import fingerprint, validate_object_analysis
from mam.automatic_evidence_transfer import calculate_automatic_transfer


def fixture():
    assets = {}
    for identity in ['first', 'second', 'receiver']:
        text = identity + ' evidence'
        assets[identity] = {'role': 'initial_asset', 'sha256': sha256(text.encode()).hexdigest(),
            'observed_text': '[record] ' + text, 'elements': [{'location': 'record', 'text': text}]}
    bundle = make_source_bundle('t', 'run', 'Use the specified policy.', assets)
    ref = {'source_id': 'task_instruction', 'quote': 'Use the specified policy.'}
    graph = {'run_id': 'run', 'source_bundle_sha256': fingerprint(bundle),
        'nodes': [{'id': n, 'type': kind} for n, kind in
            [('a','ENTITY'),('b','ENTITY'),('c','ENTITY'),('left','EVENT'),('right','EVENT'),
             ('parent','EVENT'),('task','TASK_CONTEXT'),('report','ENTITY')]],
        'edges': [{'id': name,'from': a,'to': b,'relation': relation,'source_refs':[deepcopy(ref)],
                   'proposed_state':'UNKNOWN','semantic_relation_verified':False}
                  for name,a,b,relation in [('al','a','left','ASSOCIATED_WITH'),
                    ('br','b','right','ASSOCIATED_WITH'),('cr','c','right','ASSOCIATED_WITH'),
                    ('lp','left','parent','PART_OF'),('rp','right','parent','PART_OF')]]}
    raw = {'objects': [], 'limitations': []}
    for identity in ['a','b','c']:
        sources = ['first','second'] if identity == 'a' else ['receiver'] if identity == 'b' else []
        evidence = []
        for source in sources:
            evidence.append({'id':source,'source_ref':{'source_id':source,'quote':source+' evidence','location':'record'},
                'strengths':[{'hypothesis_id':'yes','strength':1 if identity == 'a' else .5,'reason':'Original assessment'},
                             {'hypothesis_id':'no','strength':.5 if source == 'first' else 0,'reason':'Original alternative assessment'}]})
        raw['objects'].append({'id':identity,'target_node_id':identity,'judgment_group':'same_question',
            'question':'Which alternative applies?', 'hypotheses':[{'id':'yes','statement':'Yes'},{'id':'no','statement':'No'}],
            'evidence':evidence,'related_objects':[],'missing_evidence':[]})
    return bundle,graph,raw


def prepare(bundle,graph,raw):
    graph['source_bundle_sha256'] = fingerprint(bundle)
    return validate_object_analysis(bundle,graph,raw)


def indexed(result): return {o['id']:o for o in result['objects']}


def test_automatic_common_parent_discovery_ignores_empty_model_peer_lists():
    bundle,graph,raw=fixture();analysis=prepare(bundle,graph,raw);before=deepcopy(analysis)
    result=calculate_automatic_transfer(analysis,graph,bundle);objects=indexed(result)
    assert objects['b']['scores']['yes']['total']==1.5
    assert objects['c']['scores']['yes']['total']==1.0
    assert objects['b']['scores']['no']['total']==0
    relation=next(r for r in result['relations'] if r['receiver_id']=='b')
    assert relation['context_node_id']=='parent'
    assert relation['sender_path']==['al','lp'] and relation['receiver_path']==['br','rp']
    assert relation['semantic_relation_independently_verified'] is False
    assert result['model_peer_lists_used'] is False and analysis==before


@pytest.mark.parametrize('mode',['weak_strength','half_source'])
def test_both_source_and_strength_must_be_one(mode):
    bundle,graph,raw=fixture()
    if mode=='weak_strength':
        for e in raw['objects'][0]['evidence']:e['strengths'][0]['strength']=.5
    else:
        bundle['sources']['first']['origin']=bundle['sources']['second']['origin']='OTHER'
    result=calculate_automatic_transfer(prepare(bundle,graph,raw),graph,bundle)
    assert result['transfer_attempts']==[]
    assert indexed(result)['b']['scores']['yes']['total']==.5


def test_receiver_with_certain_opposite_evidence_receives_nothing():
    bundle,graph,raw=fixture()
    raw['objects'][1]['evidence'][0]['strengths'][1]['strength']=1
    result=calculate_automatic_transfer(prepare(bundle,graph,raw),graph,bundle)
    assert indexed(result)['b']['eligibility']['can_receive'] is False
    assert not any(t['receiver_id']=='b' for t in result['transfer_attempts'])
    assert any(p['reason']=='receiver_has_original_1_1_for_a_competing_hypothesis' for p in result['pair_audit'])


def test_no_original_evidence_can_receive_but_cannot_forward_received_scores():
    bundle,graph,raw=fixture()
    raw['objects'][1]['evidence']=[]
    result=calculate_automatic_transfer(prepare(bundle,graph,raw),graph,bundle)
    assert indexed(result)['b']['scores']['yes']['total']==1
    assert not any(t['sender_id'] in {'b','c'} for t in result['transfer_attempts'])


def test_source_dedup_keeps_self_value_and_never_counts_multiple_senders_twice():
    bundle,graph,raw=fixture()
    # b reuses the first source at strength .5; its inherited .5 adds nothing.
    raw['objects'][1]['evidence'][0]['source_ref']=deepcopy(raw['objects'][0]['evidence'][0]['source_ref'])
    # A second certain object cites exactly the same evidence as a.
    raw['objects'][2]['evidence']=deepcopy(raw['objects'][0]['evidence'])
    result=calculate_automatic_transfer(prepare(bundle,graph,raw),graph,bundle)
    obj=indexed(result)['b'];assert obj['scores']['yes']['total']==1
    assert obj['scores']['yes']['transfer_before_dedup']==2
    assert obj['scores']['yes']['transfer_score_after_dedup']==.5
    assert sum(t['after_dedup'] for t in result['transfer_attempts'] if t['receiver_id']=='b')==.5


@pytest.mark.parametrize('mode',['task','report','temporal','reverse_membership','group','hypothesis'])
def test_ineligible_contexts_directions_and_questions_do_not_transmit(mode):
    bundle,graph,raw=fixture()
    if mode in {'task','report'}:
        graph['nodes'][5]['type']='TASK_CONTEXT' if mode=='task' else 'ENTITY'
    if mode=='temporal':graph['edges'][3]['relation']='TEMPORALLY_ASSOCIATED'
    if mode=='reverse_membership':
        graph['edges'][3]['from'],graph['edges'][3]['to']='parent','left'
        graph['edges'][4]['from'],graph['edges'][4]['to']='parent','right'
    if mode=='group':raw['objects'][1]['judgment_group']='different'
    if mode=='hypothesis':
        for h in raw['objects'][1]['hypotheses']:h['id']='other_'+h['id'];h['statement']='Different '+h['statement']
        for e in raw['objects'][1]['evidence']:
            for s in e['strengths']:s['hypothesis_id']='other_'+s['hypothesis_id']
    result=calculate_automatic_transfer(prepare(bundle,graph,raw),graph,bundle)
    assert not any(t['receiver_id']=='b' for t in result['transfer_attempts'])


def test_report_bridge_cannot_reach_parent_context():
    bundle,graph,raw=fixture()
    graph['edges'][0]['to']='report'
    graph['edges'].append({**graph['edges'][0],'id':'bridge','from':'report','to':'parent'})
    result=calculate_automatic_transfer(prepare(bundle,graph,raw),graph,bundle)
    assert result['transfer_attempts']==[]


def test_stored_source_strengths_or_provenance_are_not_silently_rewritten():
    bundle,graph,raw=fixture();analysis=prepare(bundle,graph,raw)
    analysis['objects']['a']['evidence'][0]['strengths']['yes']['strength']=True
    with pytest.raises(ValueError):calculate_automatic_transfer(analysis,graph,bundle)


def test_fixed_coefficient_cannot_be_tuned_for_a_case():
    bundle,graph,raw=fixture();analysis=prepare(bundle,graph,raw)
    with pytest.raises(ValueError):calculate_automatic_transfer(analysis,graph,bundle,coefficient=.8)


@pytest.mark.parametrize('weight,strength,expected_self',[(1,.5,.5),(.5,1,.5),(.5,.5,.25)])
def test_weak_receivers_can_receive_without_conflating_source_and_strength(weight,strength,expected_self):
    bundle,graph,raw=fixture()
    if weight==.5:bundle['sources']['receiver']['origin']='OTHER'
    raw['objects'][1]['evidence'][0]['strengths'][0]['strength']=strength
    result=calculate_automatic_transfer(prepare(bundle,graph,raw),graph,bundle)
    obj=indexed(result)['b']
    assert obj['eligibility']['can_receive'] is True
    assert obj['scores']['yes']['self_score']==expected_self
    assert obj['scores']['yes']['total']==expected_self+1


def test_model_peer_lists_cannot_control_automatic_discovery():
    bundle,graph,raw=fixture();analysis=prepare(bundle,graph,raw)
    baseline=calculate_automatic_transfer(analysis,graph,bundle)
    for obj in analysis['objects'].values():obj['relations']=[{'peer_id':'nonexistent','arbitrary':'old model hint'}]
    changed=calculate_automatic_transfer(analysis,graph,bundle)
    assert baseline['relations']==changed['relations']
    assert [o['scores'] for o in baseline['objects']]==[o['scores'] for o in changed['objects']]


def test_shared_reference_object_is_generic_and_does_not_require_event_specific_rules():
    bundle,graph,raw=fixture()
    graph['nodes'][5].update(type='ENTITY',reference_anchor={'source_id':'first','location':'record'})
    # Direct links to one exact initial reference object are sufficient.
    for edge in graph['edges'][:3]:edge['to']='parent'
    graph['edges']=graph['edges'][:3]
    result=calculate_automatic_transfer(prepare(bundle,graph,raw),graph,bundle)
    relation=next(r for r in result['relations'] if r['receiver_id']=='b')
    assert relation['relation_type']=='SHARED_REFERENCE'
    assert indexed(result)['b']['scores']['yes']['transfer_score_after_dedup']==1
