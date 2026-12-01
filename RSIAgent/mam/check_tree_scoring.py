"""Score requirements from task rules/reference assets; compare results separately.

Candidate applicability, conditional compliance and task-level compliance remain
separate. No relationship is invented merely to enable score propagation.
"""
from copy import deepcopy

from mam.parallel_field_review import aggregate
from mam.filled_field_batch import _batch_refs
from mam.edit_scope_evidence import allowed_score_ref,restrict_to_reference_regions
from mam.structured_citation import bind_record_field_ref


def visible_materials(packet, bundle):
    # Source kind is trusted registry metadata, never the model's classification.
    return {'sources': [{'source_id':packet['task']['source_id'],'observed_text':packet['task']['text']}]+[
        {'source_id': s['source_id'], 'observed_text': s['observed_text']}
        for s in packet['materials']
        if bundle['sources'].get(s['source_id'], {}).get('kind') == 'initial_asset'],
        'historical_records': []}


def score_generated_checks(bundle, packet, tree, raw):
    fields, reviews, nodes, policy_errors = [], [], [], []
    for group in tree['groups']:
        for subgroup in group['subgroups']:
            for item in subgroup['items']:
                oid = item['id']
                fields.append({'id': oid, 'target_node_id': 'check_' + oid,
                    'control_id': '是否应要求：'+item.get('expected_condition',item['label']),
                    'judgment_group': 'requiredness_' + oid,
                    'latest_attempted_value': item.get('expected_condition',item['label'])})
                nodes.append({'id': 'check_' + oid, 'type': 'ENTITY', 'label': item['scope']})
    proposed = {i['id']: i for g in raw['groups'] for s in g['subgroups'] for i in s['items']}
    for field in fields:
        row = proposed[field['id']].get('review')
        if (raw.get('score_axis') == 'CHECK_REQUIREDNESS' and isinstance(row, dict)
                and row.get('axis') == 'CHECK_REQUIREDNESS'):
            reviews.append({'id': field['id'], 'units': row.get('units'),
                'missing_conditions': row.get('missing_conditions'), 'reason': row.get('reason')})
        else:
            policy_errors.append({'field_id':field['id'],'error':'Legacy or missing scoring axis; requiredness was not assessed.'})
    eligible=[];policy=raw.get('source_role_policy');citation_normalizations=[]
    for evidence in raw.get('evidence',[]):
        sid=evidence.get('source_ref',{}).get('source_id')
        kind=bundle['sources'].get(sid,{}).get('kind')
        try:
            if kind not in {'initial_asset','task_instruction'}:
                raise ValueError('Only task rules and non-edit initial reference regions may contribute a score.')
            bound,normalization=bind_record_field_ref(evidence['source_ref'],bundle);ref=bound[0]
            if normalization:citation_normalizations.append({'evidence_id':evidence['id'],**normalization})
            allowed,reason=allowed_score_ref(ref,bundle,policy)
            if not allowed:raise ValueError(reason)
            eligible.append({'id':evidence['id'],'source_ref':ref})
        except (ValueError,KeyError,TypeError) as exc:
            policy_errors.append({'evidence_id':evidence.get('id'),'source_id':sid,
                'source_kind':kind,'error':str(exc)})
    # Forbidden premises remain unbound. The existing scorer rejects the WHOLE
    # AND unit instead of dropping a premise and scoring the remaining subset.
    scope = {'run_id': bundle['run_id'], 'fields': fields, 'score_axis':'CHECK_REQUIREDNESS'}
    graph = {'task_id': bundle['task_id'], 'run_id': bundle['run_id'], 'nodes': nodes, 'edges': []}
    scoring_packet=restrict_to_reference_regions(packet,bundle,policy) if policy else {'materials':[],'task':packet['task']}
    job = {'batch_id': 'merged_checks', 'assigned_fields': fields, 'materials': visible_materials(scoring_packet,bundle)}
    result = aggregate(scope, bundle, graph, [job], {'merged_checks': {'raw': {
        'evidence': eligible, 'results': reviews}}})
    by_id = {f['id']: f for f in result['field_results']}
    for group in tree['groups']:
        for subgroup in group['subgroups']:
            for item in subgroup['items']:
                field = by_id[item['id']]
                state = {'EVIDENCE_SUFFICIENT': 'SUPPORTED', 'CONTRADICTED': 'REFUTED'}.get(field['state'], 'UNKNOWN')
                item['expected_condition']=proposed[item['id']].get('expected_condition',item['label'])
                item['assessment'] = {**field, 'score_axis':'CHECK_REQUIREDNESS',
                    'requiredness_state':state,'required_support_score':field['own_support'],
                    'not_required_support_score':field['own_refutation'],
                    'hypotheses':deepcopy(result['analysis']['objects'][item['id']]['hypotheses']),
                    'semantic_entailment_independently_verified': False}
                item['model_review'] = deepcopy(proposed[item['id']].get('review') or {})
                item['bound_scoring_evidence'] = result['analysis']['objects'][item['id']]['evidence']
                item['comparison']={'state':'UNKNOWN','status':'NOT_RUN','observation':None,'refs':[]}
                item['verdict'] = 'NOT_COMPARED'
    result['no_relationships_invented_for_transfer'] = True
    result['transfer_scope'] = 'No independently supplied relation graph in this stage; only each check own proofs scored.'
    tree['scoring_performed'] = True
    tree['score_axis']='CHECK_REQUIREDNESS'
    result['evidence_policy_errors']=policy_errors
    result['citation_normalizations']=citation_normalizations
    result['score_axis']='CHECK_REQUIREDNESS'
    result['score_source_kinds']=['task_instruction','initial_asset']
    return result


def attach_final_observations(bundle,tree,observations,*,repair_proposals=None,uncertainty_assessments=()):
    """Bind final observations to checks without touching any support score."""
    rows={}
    for row in observations:
        if row['id'] in rows:raise ValueError('Duplicate comparison item')
        rows[row['id']]=row
    expected={i['id'] for g in tree['groups'] for s in g['subgroups'] for i in s['items']}
    if set(rows)-expected:raise ValueError('Unknown comparison item')
    errors=[]
    for group in tree['groups']:
        for subgroup in group['subgroups']:
            for item in subgroup['items']:
                row=rows.get(item['id'])
                comparison={'state':'UNKNOWN','status':'MISSING','observation':None,'refs':[]}
                if row:
                    try:
                        refs=_batch_refs(row['refs'],bundle)
                        if not refs or any(bundle['sources'][r['source_id']]['kind']!='final_artifact' for r in refs):
                            raise ValueError('Comparison requires actual final-artifact citations')
                        if row['state'] not in {'MATCH','MISMATCH','UNKNOWN'}:raise ValueError('Invalid comparison state')
                        comparison.update(state=row['state'],status='BOUND',observation=row['observation'],refs=refs)
                    except (ValueError,KeyError,TypeError) as exc:
                        comparison.update(status='CITATION_ERROR')
                        errors.append({'item_id':item['id'],'error':str(exc)})
                item['comparison']=comparison
    if repair_proposals is not None:
        from mam.inspection_recovery_router import plan_recovery
        tree['recovery_plan']=plan_recovery(bundle,tree,repair_proposals,
                                          uncertainty_assessments=uncertainty_assessments)
    return errors
