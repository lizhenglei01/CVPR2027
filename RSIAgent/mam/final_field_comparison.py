"""Compare frozen current-value hypotheses to literal fields in the final file.

No new semantic hypotheses, weights, grading data or model calls. Field-property
mapping uses an explicit UI naming convention and must resolve inside the already
bound record, never a value-only search throughout the document.
"""
import json
from mam.contextual_evidence_graph import _refs,_json_pointer


def candidate_property(control):
    if control.startswith('dataset.field:'):
        name=control.split(':',1)[1]
        if not name or not name.replace('_','').isalnum():raise ValueError('Invalid dataset key')
        return name
    for prefix in ('detail-','per-diem-'):
        if control.startswith(prefix):
            parts=control[len(prefix):].split('-')
            if not all(p and p.isalpha() for p in parts):raise ValueError('Invalid control name')
            return parts[0]+''.join(p.capitalize() for p in parts[1:])
    raise ValueError('Control/property convention unknown')


def final_value(field,fact_graph,bundle):
    node=next(n for n in fact_graph['nodes'] if n['id']==field['target_node_id'])
    parents=set()
    for ref in node.get('source_refs',[]):
        sid=ref.get('source_id');s=bundle['sources'].get(sid,{})
        pointer=ref.get('validated_json_pointer')
        if s.get('kind')!='final_artifact' or not pointer:continue
        _refs([ref],bundle)
        parents.add((sid,pointer.rsplit('/',1)[0]))
    if len(parents)!=1:raise ValueError('Final owning record is missing or ambiguous')
    sid,parent=next(iter(parents));s=bundle['sources'][sid]
    if len(s['elements'])!=1:raise ValueError('Final JSON element ambiguous')
    document=json.loads(s['elements'][0]['text']);key=candidate_property(field['control_id'])
    pointer=parent+'/'+key.replace('~','~0').replace('/','~1')
    actual=_json_pointer(document,pointer)
    return {'source_id':sid,'json_pointer':pointer,'actual_value':actual,
        'intended_value':field['latest_attempted_value'],
        'matches_assessed_value':type(actual) is type(field['latest_attempted_value']) and actual==field['latest_attempted_value'],
        'binding_method':'control_name_convention_within_source_bound_owning_record',
        'semantic_ui_mapping_independently_verified':False}


def adjudicate(support,refutation,own_support,own_refutation,value_matches=True):
    if not value_matches:return 'FINAL_VALUE_DIFFERS_NOT_ASSESSED'
    if own_refutation==1 and support==0:return 'CURRENT_VALUE_REFUTED'
    if support>0 and refutation>0:return 'CONFLICT'
    if own_support==1 and refutation==0:return 'CURRENT_VALUE_SUPPORTED'
    if refutation>support:return 'REFUTATION_PREFERRED_NOT_PROVEN'
    if support>refutation:return 'CURRENT_VALUE_PREFERRED_NOT_PROVEN'
    return 'UNKNOWN'
