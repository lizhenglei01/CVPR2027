"""Exclude task-edit regions from normative evidence, not from archival data.

The model proposes source roles and selectors grounded in the task and initial
records. Code checks citations, selector existence and source hashes, masks the
records, and checks score citations against the original spans. Semantic role
inference remains a model judgment; no task/page-specific selectors live here.
"""
from copy import deepcopy
from hashlib import sha256

from mam.filled_field_batch import _batch_refs


ROLES={'REFERENCE_ONLY','EDIT_TARGET_ONLY','MIXED','UNKNOWN'}


def record_spans(source):
    text=source['observed_text'];elements=source.get('elements',[])
    if not elements:
        return [{'location':'entire_file','start':0,'end':len(text)}]
    rows=[];cursor=0
    for element in elements:
        location=element['location'];value=element['text']
        if len(elements)==1 and value==text:
            rows.append({'location':location,'start':0,'end':len(text)});continue
        marker='['+location+'] '+value
        start=text.find(marker,cursor)
        if start<0:raise ValueError('Record location does not match original observation')
        end=start+len(marker)
        rows.append({'location':location,'start':start,'end':end});cursor=end
    return rows


def contains_location(prefix,location):
    return location==prefix or location.startswith(prefix+'/')


def resolve_edit_scope_policy(bundle, proposals):
    proposals=proposals if isinstance(proposals,list) else []
    assets={sid:s for sid,s in bundle['sources'].items() if s['kind']=='initial_asset'}
    by_id={};errors=[]
    for proposal in proposals:
        sid=proposal.get('source_id') if isinstance(proposal,dict) else None
        if sid not in assets:
            errors.append({'source_id':sid,'error':'Role assignment names a non-initial source'});continue
        by_id.setdefault(sid,[]).append(proposal)
    resolved={}
    for sid,source in assets.items():
        role='UNKNOWN';prefixes=[];refs=[];reason='No grounded role assignment';issue=None
        try:
            rows=record_spans(source);choices=by_id.get(sid,[])
            if len(choices)!=1:raise ValueError('Missing or duplicate source-role assignment')
            proposed=choices[0];role=proposed['role']
            if role not in ROLES:raise ValueError('Invalid source role')
            reason=proposed.get('reason') or 'No role explanation'
            refs=_batch_refs(proposed.get('source_refs',[]),bundle)
            if not refs or not any(bundle['sources'][r['source_id']]['kind']=='task_instruction' for r in refs):
                raise ValueError('Role requires a task citation')
            if not any(r['source_id']==sid for r in refs):raise ValueError('Role requires an original asset citation')
            prefixes=proposed.get('edit_location_prefixes',[])
            if not isinstance(prefixes,list) or any(not isinstance(p,str) or not p for p in prefixes):
                raise ValueError('Invalid edit selectors')
            if len(prefixes)!=len(set(prefixes)):raise ValueError('Duplicate edit selectors')
            locations={r['location'] for r in rows}
            if any(p not in locations for p in prefixes):raise ValueError('Edit selector is not an actual record location')
            if role=='REFERENCE_ONLY' and prefixes:raise ValueError('Reference-only source cannot contain edit selectors')
            if role=='MIXED' and not prefixes:raise ValueError('Mixed source requires explicit edit selectors')
        except (ValueError,KeyError,TypeError) as exc:
            issue=str(exc);role='UNKNOWN';prefixes=[]
            errors.append({'source_id':sid,'error':issue})
            try:rows=record_spans(source)
            except ValueError:rows=[{'location':'entire_file','start':0,'end':len(source['observed_text'])}]
        forbidden=[];allowed=[]
        for row in rows:
            blocked=role in {'UNKNOWN','EDIT_TARGET_ONLY'} or any(
                contains_location(p,row['location']) for p in prefixes)
            (forbidden if blocked else allowed).append(row)
        resolved[sid]={'role':role,'reason':reason,'edit_location_prefixes':prefixes,
            'source_refs':refs,'allowed_records':allowed,'excluded_records':forbidden,
            'content_sha256':source['content_sha256'],'role_error':issue,
            'semantic_role_independently_verified':False}
    return {'schema':'edit_scope_evidence_policy_v1','run_id':bundle['run_id'],
        'sources':resolved,'errors':errors,'unresolved_role_blocks_scoring':True}


def restrict_to_reference_regions(packet,bundle,policy):
    result=deepcopy(packet);materials=[]
    if policy['run_id']!=bundle['run_id']:raise ValueError('Cross-run role policy')
    for material in packet['materials']:
        sid=material['source_id'];entry=policy['sources'].get(sid)
        if not entry or not entry['allowed_records']:continue
        source=bundle['sources'][sid]
        if source['content_sha256']!=entry['content_sha256']:raise ValueError('Role policy source changed')
        text=source['observed_text'];copy=deepcopy(material)
        copy['observed_text']='\n'.join(text[r['start']:r['end']] for r in entry['allowed_records'])
        copy['record_locations']=[r['location'] for r in entry['allowed_records']]
        copy['source_role']=entry['role'];copy['edit_regions_removed']=bool(entry['excluded_records'])
        # Summaries of a mixed source can leak baseline target values even when
        # the raw records have been removed. They are navigation, not evidence.
        if entry['excluded_records']:copy.pop('summary',None)
        materials.append(copy)
    result['materials']=materials
    result['source_citation_errors']=[]
    # Keep role-binding quotes private: they may themselves describe the edit
    # target. Later normative models only need the scope identifiers.
    result['edit_scope_policy']={'schema':policy['schema'],'run_id':policy['run_id'],
        'sources':{sid:{'role':entry['role'],
            'excluded_locations':[r['location'] for r in entry['excluded_records']],
            'allowed_locations':[r['location'] for r in entry['allowed_records']]}
            for sid,entry in policy['sources'].items()}}
    result['evidence_policy']={**result.get('evidence_policy',{}),
        'edit_regions':'EXCLUDED_FROM_REQUIREDNESS_EVIDENCE'}
    return result


def allowed_score_ref(ref,bundle,policy):
    sid=ref['source_id'];source=bundle['sources'].get(sid,{})
    if source.get('kind')=='task_instruction':
        if sha256(source['observed_text'].encode()).hexdigest()!=source['content_sha256']:
            return False,'Task instruction changed'
        return True,None
    if source.get('kind')!='initial_asset':return False,'Not an initial asset'
    if not policy or policy.get('schema')!='edit_scope_evidence_policy_v1':
        return False,'No grounded edit-scope policy'
    if policy.get('run_id')!=bundle['run_id']:return False,'Cross-run edit-scope policy'
    entry=policy.get('sources',{}).get(sid)
    if not entry or entry['role']=='UNKNOWN':return False,'Unresolved source role'
    if entry['content_sha256']!=source['content_sha256'] or sha256(source['observed_text'].encode()).hexdigest()!=source['content_sha256']:
        return False,'Source changed after role binding'
    if any(r['start']<=ref['start'] and ref['end']<=r['end'] for r in entry['allowed_records']):
        return True,None
    return False,'Citation belongs to a task-edit region or crosses an excluded region'
