"""Text-only evidence cards and selective reuse from frozen archived proposals.

No model calls. Scores/rationales are excluded from the next model input.
Literal quote validation is not semantic applicability verification.
"""
import ast
from collections import defaultdict
from copy import deepcopy
import json
import re

from mam.filled_field_batch import _batch_refs
from mam.object_evidence_scoring import fingerprint,source_catalog


def _literal_object(text):
    """Read only a bounded Python/JSON-like literal; quote bare JS object keys."""
    if len(text)>40000:raise ValueError('Reference literal too large')
    text=text.strip()
    if not text.startswith('{'):text='{'+text+'}'
    out=[];i=0;after_separator=False
    while i<len(text):
        c=text[i]
        if c in "\"'":
            start=i;quote=c;i+=1
            while i<len(text):
                if text[i]=='\\':i+=2;continue
                if text[i]==quote:i+=1;break
                i+=1
            out.append(text[start:i]);after_separator=False;continue
        if after_separator and not c.isspace():
            m=re.match(r'([A-Za-z_$][\w$]*)\s*:',text[i:])
            if m:
                out.append(json.dumps(m.group(1))+':');i+=len(m.group(0));after_separator=False;continue
            after_separator=False
        out.append(c);i+=1
        if c in '{,':after_separator=True
    value=ast.literal_eval(''.join(out))
    if not isinstance(value,dict):raise ValueError('Not a reference object')
    return value


def literal_reference_values(quote,control):
    try:obj=_literal_object(quote)
    except (ValueError,SyntaxError,RecursionError):return []
    key=control.split(':')[-1];rows=[]
    def walk(v,path):
        if len(path)>10:return
        if isinstance(v,dict):
            for k,x in v.items():
                if str(k)==key and type(x) in {str,int,float,bool}:rows.append({'path':path+[str(k)],'value':x})
                if isinstance(x,dict):walk(x,path+[str(k)])
    walk(obj,[])
    return rows


def build_cards(scope,bundle,raw,cached_results=None):
    if scope['run_id']!=bundle['run_id']:raise ValueError('Cross-run evidence cards')
    fields={f['id']:f for f in scope['fields']};catalog=source_catalog(bundle)
    evidence={};bad={}
    for row in raw.get('evidence',[]):
        eid=row['id']
        if eid in evidence or eid in bad:raise ValueError('Duplicate evidence ID')
        try:
            ref=_batch_refs([row['source_ref']],bundle)[0]
            s=bundle['sources'][ref['source_id']]
            evidence[eid]={'id':eid,'text':ref['quote'],'source_ref':ref,
                'source_kind':s['kind'],'source_path':s.get('path'),
                'source_content_sha256':s['content_sha256'],
                'origin':catalog[ref['source_id']]['origin'],'origin_weight':catalog[ref['source_id']]['weight'],
                'iteration':s.get('iteration'),'literal_quote_verified':True,
                'semantic_applicability_verified':False}
        except (ValueError,KeyError,TypeError) as exc:bad[eid]={'id':eid,'error':str(exc),'proposed_source_ref':row.get('source_ref')}
    facts={f['id']:f for f in raw.get('facts',[])}
    by_field=defaultdict(set);dependencies=defaultdict(list)
    for a in raw.get('assessments',[]):
        if a['field_id'] not in fields:raise ValueError('Unknown assessed field')
        by_field[a['field_id']].add(a['evidence_id'])
    def fact_evidence(fid,visiting=None):
        visiting=set() if visiting is None else visiting
        if fid in visiting or fid not in facts:raise ValueError('Unknown/cyclic fact')
        visiting=visiting|{fid};f=facts[fid];ids=set(f['evidence_ids'])
        for upstream in f.get('upstream_fact_ids',[]):ids|=fact_evidence(upstream,visiting)
        return ids
    for p in raw.get('proofs',[]):
        fid=p['field_id']
        if fid not in fields:raise ValueError('Unknown proof field')
        ids=set()
        for fact in p['all_of']:ids|=fact_evidence(fact)
        by_field[fid]|=ids
        # Only dependency IDs are retained. No old verdict, score or reasoning.
        dependencies[fid].append(sorted(ids))
    if cached_results is not None:
        if (cached_results.get('run_id')!=scope['run_id']
            or cached_results.get('scope_fingerprint')!=fingerprint(scope)
            or cached_results.get('bundle_fingerprint')!=fingerprint(bundle)):
            raise ValueError('Stale or cross-run cached judgment')
    cached={r['field_id']:r for r in (cached_results or {}).get('field_results',[])}
    cards=[];groups={};program_checks=[];reuse=[];pending=[]
    for fid,f in fields.items():
        ids=sorted(by_field[fid]);bound=[evidence[e] for e in ids if e in evidence]
        missing=[bad.get(e,{'id':e,'error':'Unknown original evidence'}) for e in ids if e not in evidence]
        own={k:f[k] for k in ('id','target_node_id','control_id','judgment_group','latest_attempted_value')}
        card={**own,'writes':[{'iteration':w['iteration'],'program_line':w['program_line'],
              'source_ref':w['source_ref'],'attempted_value':w['attempted_value']} for w in f['writes']],
            'evidence':bound,'unbound_candidates':missing,'joint_candidate_evidence_ids':dependencies[fid],
            'evidence_status':'BOUND_CANDIDATES' if bound else 'NOT_LOCATED',
            'correspondence_origin':'prior model proposal, exact quotes revalidated by program',
            'semantic_applicability_verified':False}
        card['evidence_fingerprint']=fingerprint([(e['source_ref'],e['source_content_sha256']) for e in bound])
        for e in bound:
            values=literal_reference_values(e['text'],f['control_id'])
            if len(values)==1:
                expected=values[0]
                program_checks.append({'field_id':fid,'reference_path':expected['path'],
                    'reference_value':expected['value'],'written_value':f['latest_attempted_value'],
                    'exact_string_match':str(expected['value'])==str(f['latest_attempted_value']),
                    'evidence_id':e['id'],'scope_applicability_verified':False,
                    'meaning':'Literal comparison only; same key is not a proof of subject applicability.'})
        # Conservative repeated-query signature: identical dimension/control/value,
        # identical grounded evidence, and identical joint dependencies.
        sig=fingerprint([f['judgment_group'],f['control_id'],f['latest_attempted_value'],
            sorted(fingerprint([e['source_ref'],e['source_content_sha256']]) for e in bound),
            sorted(dependencies[fid]), sorted(x['id'] for x in missing)])
        groups.setdefault(sig,[]).append(fid)
        c=cached.get(fid)
        if c and c['state']=='EVIDENCE_SUFFICIENT' and not missing:
            # Exact-snapshot reuse of a prior model judgment, NOT a new confirmation.
            reuse.append({'field_id':fid,'cached_state':c['state'],'evidence_fingerprint':card['evidence_fingerprint'],
                'old_judgment_source':'provided frozen field_results.json',
                'independent_semantic_verification':False})
        else:pending.append(fid)
        cards.append(card)
    group_rows=[{'id':'group_'+sig[:16],'field_ids':ids,'representative':ids[0],
        'status':'EXACT_INPUT_REUSE_CANDIDATE','applicability_across_targets_verified':False}
        for sig,ids in groups.items()]
    return {'run_id':scope['run_id'],'task_id':bundle['task_id'],'cards':cards,
        'reuse_groups':group_rows,'literal_comparisons':program_checks,
        'cached_judgments':reuse,'pending_field_ids':pending,
        'summary':{'fields':len(cards),'unique_query_signatures':len(group_rows),
            'repeated_fields':len(cards)-len(group_rows),'literal_comparisons':len(program_checks),
            'cached_evidence_sufficient_fields':len(reuse),'pending_fields':len(pending),
            'invalid_evidence_candidates':len(bad)},
        'new_model_calls':0,'new_semantic_judgments':False,
        'limitations':['Reuse groups propose shared questions, not copied correctness conclusions.',
            'Literal comparisons require subject/unit/scope validation before acceptance.',
            'Old model results are cached, not independently certified.',
            'A pending field is not thereby incorrect.']}
