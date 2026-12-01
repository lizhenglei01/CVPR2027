"""One offline assessment batch guided by same-run pre-write history.

No model hypothesis-generation step, repair, hidden grader, or support transfer.
History pointers are navigation, not independent certification of Agent claims.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from mam.filled_field_batch import EVIDENCE_PROMPT, field_packet, score_batch
from mam.object_evidence_scoring import fingerprint, source_catalog
from mam.offline_step_ledger import _payload

HISTORY_PROMPT = '''Assess the supplied recorded Actor-written field values using
historical evidence, in ONE batch. Do not generate alternative values or search
for new hypotheses. The program already defines supported/refuted alternatives.
Start from each field's actual write iteration and the earlier/same-iteration
program outputs. Recover what evidence the Actor actually had; then assess what
that evidence establishes, rather than trusting the Actor's conclusion.
Separate (a) historically available supporting evidence, (b) later corroboration,
and (c) the Agent's explanation. Later observations can corroborate correctness
but cannot establish what the Actor knew earlier. Final stored values show the
selection, not correctness. Static assignment records are intent only.

Sources are supplied as full contiguous spans, or as explicitly marked summaries
produced from full contiguous inputs. Summaries can still omit facts semantically;
their descriptions are navigation only, cite their exact source excerpts instead.
No search hit is not exhaustive evidence of absence. Do not invent unseen
content. Quote sources exactly. Every historical observation identifies its
producer-program source: inspect this to distinguish literal readings from
hard-coded assertions, calculated values, copied claims or failed tool calls.
An Agent statement echoed in stdout is NOT an independent observation.
Only call a necessary premise established if the evidence supports the fact,
correct object/version and applicable task context. Essential missing conditions
must remain UNKNOWN/missing_premises, not a weak guessed proof.

For each field include a brief evidence_route: which write step, what prior
source/readout was used, and whether this link is proven or only a likely link.
Do not claim a confirmed historical decision basis from temporal proximity alone.
Record actor_program-based assertions as AGENT_CLAIM, not independent FACT.
The supporting/refuting hypotheses are about the intended field VALUE, not the
success of the GUI assignment or final submission. Do not declare task success.
No cross-field support transfer in this first investigation.
Return the compact evidence/facts/assessments/proofs/coverage schema below, plus
field_notes:[{field_id,evidence_route,route_status:EXPLICIT|INFERRED|UNKNOWN,
missing_evidence:[string]}]. Cover every requested field exactly once in notes.
Keep the output short and share repeated evidence/facts by ID.
'''+EVIDENCE_PROMPT


def _full_spans(text, size):
    if type(size) is not int or size<1: raise ValueError('Invalid span size')
    return [{'start':i,'end':min(i+size,len(text)),'text':text[i:i+size]}
            for i in range(0,len(text),size)]


def prepare_history_packet(original_bundle,scope,ledger,trace_budget=4500,program_budget=2000,
                           summaries=None,include_later_history=False):
    if len({original_bundle['run_id'],scope['run_id'],ledger['run_id']})!=1:
        raise ValueError('Cross-run history')
    source_catalog(original_bundle)
    if summaries is not None and summaries['run_id']!=ledger['run_id']:
        raise ValueError('Cross-run summary')
    from mam.history_summary import summary_view
    def summarized(sid,source):
        if summaries is None:return None
        if sid not in summaries['sources']:raise ValueError('Missing source summary: '+sid)
        return summary_view(summaries['sources'][sid],source)
    bundle=deepcopy(original_bundle)
    packet_sources=[];directory=[];histories=[]
    for sid,s in bundle['sources'].items():
        view=summarized(sid,s)
        directory.append({'source_id':sid,'kind':s['kind'],'path':s.get('path'),
                          'chars':len(s['observed_text']),'text_supplied':view is None,
                          'full_input_summary_supplied':view is not None})
        packet_sources.append({'source_id':sid,'kind':s['kind'],
            **(view if view is not None else {'observed_text':s['observed_text'],'read_complete':True})})
    root=Path(ledger['run_path']).resolve(strict=True)
    last_write=max(w['iteration'] for f in scope['fields'] for w in f['writes'])
    cutoff=max(s['iteration'] for s in ledger['steps']) if include_later_history else last_write
    for f in scope['fields']:
        for w in f['writes']:
            ref=w['source_ref'];rel=ref['relative_path']
            if ref['run_id']!=scope['run_id'] or rel not in ledger['files']:
                raise ValueError('Assignment not bound to indexed run')
            if ledger['files'][rel]['sha256']!=ref['sha256'] or sha256(_payload(root,rel)).hexdigest()!=ref['sha256']:
                raise ValueError('Assignment source changed')
    for step in ledger['steps']:
        if step['iteration']>cutoff:continue
        events=[ledger['events'][eid] for eid in step['events']]
        selected={e['source_ref']['relative_path']:e for e in events if e['kind'] in {'program','program_output'}}
        program_sid=None
        for rel,e in sorted(selected.items(),key=lambda item:0 if item[1]['kind']=='program' else 1):
            rec=ledger['files'][rel];data=_payload(root,rel)
            if sha256(data).hexdigest()!=rec['sha256']:raise ValueError('History index changed')
            text=data.decode('utf-8','replace');sid='history_'+fingerprint([scope['run_id'],rel])[:16]
            program=e['kind']=='program';kind='actor_program' if program else 'tool_observation'
            origin='OTHER' if program else 'CONTAINER_OBSERVATION'
            # Raw trace remains an observation of recorded stdout, never a fact endorsement.
            bundle['sources'][sid]={'id':sid,'run_id':scope['run_id'],'kind':kind,'origin':origin,
                'observed_text':text,'content_sha256':sha256(text.encode()).hexdigest(),
                'artifact_sha256':rec['sha256'],'origin_root_sha256':rec['sha256'],
                'elements':[{'location':'entire_file','text':text}],'path':str(root/rel),
                'iteration':step['iteration'],'recorded_stdout_is_not_independent_truth':not program}
            view=summarized(sid,bundle['sources'][sid])
            chunks=view['excerpts'] if view else _full_spans(text,program_budget if program else trace_budget)
            item={'source_id':sid,'kind':kind,'iteration':step['iteration'],'path':rel,
                'sha256':rec['sha256'],'chars':len(text),'read_complete':view is None,
                'excerpts':chunks,'event_ref':e['ref'],
                'after_last_selected_write':step['iteration']>last_write,
                'observation_scope':'saved code intent' if program else 'archived program stdout only'}
            if view:item.update(view)
            if program:program_sid=sid
            else:item['producer_source_id']=program_sid
            histories.append(item)
    fields=[{k:f[k] for k in ('id','target_node_id','control_id','judgment_group','latest_attempted_value')} |
        {'writes':[{'iteration':w['iteration'],'program_path':w['source_ref']['relative_path'],
            'program_line':w['program_line'],'attempted_value':w['attempted_value']}
            for w in f['writes']]} for f in scope['fields']]
    frozen_objects=[]
    for f in fields:
        # No cross-object correctness-label propagation. This experiment stops at own evidence.
        frozen_objects.append({'id':f['id'],'target_node_id':f['target_node_id'],
            'control_id':f['control_id'],'judgment_group':f['judgment_group']+':'+f['id'],
            'question':'Actor recorded value supported by applicable evidence: '+f['control_id'],
            'hypotheses':[{'id':'supported','statement':'所记录的填写值有充分依据'},
                          {'id':'refuted','statement':'所记录的填写值被证据反驳'}],
            'requiredness':'UNKNOWN','requiredness_reason':'Assignment is not itself a mandatory-field requirement.'})
    frozen={'task_id':bundle['task_id'],'run_id':bundle['run_id'],'objects':frozen_objects,
        'total_fields':len(fields),'open_fields':[],'hypotheses_fingerprint':fingerprint(frozen_objects)}
    packet={'task_id':bundle['task_id'],'run_id':bundle['run_id'],'fields':fields,
        'hypotheses_for_each_field':{'supported':'所记录的填写值有充分依据','refuted':'所记录的填写值被证据反驳'},
        'source_directory':directory,'sources':packet_sources,
        'historical_records':histories,'history_cutoff_iteration':cutoff,
        'last_selected_write_iteration':last_write,
        'later_observations_are_corroboration_not_original_decision_basis':True,
        'limitations':(['Full-span model summaries may have semantic omissions; raw files remain authoritative.']
            if summaries else ['Full source text supplied in contiguous spans; no head/tail clipping.'])+[
            'No new original-file reads or environment observations; claims need independent support.']}
    return bundle,frozen,packet


def assess_history_batch(bundle,graph,frozen,raw):
    ids={o['id'] for o in frozen['objects']};notes={}
    for note in raw.get('field_notes',[]):
        fid=note['field_id']
        if fid not in ids or fid in notes or note.get('route_status') not in {'EXPLICIT','INFERRED','UNKNOWN'}:
            raise ValueError('Invalid evidence-route note')
        if not note.get('evidence_route') or not isinstance(note.get('missing_evidence'),list):
            raise ValueError('Evidence-route explanation required')
        notes[fid]=note
    if set(notes)!=ids:raise ValueError('Missing field evidence-route coverage')
    # Agent claims are useful provenance but cannot close a correctness proof.
    claim_ids={f['id'] for f in raw.get('facts',[]) if f.get('kind')=='AGENT_CLAIM'}
    proposal=deepcopy(raw)
    for p in proposal.get('proofs',[]):
        if claim_ids&set(p['all_of']):
            p['missing_premises']=p['missing_premises']+['Agent assertion requires independent factual grounding.']
    graph=deepcopy(graph);graph['source_bundle_sha256']=fingerprint(bundle)
    result=score_batch(bundle,graph,frozen,proposal)
    own={oid:{'supported':[],'refuted':[]} for oid in ids}
    for unit in result['proof_unit_audit']['units']:
        own[unit['object_id']][unit['hypothesis_id']].append(unit)
    rows=[]
    for o in frozen['objects']:
        fid=o['id'];units=own[fid]
        scores={h:max((u['support'] for u in us),default=0) for h,us in units.items()}
        certain={h:any(u['source_weight']==1 and u['strength']==1 for u in us) for h,us in units.items()}
        # Nonzero opposing evidence keeps the field open rather than overruling a conflict by score.
        if certain['supported'] and scores['refuted']==0:state='EVIDENCE_SUFFICIENT'
        elif certain['refuted'] and scores['supported']==0:state='CONTRADICTED'
        elif scores['supported']>0 and scores['refuted']>0:state='CONFLICT'
        else:state='UNKNOWN'
        rows.append({'field_id':fid,'target_node_id':o['target_node_id'],'control_id':o['control_id'],
            'state':state,'own_support':scores['supported'],'own_refutation':scores['refuted'],
            'units':units,'evidence_route':notes[fid],
            'runtime_success_or_final_task_completion_confirmed':False})
    result['field_results']=rows
    result['cross_field_transfer_applied']=False
    result['confirmation_scope']='Evidence sufficiency for recorded intended value; not GUI execution or task success.'
    return result
