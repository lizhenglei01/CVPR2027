"""Post-comparison recovery routing, with no inference or execution side effects.

Scores support requirements; a separate bound observation must establish a
deviation. Caller-provided repair assessments are preserved as assessments,
never silently promoted into machine-verified semantics. No task identity or
historical repair score participates in routing.
"""
from copy import deepcopy
import math

from mam.filled_field_batch import _batch_refs
from mam.object_evidence_scoring import source_catalog, fingerprint


OPERATIONS={'CREATE','FILL','EDIT','INSERT','UPLOAD','SUBMIT','PRESERVE'}
INVALID_REVIEWS={'PROBE_ERROR','INCOMPLETE_OUTPUT','CITATION_LOCALIZATION_ERROR','INVALID_UNIT'}


def _number(value):
    if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError('Expected support in [0,1]')
    return value


def plan_recovery(bundle,tree,repair_proposals=(),*,focus_check_ids=None,min_support=0.5,
                  uncertainty_assessments=()):
    """Plan per check; Direct never means that the whole task is complete.

    A 0.5 support path may permit a bounded, reversible local repair. It remains
    PREFERRED, not confirmed. Any counter-support, missing observation, missing
    plan or unresolved operation boundary instead requests expert attribution.
    """
    _number(min_support)
    if tree.get('run_id')!=bundle['run_id'] or tree.get('task_id')!=bundle['task_id']:
        raise ValueError('Cross-run inspection')
    source_catalog(bundle)  # Recheck immutable source text and provenance.
    rows={}
    for group in tree['groups']:
        for subgroup in group['subgroups']:
            for item in subgroup['items']:
                if item['id'] in rows:raise ValueError('Duplicate check ID')
                allowed=item.get('allowed_operations',group.get('allowed_operations',[group['operation']]))
                if not isinstance(allowed,list) or not allowed or set(allowed)-OPERATIONS:
                    raise ValueError('Invalid inspection operation scope')
                rows[item['id']]=(item,allowed)
    focus=list(rows) if focus_check_ids is None else list(focus_check_ids)
    if len(focus)!=len(set(focus)) or set(focus)-set(rows):
        raise ValueError('Unknown or duplicate focus check')
    proposals={};duplicates=set()
    for proposal in repair_proposals:
        cid=proposal.get('check_id')
        if cid not in rows:raise ValueError('Repair proposal addresses an unknown check')
        if cid in proposals:duplicates.add(cid)
        proposals[cid]=deepcopy(proposal)
    decisions=[];observations={};errors=[];context_bindings=[]
    impacts={};duplicate_impacts=set()
    for impact in uncertainty_assessments:
        key=(impact.get('repair_check_id'),impact.get('unknown_check_id'))
        if key[0] not in rows or key[1] not in rows:
            raise ValueError('Uncertainty assessment addresses an unknown check')
        if key in impacts:duplicate_impacts.add(key)
        impacts[key]=deepcopy(impact)

    # Inspect the entire supplied tree, including checks outside a repair focus.
    # A focus must not silently hide uncertainty that could affect the repair.
    unresolved=[]
    for cid,(item,_) in rows.items():
        a=item.get('assessment',{});c=item.get('comprehensive_assessment',{})
        try:
            pos=_number(c.get('combined_positive',a.get('comprehensive_support',a.get('required_support_score',0))))
            neg=_number(c.get('combined_negative',a.get('comprehensive_refutation',a.get('not_required_support_score',0))))
            settled=(pos==1 and neg==0) or (neg==1 and pos==0)
        except (TypeError,ValueError):
            settled=False
        if not settled or a.get('review_status') in INVALID_REVIEWS:
            unresolved.append(cid)

    def bind(refs,kind=None,anchors=(),allow_all_occurrences=False):
        if not refs:raise ValueError('No source citation')
        bound=[]
        for ref in refs:
            try:bound.extend(_batch_refs([ref],bundle))
            except ValueError as exc:
                if ('unambiguous source position' not in str(exc)
                        or any(k in ref for k in ['start','end','location'])):raise
                sid=ref.get('source_id');quote=ref.get('quote');positions=set()
                for anchor in anchors:
                    if anchor.get('source_id')!=sid or not isinstance(quote,str) or not quote:continue
                    text=bundle['sources'][sid]['observed_text'];start=anchor['start'];end=anchor['end']
                    position=text.find(quote,start,end)
                    while position!=-1:
                        positions.add(position);position=text.find(quote,position+1,end)
                if len(positions)==1:
                    position=next(iter(positions))
                    resolved=dict(source_id=sid,start=position,end=position+len(quote),quote=quote)
                    bound.extend(_batch_refs([resolved],bundle))
                    context_bindings.append(dict(original=deepcopy(ref),bound=[resolved],
                        basis='Unique occurrence inside an already bound repair/comparison quotation, not first occurrence in the file.'))
                elif allow_all_occurrences and isinstance(quote,str) and quote:
                    # Supporting context may cite a repeated literal without
                    # claiming one exact target field. Keep EVERY occurrence;
                    # comparisons and target localization remain strict.
                    text=bundle['sources'][sid]['observed_text'];positions=[];position=text.find(quote)
                    while position!=-1:
                        positions.append(position);position=text.find(quote,position+1)
                    if not positions:raise
                    resolved=[dict(source_id=sid,start=p,end=p+len(quote),quote=quote) for p in positions]
                    bound.extend(_batch_refs(resolved,bundle))
                    context_bindings.append(dict(original=deepcopy(ref),bound=resolved,
                        basis='All exact occurrences retained for a supporting quotation; no single target location selected and no additional evidence weight.'))
                else:raise
        if kind and any(bundle['sources'][r['source_id']]['kind']!=kind for r in bound):
            raise ValueError('Final comparison needs final-artifact evidence')
        for r in bound:
            key=fingerprint(r)
            observations[key]=dict(r,source_kind=bundle['sources'][r['source_id']]['kind'])
        return bound

    for cid in focus:
        item,allowed=rows[cid];assessment=item.get('assessment',{});comparison=item.get('comparison',{})
        decision=dict(check_id=cid,label=item['label'],route='AMA',reason='',
            expected_condition=item.get('expected_condition',item['label']),
            requirement_state='UNKNOWN',comparison_state=comparison.get('state','UNKNOWN'),
            repair=None,refs=[],input_errors=[])
        try:
            combined=item.get('comprehensive_assessment',{})
            support=_number(combined.get('combined_positive',assessment.get('comprehensive_support',assessment.get('required_support_score',0))))
            counter=_number(combined.get('combined_negative',assessment.get('comprehensive_refutation',assessment.get('not_required_support_score',0))))
            decision.update(support=support,counter_support=counter)
            if support>=min_support and counter==0:
                decision['requirement_state']='SUPPORTED' if support==1 else 'PREFERRED'
            elif counter==1 and support==0:decision['requirement_state']='REFUTED'
            elif support and counter:decision['requirement_state']='CONFLICT'
            if assessment.get('review_status') in INVALID_REVIEWS:
                raise ValueError('Scoring review has an unresolved input/output error')
            # Preserve original evidence and error diagnoses for the experts.
            for ref in item.get('requirement_refs',[]):
                decision['refs'].extend(bind([ref]))
            for evidence in item.get('bound_scoring_evidence',[]):
                decision['refs'].extend(bind([evidence['source_ref']]))
            if comparison.get('status')=='BOUND':
                decision['refs'].extend(bind(comparison.get('refs',[]),'final_artifact'))
            if decision['requirement_state']=='REFUTED':
                decision.update(route='CONTINUE',reason='This proposed requirement was refuted; no repair inferred.')
            elif decision['requirement_state'] in {'UNKNOWN','CONFLICT'}:
                decision['reason']='Requirement or competing interpretation remains unresolved.'
            elif comparison.get('status')!='BOUND' or comparison.get('state')=='UNKNOWN':
                decision['reason']='Final state is missing or not reliably compared.'
            elif comparison.get('state')=='MATCH':
                decision.update(route='CONTINUE',reason='Observed final state satisfies this supported requirement.')
            elif comparison.get('state')!='MISMATCH':
                raise ValueError('Invalid comparison state')
            else:
                repair=proposals.get(cid)
                if cid in duplicates:raise ValueError('Conflicting or duplicate repair proposals')
                if not repair:
                    decision['reason']='Deviation identified, but no concrete local repair plan is available.'
                elif (not isinstance(repair.get('target'),str) or not repair['target'].strip()
                        or not isinstance(repair.get('instruction'),str) or not repair['instruction'].strip()):
                    decision['reason']='Repair target or instruction is incomplete.'
                elif repair.get('operation') not in allowed:
                    decision['reason']='Repair exceeds the inspection operation scope.'
                elif (any(repair.get(key) is not True for key in ('within_scope','reversible'))
                      or (repair.get('preconditions_known') is not True
                          and not (repair.get('preconditions_known') is False and repair.get('mode')=='TRIAL'))):
                    decision['reason']='Repair preconditions, scope or reversibility remain unresolved.'
                elif repair.get('repair_failed') is True:
                    decision['reason']='The proposed local repair has already failed; request attribution.'
                elif repair.get('requires_method_change') is not False:
                    decision['reason']='A method change may be necessary; request expert attribution.'
                elif not decision['refs']:
                    decision['reason']='No bound basis for the local repair.'
                else:
                    mode=repair.get('mode','CONFIRMED' if support==1 else 'TRIAL')
                    if mode not in {'CONFIRMED','TRIAL'}:raise ValueError('Invalid repair mode')
                    if support<1 and mode!='TRIAL':raise ValueError('Preferred support cannot authorize a confirmed repair')
                    if mode=='TRIAL':
                        trial=repair.get('trial',{})
                        for key in ['hypothesis','write_scope','verification','rollback','accept_if','reject_if']:
                            if not isinstance(trial.get(key),str) or not trial[key].strip():
                                raise ValueError('Trial contract missing '+key)
                        if trial.get('commit_policy')!='LOCAL_ONLY_UNTIL_VALIDATED':
                            raise ValueError('A preferred trial must not authorize an irreversible commit')
                        assumptions=trial.get('assumption_check_ids',[])
                        if not isinstance(assumptions,list) or set(assumptions)-set(rows):
                            raise ValueError('Invalid trial assumption checks')
                        decision['refs'].extend(bind(trial.get('refs',[])))
                    decision.update(route='DIRECT',repair_mode=mode,
                        actor_phase='READ_ONLY_PREFLIGHT' if repair.get('preconditions_known') is False else 'LOCAL_EDIT',
                        reason='Bounded reversible trial of a preferred requirement.' if mode=='TRIAL'
                        else 'Supported deviation with a concrete bounded local repair.',repair=repair)
        except (ValueError,KeyError,TypeError) as exc:
            decision.update(route='AMA',reason='Inspection input requires investigation before repair.')
            decision['input_errors'].append(str(exc));errors.append({'check_id':cid,'error':str(exc)})
        decision['refs']=list({fingerprint(r):r for r in decision['refs']}.values())
        decisions.append(decision)
    # Literal binding does not establish semantic independence. The supplied
    # assessments remain fallible model/caller judgments and are archived.
    for decision in decisions:
        if decision['route']!='DIRECT':continue
        gate=[]
        for uid in unresolved:
            if uid==decision['check_id']:continue
            key=(decision['check_id'],uid);impact=impacts.get(key)
            result=dict(unknown_check_id=uid,effect='UNRESOLVED',reason='No assessment supplied.',refs=[])
            if impact:
                try:
                    if key in duplicate_impacts:raise ValueError('Duplicate uncertainty assessment')
                    if impact.get('effect') not in {'BLOCKING','INDEPENDENT','JOINT_TRIAL','UNRESOLVED'}:
                        raise ValueError('Invalid uncertainty effect')
                    if not isinstance(impact.get('reason'),str) or not impact['reason'].strip():
                        raise ValueError('Missing uncertainty rationale')
                    if impact['effect']=='JOINT_TRIAL':
                        repair=decision['repair'];trial=repair.get('trial',{})
                        target=rows[decision['check_id']][0];other=rows[uid][0]
                        context=trial.get('shared_context_id')
                        def contexts(row):
                            return {p.get('context_node_id') for p in row.get('score_provenance',{}).get('incoming_paths',[])}
                        shared_contexts=contexts(target) & contexts(other)
                        if context not in shared_contexts:
                            # Also accept an explicit namespaced identifier
                            # composed from three already-saved fields. Never
                            # strip arbitrary text to guess a context name.
                            def units_for(row,ctx):
                                return {p.get('sender_unit_id') for p in row.get('score_provenance',{}).get('incoming_paths',[])
                                        if p.get('context_node_id')==ctx}
                            resolved=[ctx for ctx in shared_contexts for unit in units_for(target,ctx) & units_for(other,ctx)
                                      if context==str(target.get('judgment_group'))+':'+str(ctx)+':'+str(unit)]
                            if len(set(resolved))==1:
                                context=resolved[0]
                                result['context_binding']=dict(original=trial.get('shared_context_id'),bound=context,
                                    basis='Exact saved judgment-group/context/proof-unit namespace.')
                        oa=other.get('assessment',{});oc=other.get('comprehensive_assessment',{})
                        positive=oc.get('combined_positive',oa.get('comprehensive_support',0))
                        negative=oc.get('combined_negative',oa.get('comprehensive_refutation',0))
                        if (decision.get('repair_mode')!='TRIAL' or uid not in trial.get('assumption_check_ids',[])
                                or not target.get('judgment_group') or target.get('judgment_group')!=other.get('judgment_group')
                                or not positive or negative or not context or context not in shared_contexts):
                            raise ValueError('Joint trial requires supported checks in the same judgment group and shared context')
                    result.update(effect=impact['effect'],reason=impact['reason'],
                                  refs=bind(impact.get('refs',[]),anchors=decision['refs'],allow_all_occurrences=True))
                except (ValueError,KeyError,TypeError) as exc:
                    result.update(effect='UNRESOLVED',reason=str(exc))
            gate.append(result)
        decision['uncertainty_gate']=gate
        decision['semantic_independence_verified']=False
        blockers=[r['unknown_check_id'] for r in gate if r['effect'] not in {'INDEPENDENT','JOINT_TRIAL'}]
        if blockers:
            decision.update(route='AMA',reason='Uncertainty blocks this repair or its relevance remains unresolved.',
                            proposed_repair=decision['repair'],repair=None,blocking_check_ids=blockers)
    direct=[r for r in decisions if r['route']=='DIRECT']
    # Unrelated UNKNOWNs are retained, not marked passed or automatically sent
    # to experts while an independently executable local repair is available.
    for decision in decisions:
        uid=decision['check_id']
        if direct and decision['route']=='AMA' and uid in unresolved and not decision['input_errors']:
            related=[g for d in direct for g in d.get('uncertainty_gate',[]) if g['unknown_check_id']==uid]
            if uid not in [d['check_id'] for d in direct] and len(related)==len(direct) and all(g['effect'] in {'INDEPENDENT','JOINT_TRIAL'} for g in related):
                decision.update(route='DEFER',reason='UNKNOWN retained; independent of the edit or covered by its explicit joint trial.')
    ama=[r for r in decisions if r['route']=='AMA']
    route='MIXED' if direct and ama else 'DIRECT' if direct else 'AMA' if ama else 'CONTINUE'
    return dict(schema='inspection_recovery_plan_v1',task_id=bundle['task_id'],run_id=bundle['run_id'],
        route=route,decisions=decisions,direct_check_ids=[r['check_id'] for r in direct],
        attribution_check_ids=[r['check_id'] for r in ama],
        deferred_check_ids=[r['check_id'] for r in decisions if r['route']=='DEFER'],
        unresolved_check_ids=unresolved,
        next_action='ACTOR' if direct else 'AMA' if ama else 'DEFER' if any(r['route']=='DEFER' for r in decisions) else 'CONTINUE',
        covered_check_ids=focus,excluded_from_focus=[cid for cid in rows if cid not in focus],
        source_observations=list(observations.values()),errors=errors,min_support=min_support,
        citation_context_bindings=context_bindings,
        model_calls=0,actor_executed=False,grader_read=False,task_completion_claimed=False,
        semantic_repair_assessments_independently_verified=False)


def direct_feedback(plan):
    messages=[]
    for row in plan['decisions']:
        if row['route']!='DIRECT':continue
        repair=row['repair']
        if row.get('actor_phase')=='READ_ONLY_PREFLIGHT':
            messages.append('Check '+row['check_id']+': '+row['label']+
                '\nRead-only prerequisite verification only. Do not edit, save, upload or submit anything.'+
                '\nTarget: '+repair['target']+'\nVerify identified sources: '+repair['trial']['verification']+
                '\nReport the verified parameters and unresolved facts, then stop for a new routing decision.')
            continue
        message='Check '+row['check_id']+': '+row['label']+'\nTarget: '+repair['target']+'\n'+repair['instruction']
        if row.get('repair_mode')=='TRIAL':
            trial=repair['trial']
            message+='\nThis is an exploratory local trial, not a confirmed correction. Do not submit or commit irreversible changes.'
            message+='\nVerify: '+trial['verification']+'\nRollback: '+trial['rollback']
            message+='\nAccept if: '+trial['accept_if']+'\nReject if: '+trial['reject_if']
        messages.append(message)
    return '\n\n'.join(messages)


def attribution_event(plan,*,iters,remaining):
    return dict(kind='inspection_attribution',iters=iters,remaining=remaining,
        inspection_leads=[{k:deepcopy(row[k]) for k in
            ('check_id','label','expected_condition','requirement_state','comparison_state','reason','input_errors')}
            for row in plan['decisions'] if row['route']=='AMA'],
        inspection_source_observations=deepcopy(plan['source_observations']),
        inspection_run_id=plan['run_id'])
