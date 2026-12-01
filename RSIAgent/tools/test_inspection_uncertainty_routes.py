"""Same post-inspection repair feasibility review on eleven saved cases.

No successful handoffs, old AMA candidates, repair outcomes, Actor or evaluator
are read. Scores stay frozen. Model proposes plans/uncertainty effects; the
program binds citations and applies the same Router to every case.
"""
from copy import deepcopy
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mam.inspection_repair_review import PROMPT,prepare_input,apply_review,attach_score_provenance
from mam.store import atomic_json
from tools.run_parallel_field_review import execute


def read(path):return json.loads(Path(path).read_text())


def archives():
    base=ROOT/'runtime_runs/ama_remaining_hierarchy_20261104'
    generation={'t010':'generation_retry2','t020':'generation','t034':'generation_retry2',
                't035':'generation_retry','t038':'generation','t045':'generation','t101':'generation_retry'}
    for task,suffix in generation.items():
        prior=base/task/suffix;scored=base/task/'scoring_resume'
        yield task,read(prior/'evidence_bundle.json'),read(scored/'check_generation/check_tree.json')
    prior=ROOT/'runtime_runs/t029_t076_hierarchical_evidence_trial_20261104'
    for task in ['t029','t076']:
        yield task,read(prior/task/'evidence_bundle.json'),read(prior/task/'check_generation/check_tree.json')
    root=ROOT/'runtime_runs/t004_check_relation_graph_20261031/validated/comprehensive'
    t004=attach_score_provenance(read(root/'CHECK_TREE.json'),read(root/'new_support_scores.json')['summaries'],
                               read(root/'relation_graph_used.json'),read(root/'proof_unit_audit.json'))
    for g in t004['groups']:
        for sub in g['subgroups']:
            for item in sub['items']:
                paths=item['score_provenance']['incoming_paths']
                # The archived alignment declares a common judgment dimension.
                align=next((p['hypothesis_alignment'] for p in paths if p.get('hypothesis_alignment')),None)
                if align:item['judgment_group']=align['judgment_group']
    yield ('t004',read(ROOT/'runtime_runs/t004_generation_reference_scoring_20261031/evidence_bundle.json'),t004)
    base=ROOT/'runtime_runs/t008_library_field_review_20261031'
    bundle=read(base/'evidence_bundle.json');fields=read(base/'field_scope.json')['fields']
    scores={r['id']:r for r in read(base/'field_results.json')}
    summaries={r['object_id']:r for r in read(base/'support_scores.json')['summaries']}
    analysis=read(base/'analysis.json')
    families={r['field_id']:r for r in read(ROOT/'runtime_runs/t008_five_expense_family_scores_20261031/FAMILY_SCORES.json')}
    groups={}
    for field in fields:
        cid=field['id'];assessment=deepcopy(scores[cid])
        expected=list(summaries[cid]['hypothesis_statements'].values())[0]
        if cid in families:
            card=families[cid];family=card['preferred_family']
            expected='费用类别应为 '+family+'，保留原费用子类型。'
            assessment.update(comprehensive_support=card['scores'][family]['total'],
                comprehensive_refutation=max(v['total'] for k,v in card['scores'].items() if k!=family))
        item=dict(id=cid,label=field['control_id'],scope=field['target_node_id'],expected_condition=expected,
                  judgment_group='category_family' if cid in families else field.get('judgment_group'),
                  assessment=assessment,bound_scoring_evidence=deepcopy(analysis['objects'][cid]['evidence']))
        groups.setdefault(field['target_node_id'],[]).append(item)
    tree=dict(task_id=bundle['task_id'],run_id=bundle['run_id'],groups=[dict(id='report',label='报销单填写',
        operation='FILL',allowed_operations=['FILL','SUBMIT'],subgroups=[dict(id=key,label=key,items=items)
            for key,items in groups.items()])])
    family_root=ROOT/'runtime_runs/t008_five_expense_family_scores_20261031'
    tree=attach_score_provenance(tree,read(family_root/'support_scores.json')['summaries'],
        read(ROOT/'runtime_runs/t008_relational_completion_20261029/validated_v2/evidence_graph.json'),
        read(family_root/'proof_unit_audit.json'),read(family_root/'proof_graph.json'))
    yield 't008',bundle,tree


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--parallel-models',type=int,default=10)
    parser.add_argument('--summarized-history',action='store_true',
                        help='Use saved step summaries and bound quotes, never head/tail truncation.')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    workspace=args.output.resolve()/'empty_model_workspace';workspace.mkdir()
    os.environ.update(RSIAGENT_LLM_BACKEND='codex_relay',CODEX_RELAY_CWD=str(workspace),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str(args.output.resolve()/'model_transport'),
        CODEX_RELAY_DISABLE_HOST_TOOLS='1',CODEX_RELAY_DISABLE_APPS='1')
    jobs=[];saved={}
    for task,bundle,tree in archives():
        if args.cases and task not in args.cases:continue
        navigation=None
        if args.summarized_history:
            if task=='t008':
                navigation=read(ROOT/'runtime_runs/t008_library_field_review_20261031/navigation_input.json')['history_navigation']
            else:
                gen=({'t010':'generation_retry2','t020':'generation','t034':'generation_retry2',
                      't035':'generation_retry','t038':'generation','t045':'generation','t101':'generation_retry'})
                prior=(ROOT/'runtime_runs/ama_remaining_hierarchy_20261104'/task/gen[task] if task in gen else
                       ROOT/'runtime_runs/t029_t076_hierarchical_evidence_trial_20261104'/task if task in {'t029','t076'} else
                       ROOT/'runtime_runs/t004_generation_reference_scoring_20261031')
                context=read(prior/'comparison_context_not_sent_to_scoring.json')
                navigation=[dict(iteration=s['iteration'],sentence=s.get('sentence',''),evidence_positions=s.get('evidence',[]))
                            for s in context['history_steps']]
        packet=prepare_input(bundle,tree,navigation);packet['batch_id']=task
        if len(json.dumps(packet,ensure_ascii=False))+len(PROMPT)>1048576:
            raise ValueError('Input exceeds backend limit; no request sent and no truncation performed')
        atomic_json(args.output/task/'evidence_bundle.json',bundle)
        atomic_json(args.output/task/'frozen_tree.json',tree)
        atomic_json(args.output/task/'prepared_input.json',packet)
        jobs.append(dict(packet=packet,prompt=PROMPT,role='inspection_repair_feasibility',
                         output=str(args.output/task/'model')))
        saved[task]=(bundle,tree)
        print('PREPARED',task,'checks',len(packet['checks']),'unsettled',len(packet['unsettled_check_ids']),
              'chars',len(json.dumps(packet,ensure_ascii=False)),flush=True)
    status=dict(status='PREPARED',cases=list(saved),actor_calls=0,evaluator_calls=0,
                old_expert_candidates_supplied=False,old_successful_handoffs_supplied=False,
                scores_changed=False,model_role='Propose bounded plans and assess UNKNOWN interference, not four-expert attribution.')
    atomic_json(args.output/'execution.json',status)
    (args.output/'prompt.txt').write_text(PROMPT)
    if not args.execute:return
    status['status']='RUNNING';atomic_json(args.output/'execution.json',status)
    started=time.monotonic();responses=execute(jobs,min(args.parallel_models,len(jobs)))
    atomic_json(args.output/'responses.json',responses)
    report=[]
    for task,(bundle,tree) in saved.items():
        response=responses.get(task,{})
        result=apply_review(bundle,tree,response.get('raw',{}))
        for name,value in result.items():atomic_json(args.output/task/(name+'.json'),value)
        plan=result['recovery_plan']
        row=dict(task=task,route=plan['route'],next_action=plan['next_action'],
                 checks=len(plan['covered_check_ids']),unsettled=len(plan['unresolved_check_ids']),
                 direct=plan['direct_check_ids'],expert_pending=len(plan['attribution_check_ids']),
                 deferred=len(plan['deferred_check_ids']),model_error=response.get('error'),
                 validation_errors=len(result['validation_errors']),reason=result['model_reason'],
                 seconds=response.get('metrics',{}).get('seconds'))
        if response.get('error'):
            row.update(route='NOT_EVALUATED',next_action='INPUT_OR_MODEL_ERROR')
        report.append(row)
        print('ROUTED',json.dumps(row,ensure_ascii=False),flush=True)
    status.update(status='COMPLETE_WITH_ERRORS' if any(r.get('model_error') for r in report) else 'COMPLETE',
                  seconds=time.monotonic()-started,results=report)
    atomic_json(args.output/'execution.json',status)
    atomic_json(args.output/'SUMMARY.json',report)


if __name__=='__main__':main()
