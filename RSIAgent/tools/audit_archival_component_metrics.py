"""Compute descriptive component aggregates from saved scores and provenance.

This is not a controlled ablation: untested branches retain the same baseline,
and historical expert/Skill/Memory implementations are not all four experts.
No model, Actor or evaluator is run.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from audit_saved_task_maxima import full_score

HIERARCHY_RUNS={
    'seed0_t004_link_continuation_20261031',
    'seed0_t008_actor_category_continuation_20261031',
}


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


def classify(record):
    path=Path(record['result_path']);data=read(path)
    transcript=read(path.with_name('transcript.json'))
    messages=transcript.get('messages',[]) if isinstance(transcript,dict) else []
    opening=str(messages[0].get('content','')) if messages else ''
    if path.parent.name in HIERARCHY_RUNS:
        return 'HIERARCHICAL_INSPECTION','Archived check/evidence analysis followed by actual Actor continuation.'
    if data.get('actor_executed_continuation') is False:
        return 'MANUAL_PROBE','Explicitly records that Actor did not execute the continuation.'
    if record.get('kind')=='RECORDED_OFFICIAL_ACTOR_SCORE':
        continuation=read(path.with_name('continuation_result.json'))
        actor=read(path.with_name('actor_result.json'))
        return 'EXPERT_WITH_EXTRA_USER_REQUEST',dict(
            source='Separate official score plus continuation and actual Actor record.',
            additional_request_present='Follow-up request from the user:' in opening,
            continuation=continuation,actor=actor)
    skill_markers=['LOADED SKILL:','SKILL REFERENCE:','Apply this reusable plan-comparison Skill',
                   'validate-and-refine-shotcut-title-animation/SKILL']
    matched=[x for x in skill_markers if x in opening]
    if matched:
        return 'INJECTED_SKILL_OR_MEMORY',dict(opening_markers=matched,
            reason='An injected procedure is an intervention even if online MAM counters are absent.')
    mode=str(data.get('mode',''))
    mam=data.get('mam')
    # An enabled experimental arm is not evidence that an intervention ran.
    # Require explicit zero counters, inactive components and disabled Memory;
    # do not infer non-intervention from missing metadata or a final null alone.
    if (data.get('arm')=='mam' and isinstance(mam,dict)
            and mam.get('mam_llm_calls')==0 and mam.get('evolution_attempts')==0
            and mam.get('active')=={'memory':None,'skill':None}
            and isinstance(data.get('memory'),dict) and data['memory'].get('mode')=='off'
            and not mam.get('initial_memory_reuses',0)
            and not mam.get('candidate_activations',0)
            and not mam.get('candidate_context_deliveries',0)
            and 'post_score_repair' not in data
            and not data.get('actual_actor_continuation')
            and mode not in {'same_vm_turn_24_continuation','chronological_archived_and_online_continuation'}):
        return 'BASELINE',dict(
            reason='MAM-enabled arm with explicit zero intervention calls and evolutions, no active Memory/Skill or continuation; count actual intervention rather than directory label.',
            mam_llm_calls=0,evolution_attempts=0,memory_mode='off',active=mam['active'])
    if (data.get('arm')=='mam' or 'mam' in data or 'post_score_repair' in data
            or (path.parent/'mam').exists() or data.get('actual_actor_continuation') is True
            or mode in {'same_vm_turn_24_continuation','chronological_archived_and_online_continuation'}):
        return 'HISTORICAL_EXPERT_GUIDED_RECOVERY',dict(
            arm=data.get('arm'),has_mam_summary='mam' in data,
            has_post_score_repair='post_score_repair' in data,mam_directory=(path.parent/'mam').exists(),mode=mode)
    return 'BASELINE','No archived recovery controller, repair continuation or injected Skill found in this run.'


def metrics(scores):
    return dict(tasks=len(scores),Partial=100*math.fsum(scores.values())/len(scores),
                Binary=100*sum(full_score(x) for x in scores.values())/len(scores),
                full_score_tasks=sum(full_score(x) for x in scores.values()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('audit',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    audit=read(a.audit);tasks=['task_'+r['task'][1:] for r in audit['rows']]
    categories={task:{} for task in tasks};records=[]
    for task in tasks:
        for record in audit['accepted_records'].get(task,[]):
            category,basis=classify(record)
            row=dict(record,category=category,classification_basis=basis,
                     result_sha256=hashlib.sha256(Path(record['result_path']).read_bytes()).hexdigest())
            categories[task].setdefault(category,[]).append(row);records.append(row)
    base={};winners={};expert={};hierarchy={};without_extra={};per_task=[]
    for task in tasks:
        source=categories[task].get('BASELINE',[])
        if not source:raise ValueError('No independently identifiable baseline for '+task)
        b=max(source,key=lambda r:r['score']);base[task]=b['score'];winners[task]=b
        expert_rows=[r for r in records if r['task']==task and r['category'] not in
                     {'BASELINE','MANUAL_PROBE','HIERARCHICAL_INSPECTION'}]
        hierarchy_rows=categories[task].get('HIERARCHICAL_INSPECTION',[])
        e=max([b]+expert_rows,key=lambda r:r['score']);h=max([b]+hierarchy_rows,key=lambda r:r['score'])
        conservative=max([b]+[r for r in expert_rows if r['category']!='EXPERT_WITH_EXTRA_USER_REQUEST'],key=lambda r:r['score'])
        expert[task]=e['score'];hierarchy[task]=h['score'];without_extra[task]=conservative['score']
        both=max(e['score'],h['score'])
        saved=next(r['highest_archived_score'] for r in audit['rows'] if 'task_'+r['task'][1:]==task)
        if not math.isclose(both,saved,rel_tol=0,abs_tol=1e-12):
            raise ValueError('Component inventory does not reconcile with archived maximum for '+task)
        per_task.append(dict(task=task.replace('task_','T'),baseline=b['score'],expert_guided=expert[task],
            hierarchical=hierarchy[task],both=both,expert_tested=bool(expert_rows),hierarchical_tested=bool(hierarchy_rows),
            baseline_path=b['result_path'],expert_best_path=e['result_path'],hierarchical_best_path=h['result_path'],
            expert_winning_category=e['category'],
            baseline_carry_for_untested_branch=True))
    both={t:max(expert[t],hierarchy[t]) for t in tasks}
    conservative_both={t:max(without_extra[t],hierarchy[t]) for t in tasks}
    result=dict(table={
        'Actor–Verifier (Baseline)':metrics(base),
        '+ Expert-Guided Recovery (historical mixed implementations)':metrics(expert),
        '+ Hierarchical Inspection (observed cases; baseline elsewhere)':metrics(hierarchy),
        '+ Both (Task-wise Best)':metrics(both)},
        excluding_extra_user_request={
            'Expert-Guided Recovery':metrics(without_extra),'Both (Task-wise Best)':metrics(conservative_both)},
        tasks=len(tasks),actor_calls=0,evaluator_calls=0,strict_controlled_ablation=False,
        expert_tested_tasks=sum(r['expert_tested'] for r in per_task),
        hierarchical_tested_tasks=sum(r['hierarchical_tested'] for r in per_task),
        limitations=['Expert row contains early single attribution, four/five experts, Skill and Memory variants; it is not literal four-expert-only.',
                     'Untested recovery branches use their baseline values, not zero; this is descriptive archival aggregation, not all branches run on all tasks.',
                     'Best observed attempts used different budgets, models and development versions.',
                     'T003 alternative visual judge score is common to all rows; T082 has an additional user-requested continuation, with a separate excluding-extra-request view.'],
        per_task=per_task,classified_records=records)
    (a.output/'AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    with (a.output/'PER_TASK.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(per_task[0]));w.writeheader();w.writerows(per_task)
    lines=['归档组件贡献统计（非严格同预算消融）','',
           '| Model / Method | Partial ↑ | Binary ↑ | 满分任务 |',
           '|---|---:|---:|---:|']
    for label,m in result['table'].items():lines.append(f"| {label} | {m['Partial']:.2f} | {m['Binary']:.2f} | {m['full_score_tasks']}/{m['tasks']} |")
    lines.extend(['','口径：同一82题；各分支有实际恢复记录则取该路线与基线较高分，未测分支沿用该题基线。',
                  f"历史归因/Skill/Memory分支有记录的任务{result['expert_tested_tasks']}题；层次化分支有实际Actor修复评分的任务{result['hierarchical_tested_tasks']}题。",
                  '历史归因行不能直接命名为四专家消融：含早期单归因、四专家、五专家、Skill复用及带额外用户请求的续跑。',
                  'T003换视觉模型复评对所有行使用相同值1；T076仅消除1e-12浮点误差，T084不计满分。',
                  '若剔除T082额外用户请求续跑：'])
    for label,m in result['excluding_extra_user_request'].items():
        lines.append(f"{label}: Partial {m['Partial']:.2f}; Binary {m['Binary']:.2f}; {m['full_score_tasks']}/82")
    (a.output/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
