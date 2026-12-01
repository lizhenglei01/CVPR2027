"""Read-only maximum-score audit of saved run results, including continuations.

No Actor/evaluator/model calls. Alternative-model visual regrades remain a
separate score category and never replace the same-protocol maximum.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re

PASTED = {
1:1,2:1,3:1,4:.8333,5:1,7:.6,8:.96,10:0,12:1,13:1,
15:.8,18:1,19:1,20:.1,21:1,22:1,24:0,25:0,26:1,28:1,
29:.97,30:1,31:.71,34:.78,35:0,38:.88,40:1,42:.56,43:.5,44:1,
45:.95,46:1,47:1,48:None,49:.8,50:.67,51:0,52:1,53:.87,54:1,
56:None,57:.6153,58:None,59:.2,60:None,61:1,63:.6,64:.5,65:None,66:1,
67:.7188,68:1,69:1,70:1,72:1,73:1,76:.95,77:.72,79:.38,80:.8294,
81:1,82:.95,84:.99,85:.68,87:.84,88:1,89:.7,90:.8,91:.9719,92:1,
93:.91,94:1,98:None,100:1,101:.25,102:None,103:.74,104:.95,105:1,106:.39,107:1,108:None}
PASTED_RECOVERY = {4:1,8:1,10:1,20:1,29:1,34:1,35:1,38:1,45:1,76:1,101:1,106:.41}


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


def valid(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=1


def full_score(value):
    # Normalize binary summation roundoff only. A genuine near-full result
    # such as 0.9999898 is not full credit.
    return valid(value) and math.isclose(value,1.0,rel_tol=0,abs_tol=1e-12)


def inventory(results):
    accepted={};excluded=[]
    for path in results.rglob('result.json'):
        data=read(path)
        if not isinstance(data,dict):continue
        task=data.get('task');score=data.get('score')
        if not isinstance(task,str) or not task.startswith('task_') or not valid(score):continue
        grade=read(path.with_name('grading.json'));grade=grade if isinstance(grade,dict) else {}
        report=data.get('official_report',{});report=report if isinstance(report,dict) else {}
        witness=None;kind='EVALUATED_RUN'
        if data.get('official_evaluator_successful_calls',0)>0:
            witness='official_evaluator_successful_calls > 0'
        elif grade.get('status')=='complete':witness='grading.status = complete'
        elif grade.get('official_evaluator_unmodified') is True and grade.get('score')==score:
            witness='Unmodified evaluator grading agrees with continuation result';kind='EVALUATED_CONTINUATION'
        elif report.get('score')==score and isinstance(report.get('partial_scores'),dict) and report['partial_scores']:
            witness='Embedded recorded official report agrees with final result';kind='RECORDED_OFFICIAL_CONTINUATION'
        elif data.get('evaluation')=='offline_codex_relay_official_prompt' and data.get('official_prompt_verbatim') is True:
            witness='Saved actual visual regrade using another judge model';kind='ALTERNATIVE_VISUAL_MODEL_REGRADE'
        row=dict(task=task,score=score,result_path=str(path.resolve()),status=data.get('status'),
                 model=data.get('model'),kind=kind,witness=witness)
        if witness:accepted.setdefault(task,[]).append(row)
        else:excluded.append(row)
    for path in results.rglob('official_score.json'):
        data=read(path)
        if not isinstance(data,dict) or not valid(data.get('score')):continue
        actor=read(path.with_name('actor_result.json'))
        continuation=read(path.with_name('continuation_result.json'))
        if not isinstance(actor,dict):actor={}
        if not isinstance(continuation,dict):continuation={}
        task=data.get('task') or actor.get('task') or continuation.get('task')
        if not task:task=next((p for p in path.parts if re.fullmatch(r'task_\d{3}',p)),None)
        evaluator=str(data.get('evaluator',''))
        if not isinstance(task,str) or not task.startswith('task_') or 'official' not in evaluator.lower():continue
        # Separate evaluator output is accepted only alongside an actual Actor
        # continuation, not an unsupported score-only estimate.
        if not (actor.get('iters',0)>0 or actor.get('programs_run',0)>0):continue
        if continuation.get('task') and continuation['task']!=task:continue
        accepted.setdefault(task,[]).append(dict(task=task,score=data['score'],result_path=str(path.resolve()),
            status=actor.get('status'),model=actor.get('model'),kind='RECORDED_OFFICIAL_ACTOR_SCORE',
            witness='Separate official evaluator output plus archived actual Actor run',
            evaluator=evaluator,actor_result=str(path.with_name('actor_result.json').resolve())))
    return accepted,excluded


def display(value):
    if value is None:return '无有效评分'
    if full_score(value):return '1'
    if value==0:return '0'
    if .9999<value<1:return format(value,'.9g')
    return f'{value:.6f}'.rstrip('0').rstrip('.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    runs,excluded=inventory(a.results)
    rows=[]
    for number,pasted in PASTED.items():
        task=f'task_{number:03d}';records=runs.get(task,[])
        ordinary=[r for r in records if r['kind']!='ALTERNATIVE_VISUAL_MODEL_REGRADE']
        best=max((r['score'] for r in records),default=None)
        strict=max((r['score'] for r in ordinary),default=None)
        pasted_best=max([s for s in [pasted,PASTED_RECOVERY.get(number)] if s is not None],default=None)
        winner=[r for r in records if r['score']==best]
        rows.append(dict(task=f'T{number:03d}',pasted_base=pasted,pasted_recovery=PASTED_RECOVERY.get(number),
                         pasted_best=pasted_best,highest_archived_score=best,
                         highest_without_alternative_visual_judge=strict,valid_records=len(records),
                         full_score=full_score(best),full_score_without_alternative_visual_judge=full_score(strict),
                         score_kind=' / '.join(sorted({r['kind'] for r in winner})),
                         result_path=winner[0]['result_path'] if winner else None,
                         score_display=display(best)+('*' if best!=strict else '')))
    report=dict(scope=str(a.results.resolve()),tasks=len(rows),actor_calls=0,evaluator_calls=0,
                full_score_count=sum(r['full_score'] for r in rows),
                full_score_count_without_alternative_visual_judge=sum(r['full_score_without_alternative_visual_judge'] for r in rows),
                full_score_absolute_tolerance=1e-12,
                includes_recovery_continuations=True,includes_counterfactual_estimates=False,
                alternative_visual_judge_kept_separate=True,rows=rows,
                accepted_records=runs,excluded_unwitnessed_scored_records=excluded)
    (a.output/'AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    with (a.output/'MAX_SCORES.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['归档任务最高分核对','',f'范围：{a.results.resolve()}；清单共{len(rows)}项。',
           '包括实际评分的修复续跑；不纳入离线预计和未确认的自报分数。',
           '原样保留归档分数，不代表不同版本/模型的评分均可直接用于同一口径的统计。',
           '* T003最高归档1来自更换视觉模型的Relay复评；原正式评分最高0，二者单列。','']
    lines.extend([f"满分：{report['full_score_count']}题；不含T003换模型复评为{report['full_score_count_without_alternative_visual_judge']}题。",
                  '统计同时读取result.json和有实际Actor记录支持的official_score.json；1e-12内的浮点误差视为满分。',''])
    for r in rows:
        lines.append(f"{r['task']}\t{r['score_display']}\t{r['result_path']}")
    (a.output/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print('TASKS',len(rows))
    print('FULL SCORE TASKS',report['full_score_count'],'EXCLUDING ALTERNATIVE VISUAL JUDGE',report['full_score_count_without_alternative_visual_judge'])
    print('EMPTY ENTRIES')
    for r in rows:
        if r['pasted_base'] is None:print(r['task'],r['score_display'],r['valid_records'])
    print('DISCREPANCIES (>0.005, beyond ordinary rounding)')
    for r in rows:
        if r['pasted_best'] is not None and r['highest_archived_score'] is not None and abs(r['pasted_best']-r['highest_archived_score'])>.005:
            print(r['task'],r['pasted_best'],'->',r['score_display'])
    print('MARKDOWN TABLE')
    print('| 任务 | 最高分 | 任务 | 最高分 | 任务 | 最高分 |')
    print('|---|---:|---|---:|---|---:|')
    for start in range(0,len(rows),3):
        cells=[]
        for r in rows[start:start+3]:cells.extend([r['task'],r['score_display']])
        cells+=['','']*(3-len(rows[start:start+3]))
        print('| '+' | '.join(cells)+' |')


if __name__=='__main__':main()
