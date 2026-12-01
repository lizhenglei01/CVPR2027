#!/usr/bin/env python3
"""Archive old T004 steps plus new attribution/Actor records; execute nothing."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'results/task_004/seed0_rsi_parallel_20261009_125706'
WORK=ROOT/'runtime_runs/t004_actor_link_repair_20261031'
RELATIONS=ROOT/'runtime_runs/t004_check_relation_graph_20261031'
OUTPUT=ROOT/'results/task_004/seed0_t004_link_continuation_20261031'

def read(p):return json.loads(p.read_text())
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def digest(p):return sha256(p.read_bytes()).hexdigest()
def steps(p):return sorted(p.glob('iter_*'),key=lambda p:int(p.name.split('_')[-1]))

def main():
    final=read(WORK/'FINAL_RESULT.json')
    if OUTPUT.exists():raise FileExistsError(OUTPUT)
    shutil.copytree(SOURCE,OUTPUT)
    for name in ['result.json','grading.json','grading_checkpoint.json','transcript.json']:
        p=OUTPUT/name
        if p.exists():p.rename(OUTPUT/('original_'+name))
    old=steps(SOURCE);index=[];copies=[]
    for i,p in enumerate(old,1):
        for f in p.rglob('*'):
            if f.is_file():
                dest=OUTPUT/p.name/f.relative_to(p)
                assert digest(f)==digest(dest)
                copies.append({'source':str(f),'path':str(dest.relative_to(OUTPUT)),'sha256':digest(f)})
        index.append({'iter':i,'phase':'original_archived_actor_step','source':str(p),'reexecuted':False})
    attr=OUTPUT/('iter_'+str(len(index)+1).zfill(2));attr.mkdir()
    paths=[WORK/'frozen_plan.json',WORK/'actor_handoff.json',RELATIONS/'execution.json',
           RELATIONS/'validated/relation_graph.json',RELATIONS/'validated/relation_analysis.json',
           RELATIONS/'validated/comprehensive/comprehensive_scores.json',RELATIONS/'validated/FINAL_AUDIT.json']
    for p in paths:shutil.copy2(p,attr/p.name)
    for folder in ['construction','citation_repair','validated']:
        shutil.copytree(RELATIONS/folder,attr/'relation_analysis'/folder,
            ignore=shutil.ignore_patterns('__pycache__','empty_workspace','model_transport'))
    shutil.copytree(ROOT/'runtime_runs/t004_joint_check_scoring_20261031',attr/'frozen_evidence_scoring',
        ignore=shutil.ignore_patterns('__pycache__','empty_workspace','model_transport'))
    (attr/'trace.txt').write_text('已有离线归因记录：第19页引用链接候选获得0.5间接支持；用户授权在恢复成品中仅补对应论文链接，再实际评分。该目录为归因材料归档，不是新Actor轮次。\n')
    index.append({'iter':len(index)+1,'phase':'offline_attribution_and_authorized_handoff','actor_record':False})
    first=len(index)+1
    for p in steps(WORK/'actor'):
        n=len(index)+1;dst=OUTPUT/('iter_'+str(n).zfill(2));shutil.copytree(p,dst)
        entry={'iter':n,'phase':'continuation_actor_step','source':str(p),'source_iter':p.name,'reexecuted':False}
        write(dst/'continuation_origin.json',entry);index.append(entry)
    # Operational logs and evaluator outputs remain distinct from Actor turns.
    evidence=OUTPUT/'continuation_evidence';evidence.mkdir()
    for name in ['frozen_plan.json','actor_handoff.json','actor_config.json','actor_route.json','run.py','run.log',
        'actual_diff.json','persisted_links.json','FINAL_RESULT.json','status.json','session_closed.json',
        'baseline_before_actor.pptx','after_actor.pptx','final_presentation.pptx']:
        p=WORK/name
        if p.exists():shutil.copy2(p,evidence/name)
    shutil.copytree(WORK/'sealed_evaluation',OUTPUT/'evaluations')
    shutil.copy2(WORK/'final_presentation.pptx',OUTPUT/'final_presentation.pptx')
    original=read(OUTPUT/'original_transcript.json');new=read(WORK/'actor/transcript.json')
    joined=deepcopy(original);offset=len(joined['messages']);joined['messages'].extend(new['messages'])
    joined['segments']=[{'phase':'original','messages_start':0,'messages_end':offset,'source':'original_transcript.json'},
        {'phase':'actor_continuation','first_iter':first,'last_iter':len(index),'messages_start':offset,
         'messages_end':len(joined['messages']),'system':new['system'],'source':str(WORK/'actor/transcript.json')}]
    write(OUTPUT/'transcript.json',joined);write(OUTPUT/'trajectory_index.json',index)
    write(OUTPUT/'original_copy_hashes.json',copies)
    write(OUTPUT/'score_history.json',[{'phase':'restored_baseline','score':final['baseline']},
        {'phase':'after_actual_actor_repair','score':final['after'],'entrypoint':final['evaluation_entrypoint']}])
    write(OUTPUT/'grading.json',{'score':final['after'],'baseline':final['baseline'],'delta':final['delta'],
        'official_evaluator_unmodified':True,'entrypoint':final['evaluation_entrypoint']})
    write(OUTPUT/'result.json',{'task':'task_004','status':'continuation_evaluated','score':final['after'],
        'baseline_score':final['baseline'],'delta':final['delta'],'iters':len(index),
        'original_actor_iters':len(old),'attribution_records':1,'continuation_actor_iters':final['actor_iters'],
        'actual_actor_continuation':True,'original_steps_reexecuted':False,
        'source_final_was_reconstructed':True,'final_artifact':'final_presentation.pptx',
        'final_sha256':digest(OUTPUT/'final_presentation.pptx')})
    (OUTPUT/'README.txt').write_text(
        f'T004连续归档：原{len(old)}轮＋已有归因1条＋实际Actor续作{final["actor_iters"]}轮。\n'
        f'恢复基线{final["baseline"]}，实际补链接后评分{final["after"]}。\n'
        '原步骤只复制，不重跑。评分单独保存，不计Actor轮次。原最终PPT由同次脚本重建，恢复后重新评分确认基线。\n')
    print(json.dumps({'output':str(OUTPUT),'score':final['after'],'records':len(index)},ensure_ascii=False))

if __name__=='__main__':main()
