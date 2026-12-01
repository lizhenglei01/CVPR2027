#!/usr/bin/env python3
"""Concurrent complete-source summaries, then candidate checks; stop before scoring."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
import shutil
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.offline_step_ledger import build_step_ledger
from mam.store import atomic_json
from tools.run_step_history_batch import run as history_lane
from mam.step_history_batch import PROMPT as HISTORY_PROMPT,build_batches,validate_result
from tools.run_summary_check_pipeline import material_lane,build_inputs,validate_candidates,render_tree,TREE_PROMPT,load_prepared
from tools.run_parallel_field_review import execute

PROMPT=TREE_PROMPT+'''\n本次只生成检查项，绝不返回review、强度、分数、成功/失败或归因结论。
所有四类输入均可用于定位检查范围：原题、初始材料、同次最终状态、完整历史逐步摘要。
初始材料的可见值、历史决定和最终状态不自动成为应填值或规范要求。应用源码属于原始
界面/行为材料，依实际任务范围使用，不能把无关技术属性都列为必查项目。声明与
工具直接读取要分开；原始问答是当时记录，不是本次新的授权。最终材料若只有状态观察，
不能把它冒充最终导出文件。只列待核查问题，不预判该问题的答案。
每项额外返回expected_condition，写清所提议的目标要求；候选全部保留。
'''


def ensure_complete_history(ledger,history,out,parallel_models=10):
    missing={s['iteration'] for s in history if s['status'] in {'SUMMARY_MISSING','CITATION_LOCALIZATION_ERROR'} or not s.get('evidence')}
    if not missing:return history
    atomic_json(out/'STEPS_before_recovery.json',history)
    audit=[];batches=build_batches(ledger,parallel_models,include_all_step_records=True)
    for attempt in range(1,3):
        jobs=[]
        for b in batches:
            selected=[s for s in b['steps'] if s['iteration'] in missing]
            if selected:
                packet={**b,'steps':selected}
                jobs.append({'packet':packet,'prompt':HISTORY_PROMPT+'\n只返回合法JSON；引文若含双引号或换行，必须进行JSON转义。',
                    'role':'step_summary_format_recovery','output':str(out/f'recovery_{attempt:02d}'/b['batch_id'])})
        print('RECOVER only missing history summaries',sorted(missing),flush=True)
        replies=execute(jobs,min(parallel_models,len(jobs)))
        replacement={}
        for j in jobs:
            reply=replies[j['packet']['batch_id']]
            rows,issues=validate_result(j['packet'],reply.get('raw') or {})
            replacement.update({r['iteration']:r for r in rows})
            audit.append({'attempt':attempt,'batch':j['packet']['batch_id'],'error':reply.get('error'),'issues':issues})
        history=[replacement.get(r['iteration'],r) for r in history]
        missing={s['iteration'] for s in history if s['status'] in {'SUMMARY_MISSING','CITATION_LOCALIZATION_ERROR'} or not s.get('evidence')}
        atomic_json(out/'STEPS.json',history);atomic_json(out/'recovery_audit.json',audit)
        if not missing:break
    if missing:raise RuntimeError('Cannot generate checks with missing history summaries: '+str(sorted(missing)))
    lines=[]
    for row in history:
        locations=list(dict.fromkeys(r['path']+':'+str(r['line']) for r in row['evidence']))
        lines.append('第'+str(row['iteration'])+'步：'+row['sentence']+'（证据：'+'；'.join(locations)+'）')
    (out/'STEPS.txt').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'recovery_status.json',{'status':'COMPLETE','steps':len(history),'missing_steps':0,'new_calls':len(audit),
        'existing_valid_summaries_reused':True,'failed_attempts_preserved':True})
    return history


def run(manifest_path,output,parallel_models=10,reuse_prepared=None):
    mp=Path(manifest_path).resolve(strict=True);manifest=json.loads(mp.read_text());out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    if type(parallel_models) is not int or parallel_models<1:raise ValueError('Invalid preparation parallelism')
    out.mkdir(parents=True);(out/'empty_model_workspace').mkdir()
    os.environ.update(RSIAGENT_LLM_BACKEND='codex_relay',CODEX_RELAY_CWD=str(out/'empty_model_workspace'),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str(out/'model_transport'))
    started=time.monotonic();ledger=build_step_ledger(manifest['run_path'])
    atomic_json(out/'step_ledger.json',ledger);atomic_json(out/'input_manifest.json',manifest)
    status={'status':'SUMMARIZING_BOTH_LANES','task_id':manifest['task_id'],'run_id':ledger['run_id'],
        'history_steps':len(ledger['steps']),'asset_parallel_limit':parallel_models,
        'history_parallel_limit':parallel_models,'lanes_concurrent':True,'input_truncated':False,
        'actor_executed':False,'grader_read':False,'scoring_performed':False,'relation_graph_built':False}
    atomic_json(out/'execution.json',status)
    if reuse_prepared:
        ledger,materials,summaries,history=load_prepared(reuse_prepared,manifest)
        for lane in ['material_summaries','history_summaries']:
            shutil.copytree(Path(reuse_prepared)/lane,out/lane)
        atomic_json(out/'prepared_reuse.json',{'source':str(Path(reuse_prepared).resolve()),
            'source_hashes_rechecked':True,'old_checklists_scores_or_diagnoses_loaded':False})
        print('REUSE completed hash-verified summaries; repair missing history only',flush=True)
    else:
        print('START asset and complete-history lanes concurrently; each limit',parallel_models,flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            af=pool.submit(material_lane,manifest,out/'material_summaries',parallel_models)
            hf=pool.submit(history_lane,out/'step_ledger.json',out/'history_summaries',parallel_models,True)
            materials,summaries=af.result();history=hf.result()
    history=ensure_complete_history(ledger,history,out/'history_summaries',parallel_models)
    summary_seconds=time.monotonic()-started
    bundle,packet=build_inputs(manifest,ledger,materials,summaries,history)
    atomic_json(out/'evidence_bundle.json',bundle)
    # Unlike the normative scoring entrypoint, generation sees all four classes.
    atomic_json(out/'generation_input.json',packet)
    status.update(status='GENERATING_CHECK_TREE',summary_seconds=summary_seconds,
        materials=len(materials),history_summaries=len(history))
    atomic_json(out/'execution.json',status)
    folder=out/'check_generation';folder.mkdir();(folder/'prompt.txt').write_text(PROMPT)
    job={'packet':dict(packet,batch_id='all_check_candidates'),'prompt':PROMPT,
        'role':'generate_checks_only','output':str(folder)}
    print('START one global check-tree generation from task/assets/final observations/history summaries; no scoring',flush=True)
    begin=time.monotonic();response=execute([job],1)['all_check_candidates']
    if response.get('error'):raise RuntimeError(response['error'])
    result=validate_candidates(bundle,response['raw'])
    atomic_json(out/'CHECK_TREE.json',result);(out/'CHECK_TREE.txt').write_text(render_tree(result))
    status.update(status='COMPLETE',total_seconds=time.monotonic()-started,generation_seconds=time.monotonic()-begin,
        materials=len(materials),history_summaries=len(history),groups=len(result['groups']),
        subgroups=sum(len(g['subgroups']) for g in result['groups']),checks=result['leaves'],
        all_candidates_retained=result['leaves']==result['retained_candidates'],
        candidate_citation_errors=len(result['validation_errors']),
        summary_citation_errors=len(packet['source_citation_errors']),
        missing_history_summaries=sum(s['status']=='SUMMARY_MISSING' for s in history),
        generation_model_calls=1,initial_assets_only=False,all_four_inputs_used=True,
        semantic_coverage_guaranteed=False)
    atomic_json(out/'execution.json',status);print(json.dumps(status,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--parallel-models',type=int,default=10)
    p.add_argument('--reuse-prepared',type=Path)
    a=p.parse_args();run(a.manifest,a.output,a.parallel_models,a.reuse_prepared)
