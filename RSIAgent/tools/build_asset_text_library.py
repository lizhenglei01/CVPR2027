#!/usr/bin/env python3
"""Prepare explicit initial assets once, then name/transcribe them in parallel."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.asset_text_library import PROMPT,expand_assets,extract_text,save_asset,digest
from mam.store import atomic_json
from tools.run_parallel_field_review import execute


def run(manifest_path,output,work,parallel_models=10):
    out,work=Path(output).resolve(),Path(work).resolve()
    for p in [out,work]:
        if p.exists() and any(p.iterdir()):raise ValueError('Use new output directories')
        p.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(manifest_path).read_text())
    bundle=json.loads(Path(manifest['existing_text_bundle']).read_text()) if manifest.get('existing_text_bundle') else {'sources':{}}
    records=expand_assets(manifest['assets'],work/'original_members');jobs=[];extractions={};errors=[]
    start=time.perf_counter()
    for r in records:
        r.update(task_id=manifest.get('task_id'),run_id=manifest.get('run_id'),origin='TASK_ASSET')
        try:
            extraction=extract_text(r,bundle);extractions[r['asset_id']]=extraction
            image=extraction['status']=='IMAGE_REQUIRES_TRANSCRIPTION'
            packet={'batch_id':r['asset_id'],'original_filename':r['original_filename'],
                'original_asset':r['original_path'],'archive_member':r.get('archive_member'),
                'sha256':r['sha256'],'extraction_status':extraction['status'],
                'extracted_text':extraction['observed_text'],'text_truncated':False}
            atomic_json(work/r['asset_id']/'extraction.json',extraction)
            jobs.append({'packet':packet,'prompt':PROMPT,'role':'asset_name_and_text',
                'output':str(work/r['asset_id']), 'image_paths':[r['read_path']] if image else []})
        except (ValueError,OSError,TimeoutError) as exc:
            errors.append({'asset_id':r['asset_id'],'stage':'extraction','error':str(exc)})
    extraction_seconds=time.perf_counter()-start
    atomic_json(work/'assets.json',records)
    atomic_json(work/'plan.json',{'input_files':len(manifest['assets']),'expanded_assets':len(records),
        'model_jobs':len(jobs),'parallel_models':parallel_models,'input_truncated':False})
    atomic_json(work/'execution.json',{'status':'RUNNING','started_at':time.time(),'model_calls':len(jobs)})
    model_start=time.perf_counter();responses=execute(jobs,parallel_models);model_seconds=time.perf_counter()-model_start
    saved=[];used=set()
    for r in records:
        if r['asset_id'] not in extractions:continue
        response=responses.get(r['asset_id'],{})
        try:
            if response.get('error'):
                if extractions[r['asset_id']]['status']=='IMAGE_REQUIRES_TRANSCRIPTION':raise ValueError(response['error'])
                raw={'display_name':Path(r['original_filename']).stem,'name_basis_quote':'','keywords':[],
                    'limitations':['Model naming failed: '+response['error']]}
            else:raw=response['raw']
            saved.append(save_asset(out,r,extractions[r['asset_id']],raw,used))
        except (ValueError,OSError,KeyError,TypeError) as exc:
            errors.append({'asset_id':r['asset_id'],'stage':'save','error':str(exc)})
    # Verify that neither original assets nor retained byte-identical members changed.
    for r in records:
        if digest(Path(r['read_path']).read_bytes())!=r['sha256']:raise ValueError('Original asset changed')
        if r.get('archive_sha256') and digest(Path(r['original_path']).read_bytes())!=r['archive_sha256']:
            raise ValueError('Original archive changed')
    index={'schema':'named_asset_text_library_v1','task_id':manifest.get('task_id'),
        'run_id':manifest.get('run_id'),'input_files':len(manifest['assets']),
        'expanded_assets':len(records),'assets':saved,'errors':errors,
        'text_scope_not_equivalent_to_all_visual_content':True}
    atomic_json(out/'资产索引.json',index)
    (out/'资产目录.txt').write_text('\n'.join(r['asset_id']+'\t'+r['text_file']+'\t'+r['original_filename']+'\t'+r['status'] for r in saved)+'\n')
    status={'status':'COMPLETE_WITH_ERRORS' if errors else 'COMPLETE',
        'input_files':len(manifest['assets']),'expanded_assets':len(records),'saved_text_files':len(saved),
        'model_calls':len(jobs),'parallel_models':parallel_models,'extraction_seconds':extraction_seconds,
        'model_seconds':model_seconds,'total_seconds':time.perf_counter()-start,'errors':errors,
        'model_image_transcriptions_unverified':sum(r['status']=='MODEL_IMAGE_TRANSCRIPTION_UNVERIFIED' for r in saved),
        'actor_executed':False,'grader_read':False,'scoring_executed':False}
    atomic_json(work/'execution.json',status);atomic_json(out/'整理结果.json',status)
    print(json.dumps(status,ensure_ascii=False),flush=True)
    for r in saved:print(r['text_file'],r['text_chars'],r['status'],flush=True)
    return index


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('manifest','output','work'):p.add_argument(name,type=Path)
    p.add_argument('--parallel-models',type=int,default=10)
    a=p.parse_args();run(a.manifest,a.output,a.work,a.parallel_models)
