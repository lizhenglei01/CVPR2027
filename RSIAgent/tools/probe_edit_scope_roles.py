#!/usr/bin/env python3
"""Run only the generic scope-identification stage on prepared materials."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.run_summary_check_pipeline import load_prepared,build_inputs
from tools.run_parallel_field_review import execute
from mam.hierarchical_check_review import MAJOR_PROMPT,requiredness_context
from mam.edit_scope_evidence import resolve_edit_scope_policy,restrict_to_reference_regions
from mam.store import atomic_json


def run(prepared,output):
    prepared=Path(prepared).resolve(strict=True);out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    out.mkdir(parents=True,exist_ok=True);(out/'empty_workspace').mkdir()
    os.environ.update(CODEX_RELAY_CWD=str(out/'empty_workspace'),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str(out/'model_transport'))
    manifest=json.loads((prepared/'input_manifest.json').read_text())
    ledger,materials,summaries,history=load_prepared(prepared,manifest)
    bundle,packet=build_inputs(manifest,ledger,materials,summaries,history)
    packet=requiredness_context(packet)
    atomic_json(out/'evidence_bundle.json',bundle)
    (out/'prompt.txt').write_text(MAJOR_PROMPT)
    started=time.monotonic();print('START generic scope identification; no preset selectors',flush=True)
    reply=execute([{'packet':dict(packet,batch_id='identify_scope'),'prompt':MAJOR_PROMPT,
        'role':'identify_scope','output':str(out/'identify_scope')}],1)['identify_scope']
    if reply.get('error'):raise RuntimeError(reply['error'])
    policy=resolve_edit_scope_policy(bundle,reply['raw'].get('asset_roles'))
    filtered=restrict_to_reference_regions(packet,bundle,policy)
    atomic_json(out/'edit_scope_policy.json',policy)
    atomic_json(out/'reference_regions_input.json',filtered)
    result={'model_calls':1,'seconds':time.monotonic()-started,
        'scope_selectors_preprovided':False,'model_checklists_or_grades_supplied':False,
        'actor_executed':False,'grader_read':False,'requiredness_scores_calculated':False,
        'roles':{sid:{'role':entry['role'],'edit_location_prefixes':entry['edit_location_prefixes'],
            'allowed_records':len(entry['allowed_records']),'excluded_records':len(entry['excluded_records'])}
            for sid,entry in policy['sources'].items()},'role_errors':policy['errors']}
    atomic_json(out/'RESULT.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('prepared',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();run(args.prepared,args.output)
