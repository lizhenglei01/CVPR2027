#!/usr/bin/env python3
"""One root-location call, then deterministic expansion of saved structures."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mam.deliverable_object_tree import TREE_PROMPT, tree_packet, build_deliverable_tree
from mam.action_inspection_tree import build_action_inspection_tree
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(bundle_path,output,replay=None):
    source,output=Path(bundle_path).resolve(strict=True),Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Use a fresh output directory')
    if output==source or output in source.parents:raise ValueError('Output contains input')
    digest=sha256(source.read_bytes()).hexdigest()
    bundle=json.loads(source.read_text());packet=tree_packet(bundle)
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/'model_input.json',packet);(output/'prompt.txt').write_text(TREE_PROMPT)
    snapshot=output/'code_snapshot';snapshot.mkdir()
    for rel in ('mam/deliverable_object_tree.py','mam/action_inspection_tree.py','mam/action_scoped_discovery.py',
                'tools/run_deliverable_object_tree.py','tests/test_deliverable_object_tree.py','tests/test_action_inspection_tree.py'):
        shutil.copyfile(ROOT/rel,snapshot/Path(rel).name)
    print('Locate deliverable roots and action regions; program will enumerate actual children.',flush=True)
    start=time.monotonic()
    raw=json.loads(Path(replay).read_text()) if replay else ModelJSON('gpt-6.1-sol','codex_relay',[])(
        TREE_PROMPT,packet,'deliverable_object_tree')
    atomic_json(output/'model_output.json',raw)
    atomic_json(output/'call_metrics.json',{'model_calls':0 if replay else 1,
        'seconds':time.monotonic()-start,'input_chars':len(TREE_PROMPT)+len(json.dumps(packet,ensure_ascii=False))})
    tree=build_deliverable_tree(bundle,raw)
    atomic_json(output/'tree.json',tree)
    inspection=build_action_inspection_tree(bundle,tree,raw)
    atomic_json(output/'inspection_tree.json',inspection)
    if sha256(source.read_bytes()).hexdigest()!=digest:raise ValueError('Source changed')
    summary={'task_id':bundle['task_id'],'run_id':bundle['run_id'],
        'deliverable_roots':len(tree['deliverable_roots']),'reference_roots':len(tree['reference_roots']),
        'nodes':len(tree['nodes']),'edges':len(tree['edges']),'pending':len(tree['pending']),
        'model_calls':0 if replay else 1,'source_path':str(source),'source_sha256':digest,
        'questions_generated':False,'actor_executed':False,'grader_read':False,
        'normal_path_modified':False,'children_enumerated_by_program':True,
        'predefined_targets_or_answers_supplied':False,'coverage_state':'UNKNOWN'}
    summary.update(inspection_nodes=len(inspection['nodes']),inspection_pending=len(inspection['pending']),
        terminal_actions_have_no_children=all(not any(e['from']==n['id'] for e in inspection['edges'])
            for n in inspection['nodes'].values() if n.get('terminal')))
    atomic_json(output/'execution.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return tree


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('bundle',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--replay',type=Path);a=parser.parse_args();run(a.bundle,a.output,a.replay)
