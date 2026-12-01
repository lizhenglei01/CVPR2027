#!/usr/bin/env python3
"""Plan recovery from saved compared checks; no model, Actor or grader calls."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mam.inspection_recovery_router import plan_recovery
from mam.store import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle',type=Path)
    parser.add_argument('compared_tree',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--repair-proposals',type=Path)
    parser.add_argument('--focus-check',action='append',default=None)
    parser.add_argument('--uncertainty-assessments',type=Path)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Preserve old outputs; choose a new output path')
    bundle=json.loads(args.bundle.read_text());tree=json.loads(args.compared_tree.read_text())
    proposals=json.loads(args.repair_proposals.read_text()) if args.repair_proposals else []
    impacts=json.loads(args.uncertainty_assessments.read_text()) if args.uncertainty_assessments else []
    result=plan_recovery(bundle,tree,proposals,focus_check_ids=args.focus_check,
                         uncertainty_assessments=impacts)
    atomic_json(args.output,result)
    print(json.dumps({'route':result['route'],'direct_check_ids':result['direct_check_ids'],
        'attribution_check_ids':result['attribution_check_ids'],'model_calls':0,
        'actor_executed':False,'grader_read':False},ensure_ascii=False))


if __name__=='__main__':main()
