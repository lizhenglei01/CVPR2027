"""Prepare a verified paired plan or summarize completed observations; never run agents."""
import argparse
import json
from pathlib import Path
from .protocol import plan_trials, summarize

def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='command',required=True)
    plan=commands.add_parser('plan')
    plan.add_argument('--cases',type=Path,required=True)
    plan.add_argument('--protocol',type=Path,required=True)
    plan.add_argument('--output',type=Path,required=True)
    score=commands.add_parser('summarize')
    score.add_argument('--plan',type=Path,required=True)
    score.add_argument('--observations',type=Path,required=True)
    score.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Use a new output file; do not overwrite historical results')
    try:
        if args.command=='plan':
            value=plan_trials(json.loads(args.cases.read_text()),json.loads(args.protocol.read_text()))
        else:
            value=summarize(json.loads(args.plan.read_text()),json.loads(args.observations.read_text()))
    except (ValueError,KeyError) as e:p.error(str(e))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)
    print(args.output)

if __name__=='__main__':main()
