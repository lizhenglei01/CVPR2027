#!/usr/bin/env python3
"""Build a frozen, queryable step ledger without invoking any model or Actor."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mam.offline_step_ledger import build_step_ledger, search_history
from mam.store import atomic_json


def run(run_path,output,queries=()):
    archive,output=Path(run_path).resolve(strict=True),Path(output).resolve()
    if output==archive or output.is_relative_to(archive) or archive.is_relative_to(output):
        raise ValueError('Ledger output must be outside the original archive')
    if output.exists() and any(output.iterdir()):raise ValueError('Use a fresh output directory')
    data=build_step_ledger(archive)
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/'step_ledger.json',data)
    atomic_json(output/'file_index.json',data['files'])
    counts=Counter(e['kind'] for e in data['events'].values())
    lines=['离线步骤流水账：原始归档适配，不是要求完成判定',
        '复用ProgressLedger.observe事件编号；不调用其依据Verifier更新任务状态的逻辑。',
        f"运行：{data['run_id']}",
        f"步骤{len(data['steps'])}；事件{len(data['events'])}；可查询原始文件{len(data['files'])}。",
        'Actor计划和Verifier结论均为陈述；程序stdout也可能重复Agent说法，不自动当作独立环境事实。',
        '尚未识别每个字段由Actor输入还是由系统生成。代码调用线索仅供定位，不保证实际执行。','']
    for step in data['steps']:
        lines.append(step['step_id']+' '+step['summary'])
        if step.get('actor_plan_quote'):lines.append('  Actor原始计划（陈述）：'+step['actor_plan_quote'])
        for ref in step['events']:
            e=data['events'][ref];source=e['source_ref']
            locator=source['relative_path']+('#'+source['json_pointer'] if 'json_pointer' in source else '')
            lines.append(f"  {ref} [{e['classification']}] {locator}")
            if e.get('call_hints'):
                lines.append('    语法定位线索（未证明执行）：'+', '.join(
                    f"L{h['line']} {h['call']}" for h in e['call_hints'][:8]))
    lines += ['', '记录问题：',json.dumps(data['issues'],ensure_ascii=False,indent=2)]
    (output/'STEPS.txt').write_text('\n'.join(lines)+'\n')
    for i,q in enumerate(queries,1):atomic_json(output/f'query_{i:02d}.json',search_history(data,q))
    snapshot=output/'code_snapshot';snapshot.mkdir()
    for rel in ('mam/offline_step_ledger.py','tools/build_offline_step_ledger.py','tests/test_offline_step_ledger.py'):
        shutil.copyfile(ROOT/rel,snapshot/Path(rel).name)
    summary={'run_id':data['run_id'],'steps':len(data['steps']),'events':len(data['events']),
        'file_count':len(data['files']),'event_kinds':dict(counts),'issues':len(data['issues']),
        'model_calls':0,'actor_executed':False,'scorer_files_read':False,
        'field_origins_resolved':False,'output':str(output)}
    atomic_json(output/'execution.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--query',action='append',default=[])
    args=parser.parse_args();run(args.run,args.output,args.query)
