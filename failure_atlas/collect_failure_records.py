"""Inventory actual baseline failures; never infer causes from scores or timeouts."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent
OUT=Path(__file__).resolve().parent
AUDIT=SOURCE/'RSIAgent/runtime_runs/archival_component_metrics_actual_interventions_20261105/AUDIT.json'

def text(value):
    if isinstance(value,str):return value
    if isinstance(value,list):return '\n'.join(x.get('text','') for x in value if isinstance(x,dict) and x.get('type') in ('text','input_text','output_text'))
    return str(value)

def main():
    audit=json.loads(AUDIT.read_text());tasks={x['task']:x for x in audit['per_task']}
    failures=[x for x in audit['classified_records'] if x['category']=='BASELINE' and x['score']<1-1e-12]
    scope={x['task'] for x in tasks.values() if x['baseline']<1-1e-12}
    runs=[]
    for row in failures:
        path=Path(row['result_path']);run=path.parent;result=json.loads(path.read_text())
        grading=run/'grading.json';g=json.loads(grading.read_text()) if grading.exists() else {}
        task='T'+row['task'].split('_')[-1]
        runs.append({'task':task,'in_initially_incomplete_50':task in scope,
            'score':row['score'],'model':row.get('model') or 'UNRECORDED',
            'terminal_status':row.get('status'),'result_path':str(path),
            'result_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'grading_path':str(grading) if grading.exists() else '',
            'grading_keys':';'.join(sorted(g)),
            'transcript_exists':(run/'transcript.json').is_file(),
            'iteration_trace_count':len(list(run.glob('iter_*/trace.txt'))),
            'failure_cause':'NOT_INFERRED_FROM_METADATA'})
    with (OUT/'BASELINE_FAILED_RUNS_232.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(runs[0]));w.writeheader();w.writerows(runs)
    packets=OUT/'representative_50';packets.mkdir(exist_ok=True)
    overview=[]
    for task in sorted(scope):
        record=tasks[task];run=Path(record['baseline_path']).parent;p=run/'transcript.json'
        tr=json.loads(p.read_text()) if p.exists() else {};messages=tr.get('messages',[])
        first=next((text(m.get('content','')) for m in messages if m.get('role')=='user'),'')
        instruction=first.split('TASK:\n',1)[-1].split('\n\nYou are at a fresh shell',1)[0]
        steps=[]
        def actor_trace_order(path):
            rel=path.relative_to(run)
            return tuple((int(x) if x.isdigit() else x) for part in rel.parts for x in re.split(r'(\d+)',part))
        traces=[q for q in run.rglob('trace.txt') if q.parent.name.startswith('iter_')
                and not any('verifier' in part.lower() for part in q.relative_to(run).parts)]
        # Compare numeric iteration IDs within each continuation namespace.
        traces.sort(key=lambda q: (len(q.relative_to(run).parts),actor_trace_order(q)))
        for trace in traces:
            q=trace.parent
            t=trace.read_text(errors='replace')
            steps.append({'iteration':str(q.relative_to(run)),'trace_path':str(trace),
                          'trace_bytes':trace.stat().st_size,
                          'trace_preview':t[:350],
                          'error_candidates':[{'line':i+1,'text':line[:450]} for i,line in enumerate(t.splitlines()) if re.search(r'Traceback|Error:|Exception:|error:|not found|failed|No such file',line,re.I)][:5]})
        last=[{'role':m.get('role'),'content':text(m.get('content',''))[-1800:]} for m in messages[-4:]]
        packet={'task':task,'initial_score':record['baseline'],'run':str(run),
                'instruction':instruction,'instruction_source':str(p)+'#messages[0]',
                'messages':len(messages),'trace_steps':len(steps),'last_messages':last,'steps':steps,
                'interpretation_warning':'Errors and terminal status are navigation cues, not confirmed causes. Trace numbering is the saved iteration, not necessarily a GUI action index.'}
        (packets/(task+'.json')).write_text(json.dumps(packet,ensure_ascii=False,indent=2))
        overview.append({'task':task,'score':record['baseline'],'instruction':instruction,
                         'trace_steps':len(steps),'run':str(run),
                         'last_assistant':next((x['content'] for x in reversed(last) if x['role']=='assistant'),'')})
    (OUT/'REPRESENTATIVE_50_OVERVIEW.json').write_text(json.dumps(overview,ensure_ascii=False,indent=2))
    summary={'source_audit':str(AUDIT),'source_audit_sha256':hashlib.sha256(AUDIT.read_bytes()).hexdigest(),
        'scope_note':'Records from the existing actual-intervention audit, not a new exhaustive scan of every later experiment.',
        'baseline_runs':sum(x['category']=='BASELINE' for x in audit['classified_records']),
        'not_full_baseline_runs':len(runs),'tasks_with_any_not_full_baseline_run':len({x['task'] for x in runs}),
        'initially_incomplete_tasks':len(scope),
        'not_full_runs_in_initially_incomplete_tasks':sum(x['in_initially_incomplete_50'] for x in runs),
        'model_distribution':dict(Counter(x['model'] for x in runs)),
        'terminal_status_not_causal_labels':dict(Counter(x['terminal_status'] for x in runs)),
        'grading_file_key_patterns':dict(Counter(x['grading_keys'] for x in runs)),
        'representative_runs_with_transcript':sum((Path(x['run'])/'transcript.json').is_file() for x in overview),
        'new_model_calls':0,'new_evaluator_calls':0,'causal_category_counts':'NOT_YET_ADJUDICATED'}
    (OUT/'INVENTORY_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
