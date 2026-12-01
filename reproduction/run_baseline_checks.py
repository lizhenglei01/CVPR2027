"""Run inherited tests and deterministic archive replay; no new policy or LLM calls."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
REPRO=ROOT/'reproduction'

def replay(output):
 sys.path.insert(0,str(ROOT/'RSIAgent'))
 from tools.compute_saved_check_support import compute
 fixture=REPRO/'fixtures/t024'
 data={name:json.loads((fixture/(name+'.json')).read_text())
       for name in ['evidence_bundle','analysis','proof_graph','CHECK_TREE','support_scores','execution']}
 rows,metadata,audit,transfer,graph=compute(data['evidence_bundle'],data['analysis'],
       data['proof_graph'],data['CHECK_TREE'])
 expected={s['object_id']:s for s in data['support_scores']['summaries']}
 for s in transfer['summaries']:
  for h,v in s['hypotheses'].items():
   assert v['own_best_single_proof']==expected[s['object_id']]['hypotheses'][h]['own_best_single_proof']
 counts=dict(Counter(r['requiredness_state'] for r in rows))
 assert len(rows)==124 and counts=={'SUPPORTED':96,'UNKNOWN':28},counts
 assert not transfer['transfers']
 data_rows=list(csv.DictReader((REPRO/'data/task_scores_82.csv').open(encoding='utf-8-sig')))
 failed=[r for r in data_rows if float(r['baseline'])<1-1e-12]
 reflection=list(csv.DictReader((REPRO/'data/reflection_comparison_30.csv').open(encoding='utf-8-sig')))
 assert len(data_rows)==82 and len(failed)==50 and len(reflection)==30
 delta=sum(float(r['reflection_retained'])-float(r['initial']) for r in reflection)
 initial=sum(float(r['baseline']) for r in failed)
 statistics={'tasks':len(data_rows),'initially_incomplete':len(failed),
   'baseline_mean':sum(float(r['baseline']) for r in data_rows)/82,
   'historical_mean':sum(float(r['both']) for r in data_rows)/82,
   'baseline_full':sum(abs(float(r['baseline'])-1)<1e-12 for r in data_rows),
   'historical_full':sum(abs(float(r['both'])-1)<1e-12 for r in data_rows),
   'reflection_actually_run':len(reflection),
   'reflection_50_retained_mean':(initial+delta)/50,
   'historical_50_retained_mean':sum(float(r['both']) for r in failed)/50}
 result={'t024':{'checks':len(rows),'state_counts':counts,'matches_archived_self_support':True,
                 'transfers':0,'model_calls':0,'actor_calls':0,'evaluator_calls':0,
                 'meaning':'Deterministic replay of archived evidence scoring, not fresh diagnosis or GUI recovery.'},
         'archival_statistics':statistics,
         'known_implementation_note':metadata['score_definition']}
 output.mkdir(parents=True,exist_ok=True)
 (output/'T024_REPLAY_ROWS.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
 (output/'ARCHIVE_REPLAY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 print(json.dumps(result,ensure_ascii=False,indent=2))

def main():
 p=argparse.ArgumentParser();p.add_argument('--inside-replay',type=Path);args=p.parse_args()
 if args.inside_replay:
  replay(args.inside_replay);return
 out=REPRO/'results'/datetime.now().strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
 base=['bwrap','--ro-bind','/','/','--bind',str(ROOT),str(ROOT),'--dev','/dev',
       '--tmpfs','/tmp','--unshare-pid','--proc','/proc','--unshare-net','--die-with-parent','--chdir',str(ROOT/'RSIAgent')]
 for k,v in {'PYTHONDONTWRITEBYTECODE':'1','RSIAGENT_ROOT':str(ROOT/'RSIAgent'),
             'OSWORLD_ROOT':str(ROOT/'OSWorld-V2'),
             'PYTHONPATH':str(ROOT/'RSIAgent')+os.pathsep+str(ROOT/'OSWorld-V2')}.items():
  base+=['--setenv',k,v]
 commands={
  'pytest':[sys.executable,'-m','pytest','tests','-q','--disable-warnings',
            '--junitxml='+str(out/'pytest.xml')],
  'archive_replay':[sys.executable,str(Path(__file__).resolve()),'--inside-replay',str(out)],
 }
 result={'python':sys.executable,'python_version':platform.python_version(),
         'created_utc':datetime.now(timezone.utc).isoformat(),'network_disabled':True,
         'original_directories_readonly':True,'outputs':str(out),'steps':{}}
 for name,cmd in commands.items():
  with (out/(name+'.log')).open('w') as log:
   proc=subprocess.run(base+cmd,stdout=log,stderr=subprocess.STDOUT)
  result['steps'][name]={'returncode':proc.returncode,'log':str(out/(name+'.log'))}
  print(name,'exit',proc.returncode,flush=True)
 versions={}
 for package in ['pytest','openai','Pillow','pydantic','requests','docker','PyYAML']:
  try:versions[package]=importlib.metadata.version(package)
  except importlib.metadata.PackageNotFoundError:versions[package]=None
 result['installed_versions']=versions
 (out/'RUN_REPORT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 (REPRO/'LATEST_RUN.txt').write_text(str(out)+'\n')
 print(out)
 sys.exit(any(x['returncode'] for x in result['steps'].values()))

if __name__=='__main__':main()
