#!/usr/bin/env python3
"""Run the first-party StepWise ModernBERT stuck detector on saved traces."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

def main() -> int:
    p=argparse.ArgumentParser(); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--device',default='cpu'); p.add_argument('--model',action='append',nargs=2,metavar=('NAME','PATH'),required=True); p.add_argument('trajectories',nargs='+',type=Path); a=p.parse_args()
    sys.path.insert(0,str(Path(__file__).parents[2]/'third_party/StepWise/ComputerRouter'))
    from mm_agents.stuck_detector import StuckDetector
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name, model_path in a.model:
        detector=StuckDetector(model_path=model_path,device=a.device,stuck_threshold=0.5,min_steps_to_check=2)
        for traj in a.trajectories:
            rows=[json.loads(x) for x in traj.read_text(encoding='utf-8').splitlines() if x.strip()]
            responses=[]; actions=[]; preds=[]
            for row in rows:
                responses.append(str(row.get('response',''))); actions.append(str(row.get('action','')))
                stuck,prob,_=detector.check_if_stuck(responses,actions,int(row.get('step_num',len(rows))),max_history_steps=6)
                preds.append({'step':int(row.get('step_num',len(preds)+1)),'stuck':bool(stuck),'probability':float(prob)})
            payload={'version':'stepwise-official-stuck-replay-v1','model_name':name,'model_path':model_path,'trajectory':str(traj),'threshold':0.5,'context_steps':6,'records':len(preds),'first_stuck_step':next((x['step'] for x in preds if x['stuck']),None),'stuck_count':sum(x['stuck'] for x in preds),'predictions':preds}
            out=a.output_dir/f'{traj.parent.parent.name}_{name}_stuck.json'; out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print(json.dumps({'model':name,'trajectory':str(traj),'first_stuck_step':payload['first_stuck_step'],'stuck_count':payload['stuck_count'],'output':str(out)},ensure_ascii=False))
    return 0
if __name__=='__main__': raise SystemExit(main())
