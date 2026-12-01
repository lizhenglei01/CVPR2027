"""Plot observed repair counts within explicitly selected archived episodes.

Case analysis only. This is not an 82-task success curve or a budget-matched
comparison with independent RSIAgent reruns. No scoring or execution is run.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CASES={
 'T004':'task_004/seed0_t004_link_continuation_20261031',
 'T008':'task_008/seed0_t008_actor_category_continuation_20261031',
 'T010':'task_010/seed0_mam_online_task_010_20261018_144615_479594',
 'T020':'task_020/seed0_t020_online_gpt61_refutation_20261017_175149',
 'T029':'task_029/seed0_t029_online_criterion_continuation_20261020_205550',
 'T034':'task_034/seed0_t034_actor_continuation_fixed3',
 'T038':'task_038/seed0_t038_actor_from_saved_attribution_20261023_r3',
 'T045':'task_045/seed0_t045_native_continuation_from_095_20261019',
 'T076':'task_076/seed0_t076_object_dimension_online_20261026',
}


def read(path):return json.loads(Path(path).read_text())


def extract(task,relative):
    folder=ROOT/'results'/relative;result=read(folder/'result.json')
    source=folder/'result.json';trial_scores=[];retained=[];skipped=0
    if task in {'T004','T008'}:
        source=folder/'score_history.json';history=read(source)
        before=result['baseline_score'];after=result['score']
        if not result.get('actual_actor_continuation'):raise ValueError('No actual Actor continuation')
        if not any(r.get('score')==after and 'after' in r.get('phase','') for r in history):
            raise ValueError('Missing observed post-repair evaluation')
        retained=[before,after];trial_scores=[after]
    elif task=='T038':
        if not result.get('actor_executed_continuation'):raise ValueError('No Actor execution')
        manifest=read(folder/'continuation_manifest.json')
        before=manifest['state_reconstruction']['baseline_score_rechecked_by_official_task_evaluator']
        retained=[before,result['score']];trial_scores=[result['score']]
        source=folder/'continuation_manifest.json'
    else:
        post=result['post_score_repair'];retained=[post['initial_score']]
        batches=post.get('ranked_candidate_batches',[])
        if batches:
            for batch in batches:
                for trial in batch.get('trials',[]):
                    if not trial.get('execution_started'):
                        skipped+=1;continue
                    if not trial.get('validation_performed') or trial.get('score_after_trial') is None:
                        raise ValueError('An executed attempt lacks an observed score; do not impute it')
                    trial_scores.append(trial['score_after_trial'])
                    retained.append(trial['score_after_decision'])
        elif post.get('scores'):
            retained=post['scores'];trial_scores=retained[1:]
            actor_trials=[r for r in read(folder/'mam/state.json').get('candidate_validation_history',[])
                          if r.get('execution_started') and r.get('validation_performed')]
            if len(actor_trials)!=len(trial_scores):raise ValueError('Actor/evaluation count mismatch')
        else:
            history=read(folder/'post_score/score_history.json')
            if len(history)!=post['successful_evaluations']:raise ValueError('Missing evaluation boundary')
            if any(r.get('evaluation_skipped') for r in history):raise ValueError('Unscored attempt')
            retained=[r['score'] for r in history];trial_scores=retained[1:]
    if len(retained)<2 or abs(retained[-1]-result['score'])>1e-12:raise ValueError('Final state mismatch')
    first_gain=next((i for i,s in enumerate(retained[1:],1) if s>retained[0]+1e-12),None)
    first_full=next((i for i,s in enumerate(retained[1:],1) if abs(s-1)<=1e-12),None)
    return dict(task=task,baseline=retained[0],final=retained[-1],trial_scores=trial_scores,
                retained_scores=retained,first_gain_attempt=first_gain,first_full_attempt=first_full,
                evaluated_actor_attempts=len(trial_scores),unexecuted_candidates_not_counted=skipped,
                source=str(source),scope='Within this selected archived successful episode, not all historical trials for this task.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[extract(t,rel) for t,rel in CASES.items()]
    n=len(rows);max_k=max(r['evaluated_actor_attempts'] for r in rows)
    curve=[]
    for k in range(max_k+1):
        curve.append(dict(attempt_budget=k,tasks=n,
            gain_count=sum(r['first_gain_attempt'] is not None and r['first_gain_attempt']<=k for r in rows),
            full_count=sum(r['first_full_attempt'] is not None and r['first_full_attempt']<=k for r in rows),
            mean_retained_score=100*np.mean([r['retained_scores'][min(k,len(r['retained_scores'])-1)] for r in rows])))
    audit=dict(cases=rows,curve=curve,actor_calls=0,evaluator_calls=0,model_calls=0,
        sample='Nine selected successful episodes with reconstructable scored repair boundaries; not all 82 tasks.',
        selection_bias='Selected success cases. Eventual 100% follows selection and is not an overall success estimate.',
        attempt_definition='One executed candidate/plan application followed by a recorded evaluator score; not one GUI action or Actor turn.',
        prior_independent_branches_included=False,
        score_uses='Retained score after any recorded rollback; unsuccessful executed trials still count.',
        omitted_cases={
            'T035':'Multiple branches, unscored executed stages and an offline reconstruction; not a complete same-episode scored curve.',
            'T101':'Composite staged archive; full attempt accounting across segments has not been completed.',
            'T082':'Additional user-requested intervention changes the comparison scope.'},
        independent_retry_comparison='The old Figure2 uses 19 different nonrandom tasks and independent recorded runs; no matched efficiency claim is made.')
    (a.output/'AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    with (a.output/'CASES.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (a.output/'CURVE.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(curve[0]));w.writeheader();w.writerows(curve)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.7))
    for ax,key,title,color in zip(axes,['first_gain_attempt','first_full_attempt'],
                                  ['(a) First retained-score gain','(b) First full score'],['#2878B5','#2A9D70']):
        counts=[sum(r[key]==k for r in rows) for k in range(1,max_k+1)]
        bars=ax.bar(range(1,max_k+1),counts,color=color,width=.6)
        ax.set(xlabel='Evaluated repair attempt within episode',ylabel='Number of selected episodes',
               title=title,xticks=range(1,max_k+1),ylim=(0,n))
        ax.set_yticks(range(0,n+1,2));ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        for bar,count in zip(bars,counts):
            if count:ax.text(bar.get_x()+bar.get_width()/2,count+.12,f'{count}/{n}',ha='center',fontsize=8)
    fig.suptitle('Attempt counts in selected successful recovery episodes (N = 9)',fontsize=10,y=.99)
    fig.text(.5,.015,'Case analysis only; prior independent branches are excluded. Not an 82-task or matched-baseline estimate.',
             ha='center',fontsize=7,color='#555555')
    fig.tight_layout(rect=(0,.07,1,.91))
    for ext in ['pdf','svg','png']:fig.savefig(a.output/('Figure4_Recovery_Attempt_Cases.'+ext),dpi=240)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.9))
    x=[r['attempt_budget'] for r in curve]
    success=[100*r['full_count']/n for r in curve]
    partial=[r['mean_retained_score'] for r in curve]
    for ax,y,label,color in zip(axes,[success,partial],
                               ['(a) Full score within attempt budget','(b) Mean retained partial score'],
                               ['#2A9D70','#2878B5']):
        ax.plot(x,y,'o-',color=color,lw=1.8,ms=4)
        ax.set(xlabel='Evaluated repair-attempt budget (k)',ylabel='Percent (%)',
               title=label,xticks=x,ylim=(0,108))
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18);ax.set_axisbelow(True)
        for k in [0,1,max_k]:ax.annotate(f'{y[k]:.1f}%',(x[k],y[k]),xytext=(0,7),textcoords='offset points',ha='center',fontsize=7)
    fig.suptitle('Selected successful recovery episodes (N = 9)',fontsize=10,y=.99)
    fig.text(.5,.025,'Different task cohort and processing; descriptive cases, not a matched efficiency comparison.',
             ha='center',fontsize=7,color='#555555')
    fig.tight_layout(rect=(0,.085,1,.91))
    for ext in ['pdf','svg','png']:fig.savefig(a.output/('Figure4_Recovery_Case_Curves.'+ext),dpi=240)
    plt.close(fig)
    original=ROOT.parent/'RSIAgent_Figure2_Observed_Five_Runs.pdf'
    if original.exists() and shutil.which('pdfunite'):
        # Preserve the original page and add a separately labelled case page;
        # never overlay different cohorts as if they were matched experiments.
        subprocess.run(['pdfunite',str(original),str(a.output/'Figure4_Recovery_Case_Curves.pdf'),
                        str(a.output/'Recorded_Runs_With_Recovery_Case_Supplement.pdf')],check=True)
    caption=('Figure 4. Evaluated repair-attempt counts within nine selected successful archived recovery episodes. '
        '(a) First positive change in retained score; (b) first full score. Seven of nine episodes improved on their '
        'first evaluated intervention, while six reached full score at that attempt. An attempt may contain multiple '
        'Actor turns and field edits. Unexecuted candidates are excluded; executed, scored failures count. '
        'These selected episodes are not representative of all 82 tasks, and earlier independent branches are not '
        'included. The figure cannot establish superior efficiency against the different 19-task retry cohort.\n')
    (a.output/'CAPTION.txt').write_text(caption)
    (a.output/'CURVE_CAPTION.txt').write_text(
        'Descriptive trajectories within nine selected successful recovery episodes. '
        'The horizontal axis is a budget of evaluated repair applications; k=0 is that episode\'s recorded pre-repair score. '
        'Terminal scores are carried forward only after recorded completion. Executed unsuccessful scored trials count, '
        'including rolled-back trials. The cohort is selected for reconstructable successful episodes and omits earlier '
        'independent branches, so eventual 100% is not an overall success estimate. It differs from the original '
        '19-task cohort and cannot establish superior recovery efficiency or wall-clock speed.\n')
    summary=dict(selected_episodes=n,first_attempt_gain=sum(r['first_gain_attempt']==1 for r in rows),
                 first_attempt_full=sum(r['first_full_attempt']==1 for r in rows))
    (a.output/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))
    for r in rows:print(r['task'],'gain',r['first_gain_attempt'],'full',r['first_full_attempt'],r['retained_scores'])


if __name__=='__main__':main()
