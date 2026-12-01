"""Add a measured final-score reference, not an invented recovery trajectory."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT.parent
OUT=ROOT/'runtime_runs/figure_82_with_onlinemam_reference_20261105'


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    source=ROOT/'runtime_runs/task_maxima_audit_corrected_20261105/AUDIT.json'
    audit=json.loads(source.read_text())
    n=audit['tasks'];full=audit['full_score_count'];reference=100*full/n
    counts=[22,25,27,29,29];positions=list(range(1,6));baseline=[100*x/82 for x in counts]
    assert n==82 and full==44
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.4,3.5))
    ax.plot(positions,baseline,'o-',color='#2878B5',lw=1.9,ms=5,
            label='RSIAgent: max-filled historical positions (82 tasks)')
    ax.axhline(reference,color='#23986F',linestyle=(0,(5,3)),lw=1.9,
               label='Online-MAM: final archived best (44/82), reference only')
    for x,y in zip(positions,baseline):
        ax.annotate(f'{y:.2f}%',(x,y),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
    ax.text(3,reference+1.4,f'{reference:.2f}% — final result, not a per-attempt measurement',
            color='#187855',ha='center',fontsize=8)
    ax.set(xlabel='Normalized score position',ylabel='Full success rate (%)',
           xticks=positions,xlim=(.7,5.3),ylim=(0,66),yticks=range(0,61,10))
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    ax.legend(loc='lower right',frameon=False,fontsize=7.7)
    fig.text(.5,.025,'Processed historical positions are not recorded recovery attempts; the dashed line is an endpoint reference.',
             ha='center',fontsize=7,color='#555555')
    fig.tight_layout(rect=(0,.065,1,1))
    stem='RSIAgent_82Task_With_OnlineMAM_Reference'
    for ext in ['pdf','svg','png']:
        path=DATA/(stem+'.'+ext)
        if path.exists():raise FileExistsError('Preserve existing output: '+str(path))
        fig.savefig(path,dpi=300)
        print(path)
    plt.close(fig)
    records=[dict(normalized_position=k,historical_full_count=count,historical_tasks=82,
                  historical_rate_percent=100*count/82,
                  online_mam_per_attempt_rate=None,online_mam_final_reference_percent=reference)
             for k,count in zip(positions,counts)]
    with (OUT/'PLOT_DATA.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    report=dict(source_endpoint_audit=str(source),task_count=n,final_full_score_count=full,
                final_reference_percent=reference,per_attempt_recovery_scores_available=False,
                online_mam_per_attempt_values=[None]*5,
                baseline='Historical max-filled normalized positions; not five actual runs.',
                endpoint='Current mixed-archive task-wise best, includes T003 visual regrade and T082 additional-request continuation.',
                comparison='Different historical snapshots; not a matched recovery-attempt or causal-efficiency comparison.',
                actor_calls=0,evaluator_calls=0,model_calls=0)
    (OUT/'AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (OUT/'CAPTION_中文.txt').write_text(
        '82题历史分数位置与Online-MAM最终归档成绩。蓝线沿用历史五位置汇总，满分任务数为22、25、27、29、29。'
        '不足五次的记录按原规则补最高分，因此横轴不是实际恢复次数。绿色虚线只表示当前归档逐任务最高分中44/82题满分，'
        '即53.66%，不是第1次或第1至第5次恢复的测量值。两组为不同历史快照，不构成同起点同预算的效率对照。\n')


if __name__=='__main__':main()
