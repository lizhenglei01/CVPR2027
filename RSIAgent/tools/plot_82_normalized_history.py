"""Replot the historical 82-task five-position summary, without inventing runs.

The original task-by-position spreadsheet is not reconstructed here. Values
come from the saved original SVG and the accompanying historical summary.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--data-root',type=Path,default=Path('/mnt/docker_disk/tmp/data'))
    parser.add_argument('--recovery-page',type=Path)
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    original=a.data_root/'RSIAgent_CVPR_Figure2_single_column.svg'
    history=a.data_root/'Online-MAM_研究对话历史整理_截至2026-10-26.txt'
    counts=[22,25,27,29,29];n=82
    rows=[dict(normalized_position=k,task_count=n,full_score_count=count,
               full_score_rate_percent=100*count/n) for k,count in enumerate(counts,1)]
    with (a.output/'NORMALIZED_82_SUMMARY.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    audit=dict(task_count=n,full_score_counts=counts,
        source_svg=str(original),source_svg_sha256=sha256(original.read_bytes()).hexdigest(),
        source_history=str(history),source_history_lines='241–245',
        source_scope='Historical aggregate summary, not newly recomputed raw per-task scores.',
        filling_rule='Fewer than five: append observed task maximum. More than five: later larger scores replace the lowest of the first five.',
        x_axis='Normalized score position; not actual attempt count.',
        raw_task_by_position_matrix_available=False,new_actor_calls=0,new_evaluator_calls=0,
        not_current_44_of_82='This older snapshot reaches 29/82; it is not the latest task-wise best or fixed 72.25/39.02 baseline.',
        recovery_page='Different selected cohort of nine successful recovery episodes. No matched efficiency comparison.')
    (a.output/'AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'svg.fonttype':'none','pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(3.6,2.6))
    x=[r['normalized_position'] for r in rows];y=[r['full_score_rate_percent'] for r in rows]
    ax.plot(x,y,'o-',color='#2878B5',lw=1.7,ms=4)
    ax.set(xlabel='Normalized score position',ylabel='Full-score rate (%)',
           xticks=x,ylim=(0,43),yticks=[0,10,20,30,40],xlim=(.7,5.3))
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    for px,py in zip(x,y):ax.annotate(f'{py:.2f}%',(px,py),xytext=(0,7),textcoords='offset points',ha='center',fontsize=7)
    fig.text(.5,.025,'82 tasks; max-filled positions, not five observed runs',ha='center',fontsize=6.3,color='#555555')
    fig.tight_layout(rect=(0,.07,1,1))
    stem='RSIAgent_82Task_Normalized_FullScore_Curve'
    for ext in ['pdf','svg','png']:fig.savefig(a.output/(stem+'.'+ext),dpi=300)
    plt.close(fig)
    recovery=(a.recovery_page if a.recovery_page else
              a.data_root/'RSIAgent/runtime_runs/recovery_attempt_case_curves_20261105/Figure4_Recovery_Case_Curves.pdf')
    if recovery.exists() and shutil.which('pdfunite'):
        subprocess.run(['pdfunite',str(a.output/(stem+'.pdf')),str(recovery),
                        str(a.output/'RSIAgent_82Task_With_Recovery_Cases.pdf')],check=True)
    (a.output/'CAPTION_中文.txt').write_text(
        '第一页：82项任务的历史五位置满分比例，依次为26.83%、30.49%、32.93%、35.37%、35.37%。\n'
        '按当时规则，不足五项用该题已观测最高分补齐；超过五项用后续较高成绩替换前五中的最低项。\n'
        '横轴是整理后的成绩位置，不代表真实第1至第5次运行；本次按已有汇总重绘，没有重算或补造任务日志。\n'
        '此历史快照与当前82题最高分44/82、以及固定本地基线72.25/39.02，均不是同一统计口径。\n'
        '第二页：另外9段选定成功续跑的实际修复过程，仅作案例分析；不与第一页构成同任务、同预算的效率对照。\n')
    for name in [stem+'.pdf',stem+'.svg',stem+'.png','RSIAgent_82Task_With_Recovery_Cases.pdf']:
        source=a.output/name
        if not source.exists():continue
        target=a.data_root/name
        if target.exists() and target.read_bytes()!=source.read_bytes():
            # Revision applies only to this tool's generated output names;
            # neither of the user's original figures is overwritten.
            backup=target.with_name(target.stem+'_previous_'+sha256(target.read_bytes()).hexdigest()[:8]+target.suffix)
            if not backup.exists():shutil.copy2(target,backup)
        shutil.copy2(source,target)
        print(target)


if __name__=='__main__':main()
