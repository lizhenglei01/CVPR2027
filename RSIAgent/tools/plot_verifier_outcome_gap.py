"""Audit last primary-Verifier records against selected baseline outcomes.

Read actual verify2*.json fields. Never infer a verdict from evaluator scores,
Actor status, or another run's verifier. Preserve UNVERIFIED and missing data.
Historical recovery maxima are descriptive, not a matched causal experiment.
"""
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
SOURCE = ROOT / "runtime_runs/archival_component_metrics_actual_interventions_20261105/AUDIT.json"
OUT = ROOT / "runtime_runs/verifier_outcome_gap_82_20261105"
GROUPS = ["PASS", "FAIL", "UNVERIFIED", "MISSING"]
NORMALIZE = {"pass":"PASS", "wrong":"FAIL", "fail":"FAIL", "unverified":"UNVERIFIED"}


def full(score):
    return abs(score - 1) <= 1e-12


def read(path):
    return json.loads(path.read_text())


def iteration(path):
    match = re.fullmatch(r"iter_(\d+)",path.parent.name)
    if not match:
        raise ValueError("Unexpected iteration directory: " + str(path))
    return int(match.group(1))


def inspection_key(path):
    suffix = re.fullmatch(r"verify2_(\d+)\.json",path.name)
    return iteration(path),int(suffix.group(1)) if suffix else 1


def audit_task(row):
    result_path = Path(row["baseline_path"])
    folder = result_path.parent
    candidates, skipped = [], []
    for path in folder.glob("iter_*/verify2*.json"):
        record = read(path)
        raw = str(record.get("verdict", "")).strip().lower()
        if raw not in NORMALIZE:
            skipped.append(dict(path=str(path),raw_verdict=record.get("verdict")))
            continue
        candidates.append((path,record))
    candidates.sort(key=lambda item:inspection_key(item[0]))
    verdict, path, raw, findings, step = "MISSING",None,None,None,None
    later = []
    if candidates:
        path,record = candidates[-1]
        raw = record["verdict"]
        verdict = NORMALIZE[str(raw).strip().lower()]
        findings = str(record.get("findings", ""))
        step = iteration(path)
        later = sorted(str(p) for p in folder.glob("iter_*/program.*")
                       if p.suffix in {".py",".sh"} and iteration(p)>step)
    result = read(result_path)
    record = dict(task=row["task"],baseline_score=row["baseline"],
                  baseline_full=full(row["baseline"]),historical_best_score=row["both"],
                  verdict_group=verdict,raw_verdict=raw,verifier_step=step,
                  verifier_record=str(path) if path else None,
                  verifier_record_sha256=sha256(path.read_bytes()).hexdigest() if path else None,
                  verifier_quote=("verdict="+json.dumps(raw,ensure_ascii=False)) if path else None,
                  findings_excerpt=findings[:350] if findings else None,
                  primary_records_available=len(candidates),
                  subsequent_program_count=len(later),subsequent_program_paths=later,
                  baseline_result=str(result_path),
                  baseline_result_sha256=sha256(result_path.read_bytes()).hexdigest(),
                  baseline_actor_status=result.get("status"),
                  recovered_full=bool(not full(row["baseline"]) and full(row["both"])),
                  any_score_gain=bool(not full(row["baseline"]) and row["both"]>row["baseline"]+1e-12),
                  has_recovery_archive=bool(row["expert_tested"] or row["hierarchical_tested"]),
                  excluded_nonterminal_records=skipped,
                  timing_note=("Later Actor programs exist; the verdict and final artifact may refer to different states."
                               if later else "No later .py/.sh Actor program is archived; semantic state identity is not independently proved."),
                  missing_reason=("No valid primary verify2 record in the selected baseline run. No verdict inferred or borrowed."
                                  if verdict=="MISSING" else None))
    return record


def summarize(rows):
    groups = []
    for group in GROUPS:
        subset = [r for r in rows if r["verdict_group"]==group]
        incomplete = [r for r in subset if not r["baseline_full"]]
        n = len(incomplete)
        clean = [r for r in subset if r["subsequent_program_count"]==0]
        groups.append(dict(verifier_group=group,tasks=len(subset),
            baseline_full=sum(r["baseline_full"] for r in subset),baseline_not_full=n,
            any_score_gain=sum(r["any_score_gain"] for r in incomplete),
            recovered_full=sum(r["recovered_full"] for r in incomplete),
            recovery_archives=sum(r["has_recovery_archive"] for r in incomplete),
            any_gain_percent=100*sum(r["any_score_gain"] for r in incomplete)/n if n else None,
            full_recovery_percent=100*sum(r["recovered_full"] for r in incomplete)/n if n else None,
            tasks_with_later_programs=sum(r["subsequent_program_count"]>0 for r in subset),
            no_later_program_tasks=len(clean),
            no_later_program_not_full=sum(not r["baseline_full"] for r in clean),
            task_ids=[r["task"] for r in subset],
            incomplete_task_ids=[r["task"] for r in incomplete],
            recovered_task_ids=[r["task"] for r in incomplete if r["recovered_full"]]))
    return groups


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    source = read(SOURCE)
    rows = [audit_task(r) for r in source["per_task"]]
    assert len(rows)==82 and len({r["task"] for r in rows})==82
    groups = summarize(rows)
    assert sum(r["baseline_full"] for r in rows)==32
    assert sum(r["recovered_full"] for r in rows)==12
    assert sum(r["tasks"] for r in groups)==82
    for task in ["T004","T008"]:
        r = next(r for r in rows if r["task"]==task)
        assert r["verdict_group"]=="PASS" and r["recovered_full"]
    write_csv(OUT/"ALL_82_VERIFIER_AND_SCORES.csv",rows)
    write_csv(OUT/"GROUP_STATISTICS.csv",groups)
    payload = dict(source=str(SOURCE),source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                   selection_policy="Freeze the same per-task baseline winner as the current 82-task score audit; no replacement run chosen by verdict.",
                   verdict_policy="Last valid raw primary verify2*.json record, ordered by iteration and numbered suffix; wrong maps to FAIL per core/verifier.py.",
                   source_binding="Exact run directory and file hash; result and verdict must refer to the same selected baseline archive.",
                   no_score_based_verdict_inference=True,no_cross_run_verdict_filling=True,
                   nonterminal_and_missing_retained=True,
                   recovery_definition="Historical best score reaches full score after a non-full selected baseline; branches and budgets differ.",
                   state_pairing_limitation="A last recorded verdict is not guaranteed to describe the final artifact; subsequent Actor programs are separately flagged.",
                   groups=groups,tasks=rows,model_calls=0,actor_calls=0,evaluator_calls=0,
                   limitations=source["limitations"])
    (OUT/"AUDIT.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","DejaVu Serif"],
                         "font.size":9,"axes.labelsize":10,"axes.linewidth":.7,
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axes = plt.subplots(1,2,figsize=(11.5,4.7))
    fig.subplots_adjust(left=.065,right=.985,top=.745,bottom=.265,wspace=.2)
    fig.add_artist(Line2D([.05,.98],[.985,.985],transform=fig.transFigure,color="#2C2927",
                         linewidth=1.2,linestyle=(0,(8,6))))
    fig.text(.525,.938,"Verifier Feedback and Actual Task Outcomes",ha="center",fontsize=17,fontweight="bold")
    fig.text(.525,.883,"82 selected baseline archives  ·  Verifier labels read directly from raw logs",
             ha="center",fontsize=10,color="#6E6761")
    x = np.arange(4)
    a = axes[0]
    fulfilled = [g["baseline_full"] for g in groups]
    incomplete = [g["baseline_not_full"] for g in groups]
    a.bar(x,fulfilled,width=.52,color="#B8CBE2",edgecolor="white",linewidth=.5,label="Final score = 1")
    a.bar(x,incomplete,bottom=fulfilled,width=.52,color="#C5ADD0",edgecolor="#5C505E",linewidth=.6,label="Final score < 1")
    for xx,g in zip(x,groups):
        total_label = f"n = {g['tasks']}"
        if g["baseline_full"] < 5:
            total_label += f"\nfull = {g['baseline_full']}"
        else:
            a.text(xx,g["baseline_full"]/2,str(g["baseline_full"]),ha="center",va="center",fontsize=10)
        a.text(xx,g["tasks"]+1.1,total_label,ha="center",va="bottom",fontsize=8.5,fontweight="bold")
        a.text(xx,g["baseline_full"]+g["baseline_not_full"]/2,str(g["baseline_not_full"]),ha="center",va="center",fontsize=10)
    a.set(ylim=(0,max(g["tasks"] for g in groups)+12),yticks=range(0,61,15),
          ylabel="Number of tasks",xticks=x,xticklabels=GROUPS)
    a.set_title("(a) Last Verifier record vs. baseline score",loc="left",fontsize=10.5,fontweight="bold",pad=10)
    fig.legend(handles=[Patch(facecolor="#B8CBE2",label="Final score = 1"),
                        Patch(facecolor="#C5ADD0",edgecolor="#5C505E",linewidth=.6,label="Final score < 1")],
               loc="center",bbox_to_anchor=(.29,.817),ncol=2,frameon=False,fontsize=8.5)
    b = axes[1]
    for offset,key,color,label in [(-.16,"any_gain_percent","#A6C3B2","Any score gain"),
                                   (.16,"full_recovery_percent","#DDAA99","Full recovery")]:
        values = [g[key] for g in groups]
        b.bar(x+offset,values,width=.29,color=color,edgecolor="#524840" if offset>0 else "white",linewidth=.65,label=label)
        for xx,value,g in zip(x+offset,values,groups):
            numerator = g["any_score_gain" if offset<0 else "recovered_full"]
            b.text(xx,value+1.0,f"{value:.2f}\n{numerator}/{g['baseline_not_full']}",ha="center",va="bottom",fontsize=8.5)
    b.set(ylim=(0,60),yticks=range(0,61,15),ylabel="Recorded recovery among non-full tasks (%)",
          xticks=x,xticklabels=[f"{g['verifier_group']}\n(incomplete n={g['baseline_not_full']})" for g in groups])
    b.set_title("(b) Subsequent archived recovery",loc="left",fontsize=10.5,fontweight="bold",pad=10)
    fig.legend(handles=[Patch(facecolor="#A6C3B2",label="Any score gain"),
                        Patch(facecolor="#DDAA99",edgecolor="#524840",linewidth=.65,label="Full recovery")],
               loc="center",bbox_to_anchor=(.77,.817),ncol=2,frameon=False,fontsize=8.5)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#E9E6E3",linewidth=.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5,labelsize=9)
    fig.text(.525,.126,"UNVERIFIED and missing records are retained; no verdict is inferred from a score or borrowed from another run.",
             ha="center",fontsize=7.7,color="#766F69")
    later = sum(r["subsequent_program_count"]>0 for r in rows)
    fig.text(.525,.082,f"{later} tasks have Actor programs after the last check: disagreement does not by itself establish a Verifier error.",
             ha="center",fontsize=7.7,color="#766F69")
    fig.text(.525,.038,"Recovery uses task-wise archival best results with unequal coverage; it is not a matched-budget causal comparison.",
             ha="center",fontsize=7.7,color="#766F69")
    stem = "Figure6_Verifier_Feedback_Outcome_Gap"
    for ext in ["pdf","svg","png"]:
        path = OUT/f"{stem}.{ext}"
        fig.savefig(path,dpi=600)
        shutil.copy2(path,DATA/path.name)
    fig.savefig(OUT/"PREVIEW.png",dpi=160)
    plt.close(fig)
    lines = ["Figure6：原始Verifier记录与评分结果差异", "",
             "每题使用与当前82题统计相同的基线运行；读取同一目录最后一条有效verify2记录。",
             "wrong按系统语义映射为FAIL；UNVERIFIED和缺失独立保留，不从得分反推。",
             "结果对照使用该运行基线分数；后续恢复为已有两条路线逐任务最高分，非同预算因果实验。", "",
             "| 原Verifier记录 | 任务数 | 基线满分 | 基线未满分 | 有后续恢复记录 | 有得分改善 | 后续满分 | 记录恢复率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        lines.append(f"| {g['verifier_group']} | {g['tasks']} | {g['baseline_full']} | {g['baseline_not_full']} | "
                     f"{g['recovery_archives']} | {g['any_score_gain']} | {g['recovered_full']} | {g['full_recovery_percent']:.2f}% |")
    lines += ["", "最后一次检查后仍有Actor程序的任务："+"、".join(r['task'] for r in rows if r['subsequent_program_count']),
              "这说明检查状态与最终状态可能不同，不能把所有差异都解释为Verifier误判。",
              "没有后续程序也不构成对状态完全相同的独立语义证明。", ""]
    for group in groups:
        lines.append(group['verifier_group']+"组后续满分："+"、".join(group['recovered_task_ids']))
    lines += ["", "T004、T008均已从原始verify2.json确认PASS，且基线未满分、后续修复满分。",
              "未找到原始结论的9题仍标缺失，不以其他同题运行补填。"]
    (OUT/"REPORT_中文.txt").write_text("\n".join(lines)+'\n')
    print("\n".join(lines))
    print(DATA/f"{stem}.pdf")


if __name__=="__main__":
    main()
