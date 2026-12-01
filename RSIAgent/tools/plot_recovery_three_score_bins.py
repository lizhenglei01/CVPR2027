"""Plot archival recovery in three initial-score bins without imputing failures.

The published figure uses the complete initial-incomplete cohort in each bin
(17, 25, 8) for EVERY method and BOTH metrics. Coverage remains in the data
tables, not the plotting denominator. No model, Actor, or grader is called.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runtime_runs/archival_component_metrics_actual_interventions_20261105/AUDIT.json"
OUT = ROOT.parent / "OnlineMAM_Recovery_Analysis_Figures"
DATA = OUT / "data/initial_score_bins"
BASE = "Appendix_Recovery_By_Initial_Score"
BINS = [(0.0, 0.5), (0.5, 0.9), (0.9, 1.0)]
METHODS = [
    ("hierarchical", "Hierarchical inspection", "#C7D5A7"),
    ("expert_guided", "Expert-guided recovery", "#C5ADD0"),
    ("both", "Both (task-wise best)", "#DDAA99"),
]


def is_full(score):
    return abs(score - 1.0) <= 1e-12


def is_evaluated(row, method):
    if method == "both":
        return row["hierarchical_tested"] or row["expert_tested"]
    return row["hierarchical_tested" if method == "hierarchical" else "expert_tested"]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(audit):
    rows = audit["per_task"]
    assert len(rows) == 82 and len({r["task"] for r in rows}) == 82
    incomplete = [r for r in rows if not is_full(r["baseline"])]
    assert len(incomplete) == 50
    assert sum(is_full(r["baseline"]) for r in rows) == 32
    summary, coverage = [], []
    for index, (low, high) in enumerate(BINS):
        cohort = [r for r in incomplete if low <= r["baseline"] < high]
        for method, _, _ in METHODS:
            evaluated = [r for r in cohort if is_evaluated(r, method)]
            for row in cohort:
                available = is_evaluated(row, method)
                # Source already carries baseline for untested branches.
                assert row[method] >= row["baseline"] - 1e-12
                if not available:
                    assert abs(row[method] - row["baseline"]) <= 1e-12
                assert abs(row["both"] - max(row["baseline"], row["expert_guided"], row["hierarchical"])) <= 1e-12
                winning_path = (row["hierarchical_best_path"] if method == "hierarchical" else
                                row["expert_best_path"] if method == "expert_guided" else
                                row["hierarchical_best_path"] if row["hierarchical"] > row["expert_guided"] else
                                row["expert_best_path"])
                coverage.append(dict(
                    task=row["task"], bin_index=index, bin_low=low, bin_high_exclusive=high,
                    initial_score=row["baseline"], method=method, evaluated=available,
                    expert_tested=row["expert_tested"], hierarchical_tested=row["hierarchical_tested"],
                    retained_score=row[method], recorded_gain=row[method]-row["baseline"],
                    evaluated_gain=(row[method]-row["baseline"]) if available else None,
                    observed_full_recovery=bool(available and is_full(row[method])),
                    missing_status="evaluated" if available else "untested_baseline_carry_not_observed_failure",
                    baseline_path=row["baseline_path"], retained_result_path=winning_path,
                    expert_winning_category=row["expert_winning_category"],
                ))
            n, full_count = len(evaluated), sum(is_full(r[method]) for r in evaluated)
            gain = sum(r[method] - r["baseline"] for r in evaluated)
            summary.append(dict(
                bin_index=index, bin_low=low, bin_high_exclusive=high,
                initial_incomplete_n=len(cohort), method=method, evaluated_n=n,
                untested_n=len(cohort)-n, full_recovery_n=full_count,
                total_recorded_score_gain=gain,
                documented_full_recovery_percent=100*full_count/len(cohort),
                documented_mean_score_gain_pp=100*gain/len(cohort),
                evaluated_full_recovery_percent=100*full_count/n if n else None,
                evaluated_mean_score_gain_pp=100*gain/n if n else None,
                cohort_task_ids=";".join(r["task"] for r in cohort),
                evaluated_task_ids=";".join(r["task"] for r in evaluated),
                full_recovery_task_ids=";".join(r["task"] for r in evaluated if is_full(r[method])),
            ))
    assert sum(r["initial_incomplete_n"] for r in summary if r["method"] == "both") == 50
    assert sum(r["full_recovery_n"] for r in summary if r["method"] == "both") == 12
    assert sum(r["evaluated_n"] for r in summary if r["method"] == "both") == 16
    return summary, coverage


def draw(summary, evaluated_only):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=.07, right=.975, bottom=.19, top=.73, wspace=.24)
    fig.add_artist(Line2D([.055, .975], [.985, .985], transform=fig.transFigure,
                         color="#49423D", linewidth=1.0))
    title = ("Recorded Recovery by Initial Score (Evaluated Tasks)" if evaluated_only else
             "Recorded Recovery by Initial Score (50 Initially Incomplete Tasks)")
    fig.text(.515, .925, title, ha="center", fontsize=18, fontweight="bold")
    fig.legend(handles=[Patch(facecolor=color, edgecolor="#63564D", linewidth=.45, label=label)
                        for _, label, color in METHODS], loc="center", bbox_to_anchor=(.515, .84),
               ncol=3, frameon=False, fontsize=10, handlelength=1.6, columnspacing=2.5)
    prefix = "evaluated" if evaluated_only else "documented"
    metrics = [prefix+"_full_recovery_percent", prefix+"_mean_score_gain_pp"]
    titles = ["(a) Recorded full recovery / initial tasks", "(b) Mean partial-score gain / initial tasks"]
    tops = [135, 90] if evaluated_only else [65, 40]
    yticks = [np.arange(0, 101, 20), np.arange(0, 81, 20)] if evaluated_only else [np.arange(0, 51, 10), np.arange(0, 36, 10)]
    x = np.arange(3)
    width = .245
    bin_rows = [next(r for r in summary if r["bin_index"] == i) for i in range(3)]
    labels = [f"[{r['bin_low']:g}, {r['bin_high_exclusive']:g})\nInitial n = {r['initial_incomplete_n']}" for r in bin_rows]
    for panel, (ax, metric) in enumerate(zip(axes, metrics)):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E9E6E2", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#AAA198")
        ax.tick_params(length=0, pad=7)
        ax.set(xticks=x, xticklabels=labels, xlim=(-.57, 2.57), ylim=(0, tops[panel]),
               yticks=yticks[panel], xlabel="Initial score interval",
               ylabel="Full recovery (%)" if panel == 0 else "Score gain (percentage points)")
        ax.set_title(titles[panel], fontsize=12, loc="left", fontweight="bold", pad=14)
        for method_index, (method, _, color) in enumerate(METHODS):
            selected = [r for r in summary if r["method"] == method]
            for xx, row in zip(x+(method_index-1)*width, selected):
                value = row[metric]
                if value is None:
                    ax.text(xx, tops[panel]*.025, "N/A\nn=0", ha="center", va="bottom", fontsize=9,
                            color="#8A827A", linespacing=1.5)
                    continue
                ax.bar(xx, value, width=width*.88, facecolor=color, edgecolor="#63564D",
                       linewidth=.45, zorder=3)
                denominator = row["evaluated_n"] if evaluated_only else row["initial_incomplete_n"]
                count = f"{row['full_recovery_n']}/{denominator}" if panel == 0 else f"N={denominator}"
                mark = "*" if not evaluated_only and row["evaluated_n"] == 0 else ""
                number = f"{value:.1f}%{mark}" if panel == 0 else f"{value:.2f}{mark}"
                ax.text(xx, value+tops[panel]*.023, number+"\n"+count,
                        ha="center", va="bottom", fontsize=7.5 if evaluated_only and panel == 0 else 8.3, linespacing=1.45,
                        color="#302C28" if row["evaluated_n"] else "#8A827A")
    # Protocol and aggregation explanations belong in the accompanying caption.
    return fig


def paper_captions():
    english = (
        "Recorded recovery contribution grouped by initial score for 50 initially incomplete tasks. "
        "Both panels use all tasks in each bin (N = 17, 25, 8) as denominators. "
        "(a) Fraction reaching score 1 in archived recovery records. "
        "(b) Mean score gain in percentage points, computed as "
        "100 × sum(retained score − initial score) / N. "
        "Untested routes retain initial scores for contribution accounting; 0* denotes no evaluated "
        "run for that route and bin, not an observed repair failure. "
        "Both (task-wise best) selects the best archived route per task and does not represent a joint execution. "
        "Historical expert-guided records include attribution, Skill and Memory variants. "
        "Coverage, budgets and model configurations differ; this is descriptive archival analysis, not a matched ablation."
    )
    chinese = (
        "图X：按初始得分分组的历史恢复贡献。50项初始未满分任务分为三个区间，"
        "两幅子图及全部方法均使用各组全部任务数N=17、25、8作为分母。"
        "(a) 已记录满分恢复数占该组任务数的比例；(b) 平均得分增益（百分点），"
        "计算为100×各任务保留得分与初始得分之差的总和/N。"
        "未测试路线仅沿用初始分用于贡献统计，0*表示该路线在该组没有实际评测记录，不表示修复失败。"
        "Both为逐任务历史最佳路线汇总，不代表组合系统的一次实际执行；专家路线包含历史归因、Skill和Memory变体。"
        "各路线覆盖、预算及模型配置不同，本图为归档描述性统计，不构成匹配消融实验。"
    )
    return english, chinese


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    raw = SOURCE.read_bytes()
    audit = json.loads(raw)
    summary, coverage = summarize(audit)
    write_csv(DATA/"BIN_SUMMARY.csv", summary)
    write_csv(DATA/"TASK_METHOD_COVERAGE.csv", coverage)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                         "font.size": 10, "axes.labelsize": 10, "axes.labelpad": 11,
                         "axes.linewidth": .65, "xtick.labelsize": 10, "ytick.labelsize": 9.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    assert [r['initial_incomplete_n'] for r in summary if r['method'] == 'both'] == [17, 25, 8]
    fig = draw(summary, evaluated_only=False)
    # The user-requested Evaluated_Subsets filename is retained as a compatibility
    # alias; its content now uses the full initial-bin cohort, never tested-only N.
    for extension in ['png', 'svg', 'pdf']:
        target = OUT / f'{BASE}.{extension}'
        fig.savefig(target, dpi=300)
        alias = OUT / f'{BASE}_Evaluated_Subsets.{extension}'
        shutil.copy2(target, alias)
        shutil.copy2(target, ROOT.parent / target.name)
        shutil.copy2(alias, ROOT.parent / alias.name)
    # Keep any pre-existing common-cohort aliases synchronized without recreating
    # additional aliases that the user may have removed from the working folder.
    for extension in ['png', 'svg', 'pdf']:
        target = OUT / f'{BASE}_Common_Cohort_Contribution.{extension}'
        if target.exists():
            fig.savefig(target, dpi=300)
    fig.savefig(DATA / 'page_1_preview.png', dpi=135)
    fig.savefig(DATA / 'page_2_preview.png', dpi=135)
    plt.close(fig)
    provenance = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(), source=str(SOURCE),
        source_sha256=sha256(raw).hexdigest(), source_bytes=len(raw), script=str(Path(__file__).resolve()),
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), bins=BINS,
        total_tasks=82, initial_full_n=32, initial_incomplete_n=50,
        page_1="Common initial-incomplete cohort; denominators 17/25/8 for all methods and both metrics.",
        published_pages=1, plot_denominator='initial_incomplete_n', plot_denominators=[17, 25, 8],
        legacy_filename_alias=BASE+'_Evaluated_Subsets', legacy_alias_is_no_longer_evaluated_only=True,
        full_recovery_definition="Evaluated recovery route has retained score within 1e-12 of 1; initial score below 1.",
        partial_score_gain_definition="100 * (retained final score - initial score), including gains reaching full score.",
        both_definition="Task-wise maximum of baseline and available expert/hierarchical scores; union of tested flags.",
        expert_guided_is_strict_four_expert_ablation=False, both_is_new_combined_run=False,
        coverage_is_matched=False, causal_or_efficiency_ranking_supported=False,
        model_calls=0, actor_calls=0, grader_calls=0, source_limitations=audit["limitations"],
        elapsed_seconds=time.perf_counter()-start,
    )
    (DATA/"PROVENANCE.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+"\n")
    english_caption,chinese_caption = paper_captions()
    (DATA/"CAPTION.txt").write_text(english_caption+"\n")
    (DATA/"CAPTION_中文.txt").write_text(chinese_caption+"\n",encoding='utf-8')
    report = ["初始得分三区间恢复统计（历史归档描述性分析）", "",
              "82题中32题初始满分；仅将50题初始未满分任务分入[0,0.5)、[0.5,0.9)、[0.9,1)，对应17、25、8题。",
              "新图为单页：每档全部初始未满分题数17、25、8为共同分母，左右两图和全部方法均统一。未测试路线仅沿用初始分；0*不是观测失败。",
              "Evaluated_Subsets旧文件名为兼容别名，内容已改为共同初始队列；不再使用7、4、3等实测子集数作绘图分母。实测覆盖仅保留在数据表中。",
              "各方法覆盖、预算、模型与开发版本不一致；本图统计已有恢复贡献，不能宣称公平的效果或效率优胜。",
              "满分恢复：初始未满分且实际测试路线的保留得分达到1。增益：保留得分减初始得分，含最终满分的增益，以百分点表示。",
              "Both为逐题已有路线最佳值，不代表新运行的组合系统。Expert含历史归因、四/五专家、Skill、Memory，不是严格四专家消融。",
              "本脚本仅读归档，模型/Actor/Grader调用均为0。图中N为该档全部初始未满分题数。", "",
              "区间 | 方法 | 初始题数 | 实测n | 恢复满分 | 共同分母恢复率 | 共同分母平均增益pp | 实测恢复率 | 实测平均增益pp"]
    for r in summary:
        er = "N/A" if r["evaluated_full_recovery_percent"] is None else f"{r['evaluated_full_recovery_percent']:.2f}%"
        eg = "N/A" if r["evaluated_mean_score_gain_pp"] is None else f"{r['evaluated_mean_score_gain_pp']:.4f}"
        report.append(f"[{r['bin_low']:g},{r['bin_high_exclusive']:g}) | {r['method']} | {r['initial_incomplete_n']} | {r['evaluated_n']} | "
                      f"{r['full_recovery_n']} | {r['documented_full_recovery_percent']:.2f}% | {r['documented_mean_score_gain_pp']:.4f} | {er} | {eg}")
    report += ["", "英文caption：", english_caption, "", "来源："+str(SOURCE), "SHA256："+provenance["source_sha256"],
               f"生成耗时：{provenance['elapsed_seconds']:.2f}秒", "PDF："+str(OUT/(BASE+".pdf"))]
    (DATA/"REPORT_中文.txt").write_text("\n".join(report)+"\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
