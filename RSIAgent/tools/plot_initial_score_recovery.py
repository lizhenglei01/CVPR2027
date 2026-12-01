"""Descriptive recovery by initial archived score, with coverage kept explicit.

Page 1 uses method-specific evaluated cohorts. Page 2 uses the same incomplete
task cohort for documented contribution accounting, carrying baseline for an
untested branch. Neither page is a controlled ablation or a new experiment.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
SOURCE = ROOT / "runtime_runs/archival_component_metrics_actual_interventions_20261105/AUDIT.json"
OUT = ROOT / "runtime_runs/initial_score_recovery_analysis_20261105"
BINS = [(0, .25), (.25, .5), (.5, .75), (.75, 1)]
METHODS = [
    ("hierarchical", "Hierarchical inspection", "#C7D5A7"),
    ("expert_guided", "Expert-guided recovery*", "#C5ADD0"),
    ("both", "Both (task-wise best)", "#DDAA99"),
]


def full(score):
    return abs(score - 1) <= 1e-12


def tested(row, method):
    if method == "both":
        return row["expert_tested"] or row["hierarchical_tested"]
    return row["hierarchical_tested" if method == "hierarchical" else "expert_tested"]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build(audit):
    initial_failures = [r for r in audit["per_task"] if not full(r["baseline"])]
    assert len(initial_failures) == 50
    summaries, task_rows = [], []
    for index, (low, high) in enumerate(BINS):
        cohort = [r for r in initial_failures if low <= r["baseline"] < high]
        assert cohort
        for method, _, _ in METHODS:
            available = [r for r in cohort if tested(r, method)]
            recovered = sum(full(r[method]) for r in available)
            gains = [r[method] - r["baseline"] for r in available]
            assert all(g >= -1e-12 for g in gains)
            # Absent branch values in the source are carry-forward baseline.
            # Validate this invariant before computing common-cohort accounting.
            assert all(abs(r[method] - r["baseline"]) < 1e-12
                       for r in cohort if not tested(r, method))
            summaries.append(dict(
                bin=index, low=low, high=high, initial_failures=len(cohort),
                method=method, evaluated_tasks=len(available), untested_tasks=len(cohort)-len(available),
                recovered_full=recovered, total_gain=sum(gains),
                evaluated_recovery_percent=100 * recovered / len(available) if available else None,
                evaluated_mean_gain_pp=100 * sum(gains) / len(available) if available else None,
                documented_recovery_yield_percent=100 * recovered / len(cohort),
                documented_mean_gain_pp=100 * sum(gains) / len(cohort),
                all_bin_task_ids=";".join(r["task"] for r in cohort),
                evaluated_task_ids=";".join(r["task"] for r in available),
                recovered_task_ids=";".join(r["task"] for r in available if full(r[method])),
            ))
            for r in cohort:
                task_rows.append(dict(task=r["task"], bin=index, low=low, high=high,
                                      initial_score=r["baseline"], method=method,
                                      available_evaluation=tested(r, method), retained_score=r[method],
                                      recorded_gain=r[method]-r["baseline"],
                                      recovered=bool(tested(r, method) and full(r[method])),
                                      baseline_path=r["baseline_path"],
                                      method_path=(r["hierarchical_best_path"] if method == "hierarchical"
                                                   else r["expert_best_path"] if method == "expert_guided"
                                                   else r["hierarchical_best_path"] if r["hierarchical"] > r["expert_guided"]
                                                   else r["expert_best_path"])))
    assert sum(r["recovered_full"] for r in summaries if r["method"] == "both") == 12
    assert sum(r["evaluated_tasks"] for r in summaries if r["method"] == "both") == 16
    return initial_failures, summaries, task_rows


def draw(rows, mode):
    conditional = mode == "evaluated"
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.8))
    fig.subplots_adjust(left=.065, right=.985, bottom=.28, top=.755, wspace=.18)
    fig.add_artist(Line2D([.05, .98], [.985, .985], transform=fig.transFigure,
                         color="#292624", linewidth=1.15, linestyle=(0, (8, 6))))
    fig.text(.525, .938, "Recovery by Initial Task Score", ha="center", va="center",
             fontsize=17, fontweight="bold")
    subtitle = ("Evaluated tasks only  ·  Method-specific coverage is shown above each bar"
                if conditional else "Documented contribution across all 50 initially incomplete tasks")
    fig.text(.525, .886, subtitle, ha="center", fontsize=10, color="#6C6561")
    handles = [Line2D([], [], color="#9A9A9A", linestyle="--", linewidth=1,
                      label="Original state (zero reference)")]
    handles += [Patch(facecolor=color, edgecolor="#433A35" if method == "both" else "none",
                      linewidth=.7, label=label) for method, label, color in METHODS]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.525, .824), ncol=4,
               frameon=False, handlelength=1.4, columnspacing=1.7, fontsize=9)
    metrics = (["evaluated_recovery_percent", "evaluated_mean_gain_pp"] if conditional
               else ["documented_recovery_yield_percent", "documented_mean_gain_pp"])
    titles = (["(a) Full recovery rate", "(b) Mean partial-score improvement"] if conditional
              else ["(a) Documented full recovery / initial failures", "(b) Mean documented gain / initial failures"])
    maxes = [123, 91] if conditional else [55, 40]
    ticks = [range(0, 101, 20), range(0, 81, 20)] if conditional else [range(0, 51, 10), range(0, 41, 10)]
    bins = [next(r for r in rows if r["bin"] == i) for i in range(4)]
    labels = [f"[{r['low']:g}, {r['high']:g})\n(initial n = {r['initial_failures']})" for r in bins]
    x, width = np.arange(4), .24
    for panel, (ax, metric) in enumerate(zip(axes, metrics)):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E9E6E3", linewidth=.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=5)
        ax.set(xticks=x, xticklabels=labels, xlim=(-.6, 3.6), ylim=(0, maxes[panel]), yticks=ticks[panel],
               xlabel="Initial partial-score interval",
               ylabel="Recovery (%)" if panel == 0 else "Score gain (percentage points)")
        ax.set_title(titles[panel], loc="left", fontsize=11, fontweight="bold", pad=11)
        ax.axhline(0, color="#9A9A9A", linewidth=1, linestyle="--", zorder=4)
        for j, (method, _, color) in enumerate(METHODS):
            selected = [r for r in rows if r["method"] == method]
            for xx, row in zip(x + (j-1)*width, selected):
                value = row[metric]
                if conditional and value is None:
                    ax.text(xx, 2.2 if panel == 0 else 1.6, "N/A", ha="center", va="bottom",
                            fontsize=8.3, color="#99918B", rotation=90)
                    continue
                ax.bar(xx, value, width=width*.88, color=color,
                       edgecolor="#433A35" if method == "both" else "white",
                       linewidth=.7 if method == "both" else .3)
                if panel == 0:
                    denominator = row["evaluated_tasks"] if conditional else row["initial_failures"]
                    line2 = f"{row['recovered_full']}/{denominator}"
                else:
                    line2 = f"n={row['evaluated_tasks']}"
                star = "*" if not conditional and row["evaluated_tasks"] == 0 else ""
                number = f"{value:.1f}" if panel == 0 else f"{value:.2f}"
                ax.text(xx, value + maxes[panel]*.017, f"{number}{star}\n{line2}",
                        ha="center", va="bottom", fontsize=7.6,
                        color="#292624" if row["evaluated_tasks"] else "#99918B")
    notes = (["N/A = no evaluated archive for that method and interval. Cohorts differ; bars are not a controlled efficacy ranking.",
              "* Expert route includes historical attribution, Skill and Memory variants. Both = best available route, not a new combined run.",
              "Original-state reference is zero by definition; no additional RSIAgent continuation was measured."] if conditional else
             ["Untested branches retain baseline only for contribution accounting; a zero with * is not an observed repair failure.",
              "* Expert route includes historical attribution, Skill and Memory variants. Both = task-wise best of available routes.",
              "n = evaluated tasks. Common denominators do not imply common coverage or matched budgets."])
    for y, note in zip([.122, .080, .038], notes):
        fig.text(.525, y, note, ha="center", fontsize=7.5, color="#766F69")
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    audit = json.loads(SOURCE.read_text())
    failures, summary, tasks = build(audit)
    write_csv(OUT / "BIN_METRICS.csv", summary)
    write_csv(OUT / "TASK_METHOD_COVERAGE.csv", tasks)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                         "font.size": 9, "axes.labelsize": 9.6, "axes.linewidth": .7,
                         "xtick.labelsize": 8.8, "ytick.labelsize": 9,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    plots = [draw(summary, "evaluated"), draw(summary, "contribution")]
    pdf_name = "Figure4_Recovery_By_Initial_Score.pdf"
    with PdfPages(OUT / pdf_name) as pdf:
        for name, fig in zip(["Evaluated_Cohorts", "Common_Cohort_Contribution"], plots):
            pdf.savefig(fig)
            for extension in ["pdf", "svg", "png"]:
                target = OUT / f"Figure4_{name}.{extension}"
                fig.savefig(target, dpi=600)
                shutil.copy2(target, DATA / target.name)
            fig.savefig(OUT / f"{name}_preview.png", dpi=160)
            plt.close(fig)
    shutil.copy2(OUT / pdf_name, DATA / pdf_name)
    provenance = dict(source=str(SOURCE), source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                      initial_full_tasks=32, initial_incomplete_tasks=50, final_full_tasks=44,
                      newly_recovered_full_tasks=12, expert_evaluated_tasks=14,
                      hierarchical_evaluated_tasks=2, union_evaluated_tasks=16,
                      baseline_reference="Original incomplete state; zero recovery and zero gain by definition, not new retry data.",
                      bins=BINS, summary=summary, page1="Method-specific evaluated cohorts; missing arms remain N/A.",
                      page2="Documented contribution per common initial-failure cohort; untested arms carried at baseline, not observed failures.",
                      expert_route_is_literal_four_experts_only=False, combined_is_new_run=False,
                      limitations=audit["limitations"], model_calls=0, actor_calls=0, evaluator_calls=0)
    (OUT / "AUDIT.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    lines = ["Figure4 初始得分与恢复：历史记录分析", "",
             "82题中32题初始已满分；分析剩余50题。各区间不重叠，合计50题。",
             "第一页分母：每个方法在该档有记录的任务数。无记录为N/A，不能当失败。",
             "第二页分母：该档全部初始失败任务数。未测试路线沿用初始分，只用于已记录贡献统计。",
             "原始状态：恢复率与增量均为0参照，不代表额外运行原系统后仍为0。",
             "专家路线含历史单归因、四/五专家、Skill/Memory，不能称严格四专家消融。",
             "两者最佳取已有结果的较高者，不代表重新执行了完整组合流程。", "",
             "| 区间 | 初始未满分数 | 方法 | 实测题数 | 恢复满分 | 实测恢复率 | 实测平均增益(pp) | 全区间记录恢复率 | 全区间记录平均增益(pp) |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        tested_rate = 'N/A' if r['evaluated_recovery_percent'] is None else f"{r['evaluated_recovery_percent']:.2f}%"
        tested_gain = 'N/A' if r['evaluated_mean_gain_pp'] is None else f"{r['evaluated_mean_gain_pp']:.2f}"
        lines.append(f"| [{r['low']},{r['high']}) | {r['initial_failures']} | {r['method']} | {r['evaluated_tasks']} | "
                     f"{r['recovered_full']} | {tested_rate} | {tested_gain} | {r['documented_recovery_yield_percent']:.2f}% | {r['documented_mean_gain_pp']:.2f} |")
    (OUT / "REPORT_中文.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(DATA / pdf_name)


if __name__ == "__main__":
    main()
