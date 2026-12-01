"""Plot best archived full-success rates using the official 0808 challenge tags.

The tags overlap. These are task-wise archival maxima, not single-run accuracy
and not an equal-budget recovery experiment. No inference or scoring is run.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
OFFICIAL = DATA / "OSWorld-V2"
OUT = ROOT / "runtime_runs/official_category_success_82_20261105"
SOURCE = ROOT / "runtime_runs/archival_component_metrics_actual_interventions_20261105/AUDIT.json"
TAGS = [
    ("cross_source_reasoning", "跨来源推理", "Cross-source\nreasoning"),
    ("implicit_state_inference", "隐含状态推断", "Implicit-state\ninference"),
    ("multi_item_state_tracking", "多对象状态跟踪", "Multi-item\nstate tracking"),
    ("conflict_disambiguation", "冲突消解", "Conflict\ndisambiguation"),
    ("tutorial_following", "遵循操作指南", "Tutorial\nfollowing"),
    ("visual_spatial_precision", "视觉与空间精度", "Visual-spatial\nprecision"),
    ("multimodal_editing", "多模态编辑", "Multimodal\nediting"),
    ("dynamic_environment", "动态环境", "Dynamic\nenvironment"),
    ("streaming_interaction", "实时交互", "Streaming\ninteraction"),
    ("human_in_the_loop", "主动询问与人机协作", "Proactive\ninteraction"),
]


def full(value):
    return abs(value - 1) <= 1e-12


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    source = json.loads(SOURCE.read_text())
    tasks = {r["task"][1:]: r for r in source["per_task"]}
    assert len(tasks) == 82
    baseline_full = {t for t, r in tasks.items() if full(r["baseline"])}
    combined_full = {t for t, r in tasks.items() if full(r["both"])}
    assert len(baseline_full) == 32 and len(combined_full) == 44
    counts, bindings, sources, memberships = [], [], [], {t: [] for t in tasks}
    for stem, chinese, label in TAGS:
        relative = f"evaluation_examples/{stem}.json"
        path = OFFICIAL / relative
        raw = path.read_bytes()
        release = subprocess.run(["git", "-C", str(OFFICIAL), "show", "v2026.08.08:" + relative],
                                 check=True, capture_output=True).stdout
        # Require exact 0808 membership; formatting differences are immaterial.
        official_ids = json.loads(raw)[stem]
        assert json.loads(release)[stem] == official_ids
        selected = sorted(set(official_ids) & tasks.keys())
        b = sorted(set(selected) & baseline_full)
        m = sorted(set(selected) & combined_full)
        n = len(selected)
        assert n > 0 and set(b) <= set(m)
        row = dict(tag=stem, category_chinese=chinese, plot_label=label, tasks=n,
                   baseline_full=len(b), online_mam_full=len(m),
                   baseline_success_percent=100 * len(b) / n,
                   online_mam_success_percent=100 * len(m) / n,
                   improvement_percentage_points=100 * (len(m) - len(b)) / n,
                   task_ids=";".join("T" + t for t in selected),
                   baseline_full_task_ids=";".join("T" + t for t in b),
                   online_mam_full_task_ids=";".join("T" + t for t in m))
        counts.append(row)
        sources.append(dict(tag=stem, path=str(path), sha256=sha256(raw).hexdigest(),
                            release="v2026.08.08", original_task_count=len(official_ids),
                            public_url=f"https://github.com/xlang-ai/OSWorld-V2/blob/v2026.08.08/{relative}"))
        for t in selected:
            memberships[t].append(stem)
            r = tasks[t]
            bindings.append(dict(task="T" + t, tag=stem, category_chinese=chinese,
                                 baseline_best_score=r["baseline"], online_mam_best_score=r["both"],
                                 baseline_full=full(r["baseline"]), online_mam_full=full(r["both"]),
                                 baseline_path=r["baseline_path"],
                                 recovery_path=(r["hierarchical_best_path"] if r["hierarchical"] > r["expert_guided"]
                                                else r["expert_best_path"])))
    assert all(memberships.values())
    write_csv(OUT / "CATEGORY_SUCCESS.csv", counts)
    write_csv(OUT / "TASK_CATEGORY_SCORES.csv", bindings)
    audit = dict(tasks=82, baseline_full_tasks=32, combined_full_tasks=44,
                 category_source="Official v2026.08.08 evaluation_examples challenge lists",
                 category_sources=sources, score_source=str(SOURCE),
                 score_source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                 metric="Full success: abs(score - 1) <= 1e-12; take the best archived score per task and method",
                 single_run_accuracy=False, repeated_attempt_curve=False, equal_budget_comparison=False,
                 category_membership_is_overlapping=True,
                 unique_covered_tasks=sum(bool(v) for v in memberships.values()),
                 multiply_tagged_tasks=sum(len(v) > 1 for v in memberships.values()),
                 category_memberships=memberships, category_statistics=counts,
                 source_caveats=source["limitations"], model_calls=0, actor_calls=0, evaluator_calls=0)
    (OUT / "AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                         "font.size": 9.5, "axes.labelsize": 10, "axes.linewidth": .7,
                         "xtick.labelsize": 8.7, "ytick.labelsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.35), sharey=True)
    fig.subplots_adjust(left=.065, right=.987, bottom=.255, top=.77, wspace=.13)
    fig.add_artist(Line2D([.05, .98], [.985, .985], transform=fig.transFigure,
                         color="#272524", linewidth=1.2, linestyle=(0, (8, 6))))
    fig.text(.525, .94, "Success Across Official Challenge Categories", ha="center", va="center",
             fontsize=17, fontweight="bold")
    fig.text(.525, .884, "OSWorld 2.0  ·  82 tasks  ·  Best archived score per task", ha="center",
             va="center", fontsize=10, color="#6B6561")
    fig.legend(handles=[Patch(facecolor="#B8CBE2", edgecolor="none", label="RSIAgent"),
                        Patch(facecolor="#DDAA99", edgecolor="#34302D", linewidth=.65, label="+ Online-MAM")],
               ncol=2, loc="center", bbox_to_anchor=(.525, .825), frameon=False,
               handlelength=1.3, columnspacing=2.7, fontsize=10)
    for panel, ax in enumerate(axes):
        group = counts[panel * 5:(panel + 1) * 5]
        x = np.arange(5)
        b = np.array([r["baseline_success_percent"] for r in group])
        m = np.array([r["online_mam_success_percent"] for r in group])
        width = .30
        bars_b = ax.bar(x - width / 2, b, width=width, color="#B8CBE2", edgecolor="white", linewidth=.4)
        bars_m = ax.bar(x + width / 2, m, width=width, color="#DDAA99", edgecolor="#34302D", linewidth=.75)
        for bars, vals in [(bars_b, b), (bars_m, m)]:
            for bar, value in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.2f}",
                        ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#292624")
        for xx, row in zip(x, group):
            high = row["online_mam_success_percent"] + 8.8
            ax.plot([xx - .23, xx - .23, xx + .23, xx + .23],
                    [high - 1.5, high, high, high - 1.5], color="#F08E9B", linewidth=.65)
            ax.text(xx, high + 1.3, f"+{row['improvement_percentage_points']:.2f} pp",
                    ha="center", va="bottom", fontsize=8.2, color="#F08E9B")
        ax.set(ylim=(0, 105), xlim=(-.55, 4.55), yticks=range(0, 101, 20),
               xticks=x, xticklabels=[r["plot_label"] + f"\n(n = {r['tasks']})" for r in group])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=5)
        ax.grid(axis="y", color="#E9E6E3", linewidth=.5)
        ax.set_axisbelow(True)
        ax.set_ylabel("Full success rate (%)" if panel == 0 else "")
    fig.text(.525, .095, "Official challenge tags overlap: the same task can appear in multiple categories.",
             ha="center", fontsize=8, color="#756E68")
    fig.text(.525, .05, "Success = full score. Historical task-wise best results; not a single-run or matched-budget evaluation.",
             ha="center", fontsize=8, color="#756E68")
    stem = "OnlineMAM_82Task_Official_Category_Success"
    for extension in ["pdf", "svg", "png"]:
        target = OUT / f"{stem}.{extension}"
        fig.savefig(target, dpi=600)
        shutil.copy2(target, DATA / target.name)
    fig.savefig(OUT / "PREVIEW.png", dpi=160)
    plt.close(fig)
    lines = ["官方类别成功率：82题逐任务归档最高分", "",
             "官方类别取自OSWorld-V2 v2026.08.08 evaluation_examples的10种能力标签。",
             "全部82题都有标签；67题有多个标签，所以各类题数不能相加当作总题数。",
             "每题使用各方法已保存的最高成绩；满分才算成功，不是单次运行成功率。", "",
             "| 官方类别 | 题数 | RSIAgent满分／成功率 | 加入Online-MAM满分／成功率 | 提升 |",
             "|---|---:|---:|---:|---:|"]
    for r in counts:
        n = r["tasks"]
        lines.append(f"| {r['category_chinese']} | {n} | {r['baseline_full']}/{n}＝{r['baseline_success_percent']:.2f}% | "
                     f"{r['online_mam_full']}/{n}＝{r['online_mam_success_percent']:.2f}% | +{r['improvement_percentage_points']:.2f}个百分点 |")
    lines += ["", "总体（去重）：RSIAgent32/82＝39.02%；加入Online-MAM44/82＝53.66%。",
              "human_in_the_loop在本地0808文件中的名称对应官网当前Proactive Interaction标签。",
              "沿用现有归档范围及其复评、追加用户请求和不同恢复版本说明，详见AUDIT.json。"]
    (OUT / "REPORT_中文.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(DATA / (stem + ".pdf"))


if __name__ == "__main__":
    main()
