"""Compare archived scores using the explicitly requested five-position rule.

This rule fills missing positions with the observed task maximum and replaces
low early scores with later high scores. It does NOT measure recovery attempts.
Keep the measured nine-episode repair-attempt analysis on a separate page.
No model, Actor, evaluator or online service is invoked.
"""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_recorded_recovery_attempts import CASES, extract

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
TOLERANCE = 1e-12


def full(score):
    return abs(score - 1.0) <= TOLERANCE


def normalize(records):
    """Retain source/procedure for every observed or imputed score slot."""
    if not records:
        raise ValueError("A task has no observed score; do not invent one.")
    slots = [dict(r, processing="OBSERVED_INITIAL_POSITION") for r in records[:5]]
    if len(slots) < 5:
        best = max(records, key=lambda r: r["score"])
        while len(slots) < 5:
            slots.append(dict(best, processing="IMPUTED_OBSERVED_TASK_MAXIMUM"))
    else:
        for later in records[5:]:
            lowest = min(range(5), key=lambda i: slots[i]["score"])
            if later["score"] > slots[lowest]["score"]:
                replaced = slots[lowest]
                slots[lowest] = dict(later, processing="LATER_HIGHER_SCORE_REPLACES_MINIMUM",
                                     replaced_source=replaced["result_path"],
                                     replaced_score=replaced["score"])
    assert len(slots) == 5
    assert max(r["score"] for r in slots) == max(r["score"] for r in records)
    return slots


def ordering(record):
    path = Path(record["result_path"])
    matches = list(re.finditer(r"(2026\d{4})(?:_(\d{6}|\d{4})(?!\d))?", path.parent.name))
    if matches:
        date, time = matches[-1].groups()
        parsed = datetime.strptime(date + (time or "").ljust(6, "0"), "%Y%m%d%H%M%S")
        stamp = parsed.replace(tzinfo=ZoneInfo("Asia/Shanghai")).timestamp()
        basis = "LAST_DATE_IN_RUN_DIRECTORY; absent time=00:00; not verified evaluation time"
    else:
        stamp = path.stat().st_mtime
        basis = "FILE_MTIME_FALLBACK; chronology approximate"
    repeat = re.search(r"(?:repeat|_r)(\d+)", path.parent.name)
    return (stamp, int(repeat.group(1)) if repeat else 0, str(path)), basis


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, output, stem):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output / f"{stem}.{extension}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audit", type=Path,
                        default=ROOT / "runtime_runs/archival_component_metrics_20261105/AUDIT.json")
    parser.add_argument("--publish", action="store_true",
                        help="Replace generated current-directory figures, backing up existing versions.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.audit
    audit = json.loads(source.read_text())
    tasks = [r["task"].replace("T", "task_") for r in audit["per_task"]]
    assert len(tasks) == 82 and len(set(tasks)) == 82

    records, excluded, seen = [], [], set()
    for original in sorted(audit["classified_records"], key=lambda r: ordering(r)[0]):
        record = dict(original)
        actual_hash = sha256(Path(record["result_path"]).read_bytes()).hexdigest()
        if actual_hash != record["result_sha256"]:
            raise ValueError("Source changed since prior audit: " + record["result_path"])
        identity = (record["task"], actual_hash)
        if identity in seen:
            excluded.append(dict(result_path=record["result_path"], reason="IDENTICAL_RESULT_COPY"))
            continue
        if record["category"] == "MANUAL_PROBE":
            excluded.append(dict(result_path=record["result_path"], reason="MANUAL_PROBE"))
            continue
        seen.add(identity)
        record["order_basis"] = ordering(record)[1]
        records.append(record)

    methods = {
        "RSIAgent": lambda r: r["category"] == "BASELINE",
        "RSIAgent + Online-MAM (historical archive)": lambda r: True,
    }
    task_rows, curves, raw = [], [], []
    for method, accept in methods.items():
        selected = {}
        for task in tasks:
            observed = [r for r in records if r["task"] == task and accept(r)]
            selected[task] = normalize(observed)
            for index, record in enumerate(observed, 1):
                raw.append(dict(method=method, task=task, archived_record=index,
                                score=record["score"], category=record["category"],
                                order_basis=record["order_basis"], result_path=record["result_path"]))
            for index, slot in enumerate(selected[task], 1):
                task_rows.append(dict(method=method, task=task, normalized_position=index,
                    score=slot["score"], cumulative_best=max(r["score"] for r in selected[task][:index]),
                    processing=slot["processing"], original_record_count=len(observed),
                    source=slot["result_path"], source_category=slot["category"],
                    order_basis=slot["order_basis"], replaced_source=slot.get("replaced_source", "")))
        for position in range(1, 6):
            scores = [max(r["score"] for r in selected[t][:position]) for t in tasks]
            curves.append(dict(method=method, normalized_position=position, tasks=len(tasks),
                cumulative_full_count=sum(full(s) for s in scores),
                cumulative_full_rate=100 * sum(full(s) for s in scores) / len(tasks),
                mean_cumulative_best_partial=100 * sum(scores) / len(tasks)))
    expected_baseline=sum(full(r['baseline']) for r in audit['per_task'])
    expected_combined=sum(full(r['both']) for r in audit['per_task'])
    assert curves[4]["cumulative_full_count"] == expected_baseline
    assert curves[9]["cumulative_full_count"] == expected_combined
    write_csv(args.output / "NORMALIZED_CURVES.csv", curves)
    write_csv(args.output / "TASK_POSITION_AUDIT.csv", task_rows)
    write_csv(args.output / "OBSERVED_SCORE_RECORDS.csv", raw)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for method, color, short in zip(methods, ("#2878B5", "#23986F"),
                                    ("RSIAgent", "RSIAgent + Online-MAM (archived)")):
        points = [r for r in curves if r["method"] == method]
        xx = [r["normalized_position"] for r in points]
        yy = [r["cumulative_full_rate"] for r in points]
        ax.plot(xx, yy, "o-", color=color, lw=1.9, ms=5, label=short)
        for x, y in zip(xx, yy):
            ax.annotate(f"{y:.2f}%", (x, y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8, color=color)
    ax.set(xlabel="Normalized score position (k)", ylabel="Cumulative full-score rate (%)",
           title="Archived five-position comparison (82 tasks)", xticks=range(1, 6),
           xlim=(.7, 5.3), ylim=(0, 64), yticks=range(0, 61, 10))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.text(.5, .055, "Task maxima fill missing slots; later higher scores replace initial minima.",
             ha="center", fontsize=7, color="#555555")
    fig.text(.5, .018, "Archive reconstruction; positions do not represent measured recovery attempts or matched budgets.",
             ha="center", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, .10, 1, 1))
    normalized_stem = "Archive82_Normalized_Method_Comparison"
    save_figure(fig, args.output, normalized_stem)

    # A separate measured case page never moves later successes into early slots.
    cases = [extract(task, path) for task, path in CASES.items()]
    actual_curve = []
    for attempt in range(1, 6):
        full_count = sum(r["first_full_attempt"] is not None and
                         r["first_full_attempt"] <= attempt for r in cases)
        actual_curve.append(dict(evaluated_repair_attempt=attempt, selected_episodes=len(cases),
                                  cumulative_full_count=full_count,
                                  cumulative_full_rate=100 * full_count / len(cases)))
    assert [r["cumulative_full_count"] for r in actual_curve] == [6, 7, 8, 9, 9]
    write_csv(args.output / "MEASURED_NINE_EPISODE_CURVE.csv", actual_curve)
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    xx = list(range(1, 6))
    yy = [r["cumulative_full_rate"] for r in actual_curve]
    ax.plot(xx, yy, "o-", color="#23986F", lw=1.9, ms=5, label="Online-MAM: selected recovery episodes")
    for x, y, row in zip(xx, yy, actual_curve):
        ax.annotate(f"{row['cumulative_full_count']}/9 ({y:.2f}%)", (x, y), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set(xlabel="Evaluated repair attempts (k)", ylabel="Cumulative full-score rate (%)",
           title="Measured attempt counts in nine selected successful episodes", xticks=xx,
           xlim=(.65, 5.35), ylim=(0, 116), yticks=range(0, 101, 20))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.text(.5, .055, "After recorded success, carry that success forward; no future score is assigned to earlier attempts.",
             ha="center", fontsize=7, color="#555555")
    fig.text(.5, .018, "Selected successful episodes; earlier independent branches excluded. Not an overall 82-task estimate.",
             ha="center", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, .1, 1, 1))
    measured_stem = "OnlineMAM_Measured_Nine_Episode_Attempts"
    save_figure(fig, args.output, measured_stem)

    metadata = dict(source=str(source), source_sha256=sha256(source.read_bytes()).hexdigest(),
        raw_records_used=len(records), excluded=excluded, normalized_curves=curves,
        recorded_case_curve=actual_curve, recorded_cases=cases,
        model_calls=0, actor_calls=0, evaluator_calls=0,
        measure="Normalized cumulative-best score positions, not attempts.",
        ordering="Last run-directory date and repeat index; fallback file mtime. Approximate archived run ordering only.",
        comparison="Combined archive includes baseline runs plus historical recovery variants; not a matched-budget Online-MAM experiment.",
        current_snapshot_baseline_full=expected_baseline, current_snapshot_combined_full=expected_combined,
        original_older_figure_counts=[22, 25, 27, 29, 29],
        original_older_task_matrix_available=True,
        original_table_recovery="runtime_runs/baseline_29_vs_31_reconciliation_20261105/ORIGINAL_82_TASK_SCORE_MATRIX.csv",
        aggregation_difference="Older figure counts columns separately: fifth-column full tasks=29; its recovered table has 31 with any full score. T018/T030 explain that difference. Actual-intervention classification separately moves T044 (MAM calls=0) into the baseline, making 32.",
        source_exceptions="Current 44-task maximum includes T003 alternative visual regrade and T082 extra-user-request continuation; retains prior audit scope.",
        missing_true_82_attempt_matrix=True)
    (args.output / "AUDIT.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    lines = ["82题按旧补齐规则重新统计（当前位置，不是实际恢复次数）", "",
        "不足5项：用已观测最高分补齐；超过5项：后续更高分替换前5项中的最低分。",
        "每个位置统计截至该位置的累计最高分是否满分。",
        "RSIAgent采用归档中基线记录；加入Online-MAM采用相同记录加已有恢复记录。",
        f"当前归档中两者累计满分数为{expected_baseline}与{expected_combined}。旧图第5列单列满分数为29；旧表五列累计为31。按实际干预归属另将未调用MAM的T044计入原系统。", "",
        "| 位置 | RSIAgent满分 | 比例 | 加入Online-MAM满分 | 比例 |",
        "|---|---:|---:|---:|---:|"]
    for b, m in zip(curves[:5], curves[5:]):
        lines.append(f"| {b['normalized_position']} | {b['cumulative_full_count']}/82 | {b['cumulative_full_rate']:.2f}% | {m['cumulative_full_count']}/82 | {m['cumulative_full_rate']:.2f}% |")
    lines += ["", "真实尝试次数另附9段可追溯成功恢复案例：第1—5次累计满分6、7、8、9、9题。",
        "这9段是已选定的成功片段，不代表82题总体；完整82题的真实恢复次数矩阵仍缺失。",
        "位置图的排序按运行目录时间推定，未命名时间使用文件修改时间；完整推定与补位来源保存在CSV。",
        "归档含不同版本、配置、独立运行及续跑；不可据此声称同预算恢复速度提升。",
        "44题汇总沿用原审计范围，包含T003换视觉模型复评及T082追加用户请求后的续跑。"]
    (args.output / "REPORT_中文.txt").write_text("\n".join(lines) + "\n")
    if shutil.which("pdfunite"):
        subprocess.run(["pdfunite", str(args.output / (normalized_stem + ".pdf")),
                        str(args.output / (measured_stem + ".pdf")),
                        str(args.output / "Archive82_And_Measured_Recovery_Attempts.pdf")], check=True)
    if not args.publish:
        print("\n".join(lines))
        return
    for stem in (normalized_stem, measured_stem):
        for extension in ("pdf", "svg", "png"):
            target = DATA / f"{stem}.{extension}"
            if target.exists():
                shutil.copy2(target, args.output / ("before_update_" + target.name))
            shutil.copy2(args.output / target.name, target)
    combined = args.output / "Archive82_And_Measured_Recovery_Attempts.pdf"
    if combined.exists():
        target = DATA / combined.name
        if target.exists():
            shutil.copy2(target, args.output / ("before_update_" + target.name))
        shutil.copy2(combined, target)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
