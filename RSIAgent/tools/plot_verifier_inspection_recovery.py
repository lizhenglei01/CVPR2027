"""Plot frozen Verifier / outcome audit with witnessed recovery attribution.

Read-only audit of existing files: no model, Actor, GUI, or evaluator calls.
Run from any directory; outputs and supporting evidence are independently scoped.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
VERIFIER = ROOT / "runtime_runs/verifier_outcome_gap_82_20261105_final"
COMPONENT = ROOT / "runtime_runs/archival_component_metrics_actual_interventions_20261105/AUDIT.json"
ATTRIBUTION = ROOT / "runtime_runs/full_success_intervention_attribution_20261105/AUDIT.json"
STEM = "Appendix_Verifier_Inspection_Recovery"
GROUPS = ["PASS", "FAIL", "UNVERIFIED", "MISSING"]
COLORS = dict(full="#AFC5DD", nonfull="#C7B4D4", hierarchical="#A8C9BA",
              expert="#E5B8A6", no_full="#E5E2E9")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def full(value):
    return abs(float(value) - 1.0) <= 1e-12


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def assemble():
    audit = read(VERIFIER / "AUDIT.json")
    component = read(COMPONENT)
    attribution = read(ATTRIBUTION)
    assert audit["source_sha256"] == sha(COMPONENT)
    rows = audit["tasks"]
    assert len(rows) == len({r["task"] for r in rows}) == 82
    components = {r["task"]: r for r in component["per_task"]}
    classified = {r["result_path"]: r for r in component["classified_records"]}
    joined = []
    raw_verified = []
    for row in rows:
        r = dict(row)
        c = components[r["task"]]
        assert r["baseline_result"] == c["baseline_path"]
        assert abs(r["baseline_score"] - c["baseline"]) < 1e-12
        assert abs(r["historical_best_score"] - c["both"]) < 1e-12
        assert r["baseline_full"] == full(c["baseline"])
        assert sha(r["baseline_result"]) == r["baseline_result_sha256"]
        raw_verified.append(dict(path=r["baseline_result"], sha256=r["baseline_result_sha256"], role="baseline_result"))
        if r["verifier_record"]:
            assert sha(r["verifier_record"]) == r["verifier_record_sha256"]
            raw = str(read(Path(r["verifier_record"]))["verdict"]).strip().lower()
            assert {"pass": "PASS", "wrong": "FAIL", "fail": "FAIL", "unverified": "UNVERIFIED"}[raw] == r["verdict_group"]
            raw_verified.append(dict(path=r["verifier_record"], sha256=r["verifier_record_sha256"], role="primary_verifier"))
        else:
            assert r["verdict_group"] == "MISSING"
        h_full = not r["baseline_full"] and c["hierarchical_tested"] and full(c["hierarchical"])
        e_full = not r["baseline_full"] and c["expert_tested"] and full(c["expert_guided"])
        assert not (h_full and e_full), "Overlapping route recoveries require a separate category."
        category = "BASELINE_FULL" if r["baseline_full"] else (
            "HIERARCHICAL_FULL" if h_full else "EXPERT_MIXED_FULL" if e_full else "NO_FULL_RECOVERY_RECORDED")
        r.update(recovery_category=category, hierarchical_tested=c["hierarchical_tested"],
                 expert_tested=c["expert_tested"], hierarchical_score=c["hierarchical"],
                 expert_mixed_score=c["expert_guided"], expert_winning_category=c["expert_winning_category"],
                 hierarchical_best_path=c["hierarchical_best_path"], expert_best_path=c["expert_best_path"],
                 raw_state_identity_proved=False)
        if h_full or e_full:
            winning_path = c["hierarchical_best_path"] if h_full else c["expert_best_path"]
            witness = classified[winning_path]
            assert sha(winning_path) == witness["result_sha256"]
            assert full(witness["score"])
            assert witness["category"] == ("HIERARCHICAL_INSPECTION" if h_full else c["expert_winning_category"])
            r.update(recovery_result=winning_path, recovery_result_sha256=witness["result_sha256"],
                     recovery_classification=witness["category"], recovery_witness=witness["witness"])
            raw_verified.append(dict(path=winning_path, sha256=witness["result_sha256"], role="full_recovery_result"))
        joined.append(r)
    stats = []
    for group in GROUPS:
        subset = [r for r in joined if r["verdict_group"] == group]
        incomplete = [r for r in subset if not r["baseline_full"]]
        buckets = {name: [r["task"] for r in incomplete if r["recovery_category"] == name]
                   for name in ["HIERARCHICAL_FULL", "EXPERT_MIXED_FULL", "NO_FULL_RECOVERY_RECORDED"]}
        stats.append(dict(verifier_group=group, tasks=len(subset), baseline_full=sum(r["baseline_full"] for r in subset),
                          baseline_nonfull=len(incomplete), hierarchical_full=len(buckets["HIERARCHICAL_FULL"]),
                          expert_mixed_full=len(buckets["EXPERT_MIXED_FULL"]),
                          no_full_recovery_recorded=len(buckets["NO_FULL_RECOVERY_RECORDED"]),
                          nonfull_with_recovery_archive=sum(r["has_recovery_archive"] for r in incomplete),
                          later_actor_tasks=[r["task"] for r in subset if r["subsequent_program_count"]],
                          **{name.lower()+"_tasks": ids for name, ids in buckets.items()}))
    assert [(g["tasks"], g["baseline_full"], g["baseline_nonfull"]) for g in stats] == [(58,26,32),(9,2,7),(6,2,4),(9,2,7)]
    assert [(g["hierarchical_full"],g["expert_mixed_full"],g["no_full_recovery_recorded"]) for g in stats] == [(2,6,24),(0,1,6),(0,1,3),(0,2,5)]
    assert {r["task"] for r in joined if r["recovery_category"] == "HIERARCHICAL_FULL"} == set(attribution["hierarchical_recovery"]["tasks"]) == {"T004","T008"}
    assert {r["task"] for r in joined if r["recovery_category"] == "EXPERT_MIXED_FULL"} == set(attribution["expert_or_memory_skill_recovery"]["tasks"])
    assert sum(r["subsequent_program_count"] > 0 for r in joined) == 5
    return joined, stats, raw_verified


def draw(out, rows, stats):
    plt.rcParams.update({"font.family":"serif", "font.serif":["Liberation Serif", "DejaVu Serif"],
                         "font.size":10, "axes.labelsize":10, "axes.linewidth":.7,
                         "pdf.fonttype":42, "svg.fonttype":"none"})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6), gridspec_kw={"width_ratios":[1,1.08]})
    fig.subplots_adjust(left=.065, right=.985, top=.73, bottom=.285, wspace=.30)
    fig.text(.525, .947, "Verifier Records, Artifact Scores, and Archived Recovery", ha="center", fontsize=17, fontweight="bold")
    fig.text(.525, .897, "82 frozen baseline archives  |  50 non-full baselines  |  12 recorded full recoveries", ha="center", fontsize=10.5, color="#675F59")
    a, b = axes
    x = np.arange(4)
    full_counts = np.array([s["baseline_full"] for s in stats])
    nonfull = np.array([s["baseline_nonfull"] for s in stats])
    a.bar(x, full_counts, width=.56, color=COLORS["full"], edgecolor="white", linewidth=.7)
    a.bar(x, nonfull, bottom=full_counts, width=.56, color=COLORS["nonfull"], edgecolor="white", linewidth=.7)
    for xx, s in zip(x, stats):
        total_label = f'n = {s["tasks"]}'
        if s["baseline_full"] >= 5:
            a.text(xx, s["baseline_full"]/2, str(s["baseline_full"]), ha="center", va="center", fontsize=10)
        else:
            total_label += f'\nfull = {s["baseline_full"]}'
        a.text(xx, s["baseline_full"]+s["baseline_nonfull"]/2, str(s["baseline_nonfull"]), ha="center", va="center", fontsize=10)
        a.text(xx, s["tasks"]+1, total_label, ha="center", va="bottom", fontsize=9, fontweight="bold")
    a.set(xticks=x, xticklabels=GROUPS, ylabel="Number of tasks", ylim=(0,65), yticks=[0,15,30,45,60])
    a.set_title("(a) Last recorded verdict vs. baseline score", loc="left", fontsize=11, fontweight="bold", pad=14)
    a.legend(handles=[Patch(facecolor=COLORS["full"],label="Score = 1"), Patch(facecolor=COLORS["nonfull"],label="Score < 1")],
             loc="lower left", bbox_to_anchor=(-.02,1.15), ncol=2, frameon=False, fontsize=9, handlelength=1.2)
    left = np.zeros(4)
    for key,color in [("hierarchical_full",COLORS["hierarchical"]),("expert_mixed_full",COLORS["expert"]),("no_full_recovery_recorded",COLORS["no_full"])]:
        counts = np.array([s[key] for s in stats])
        widths = 100*counts/nonfull
        b.barh(x, widths, left=left, height=.55, color=color, edgecolor="white", linewidth=.8)
        for yy, count, width, start in zip(x,counts,widths,left):
            if count: b.text(start+width/2, yy, str(count), ha="center", va="center", fontsize=10, fontweight="bold" if key=="hierarchical_full" else "normal")
        left += widths
    b.set(yticks=x, yticklabels=[f'{s["verifier_group"]}\n(n = {s["baseline_nonfull"]})' for s in stats],
          xlim=(0,100), xticks=[0,25,50,75,100], xticklabels=["0","25","50","75","100"],
          xlabel="Share of non-full baselines (%)", ylim=(-.6,3.6))
    b.invert_yaxis()
    b.set_title("(b) Recorded recovery within non-full baselines", loc="left", fontsize=11, fontweight="bold", pad=14)
    b.legend(handles=[Patch(facecolor=COLORS["hierarchical"],label="Hierarchical full recovery"),
                      Patch(facecolor=COLORS["expert"],label="Expert full recovery (historical mixed)"),
                      Patch(facecolor=COLORS["no_full"],label="No full recovery recorded")],
             loc="lower left", bbox_to_anchor=(-.02,1.12), frameon=False, fontsize=8.5, handlelength=1.2, labelspacing=.3)
    fig.text(.525, .205, "Hierarchical full recovery: T004 and T008 (both PASS).  |  Expert historical mixed full recovery: 10 tasks.",
             ha="center", fontsize=9, color="#514B46")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.set_axisbelow(True)
    a.grid(axis="y", color="#EAE6E3", linewidth=.5)
    b.grid(axis="x", color="#EAE6E3", linewidth=.5)
    fig.text(.525,.128,"Bar labels give task counts. UNVERIFIED and MISSING remain separate; no verdict is inferred from scores.",ha="center",fontsize=8,color="#6B635D")
    fig.text(.525,.087,"Five archives contain Actor programs after the last verdict; score disagreement alone does not prove a Verifier error.",ha="center",fontsize=8,color="#6B635D")
    fig.text(.525,.046,"Historical best results have unequal coverage and budgets. No full recovery recorded includes untested tasks; T082 includes an extra user request.",ha="center",fontsize=8,color="#6B635D")
    for ext in ["pdf","svg","png"]:
        path = out / f"{STEM}.{ext}"
        fig.savefig(path, dpi=450)
        shutil.copy2(path, DATA / path.name)
    fig.savefig(out / "data/verifier_inspection/PREVIEW.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA/"OnlineMAM_Recovery_Analysis_Figures")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    support = out / "data/verifier_inspection"
    support.mkdir(parents=True, exist_ok=True)
    rows, stats, raw_verified = assemble()
    write_csv(support/"ALL_82_VERIFIER_INSPECTION_RECOVERY.csv", rows)
    write_csv(support/"GROUP_STATISTICS.csv", stats)
    sources = [VERIFIER/"AUDIT.json", VERIFIER/"ALL_82_VERIFIER_AND_SCORES.csv",
               VERIFIER/"GROUP_STATISTICS.csv", VERIFIER/"REPORT_中文.txt", COMPONENT, ATTRIBUTION,
               Path(__file__).resolve()]
    manifest = [dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size) for p in sources]
    write_csv(support/"SOURCE_HASHES.csv", manifest)
    write_csv(support/"RAW_FILES_VERIFIED.csv", raw_verified)
    audit = dict(figure=STEM, selection="Existing frozen 82-task audit, unchanged selected baseline run per task.",
                 sources=manifest, groups=stats, full_score_tolerance=1e-12,
                 raw_verified_file_references=len(raw_verified), baseline_full=32, historical_full=44,
                 hierarchical_full=2, expert_historical_mixed_full=10, no_full_recovery_recorded=38,
                 verdict_inferred_from_score=False, cross_run_missing_filled=False,
                 model_calls=0, actor_calls=0, gui_calls=0, evaluator_calls=0,
                 assertions_passed=True,
                 limitations=["PASS / low score is a record discrepancy, not a verified false positive.",
                              "No later Actor program does not prove semantic state identity.",
                              "Later Actor programs: T059, T069, T093, T098, T108.",
                              "Expert recovery mixes attribution, four/five experts, Memory, and Skill variants.",
                              "Untested and tested-but-not-full tasks share the no-full-recovery-recorded bucket.",
                              "Historical maxima are not a matched-budget causal comparison.",
                              "T082 recovery includes an extra user request; T035 includes artifact reconstruction; T003 alternative regrade is inherited."])
    (support/"AUDIT.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    en = """Appendix figure. Verifier records, artifact scores, and archived recovery.
(a) The last valid primary verify2 verdict in each frozen baseline run is paired with that run's archived score. PASS: 26 full / 32 non-full (58 total); FAIL: 2 / 7 (9); UNVERIFIED: 2 / 4 (6); MISSING: 2 / 7 (9). Raw wrong maps to FAIL; no score-based verdict inference or cross-run filling is used.
(b) Among the 50 non-full baselines, mutually exclusive recorded outcomes are Hierarchical full recovery / Expert historical mixed full recovery / no full recovery recorded: PASS 2 / 6 / 24; FAIL 0 / 1 / 6; UNVERIFIED 0 / 1 / 3; MISSING 0 / 2 / 5. Bar widths are percentages within each non-full group; labels are task counts. The two Hierarchical cases are T004 and T008, both with original PASS records and a witnessed Actor continuation to full score. These are the only archived Hierarchical recovery cases; this does not establish that all PASS/non-full cases are Verifier false positives.
The Expert category comprises 10 full recoveries from historical mixed attribution, expert, Memory, and Skill implementations; it is not a literal four-expert-only arm. The combined historical full-score count is 44 = 32 baseline + 2 Hierarchical + 10 Expert. No full recovery recorded (38) includes untested tasks and attempted tasks without a full result; it does not mean that recovery failed on 38 controlled trials. Only 16 non-full tasks have an archived recovery branch, including four without full recovery.
State and design limitations: T059, T069, T093, T098, and T108 have Actor programs after the last verdict, so verdict and final artifact can refer to different states; absence of a later program also does not prove identical semantic state. The nine missing verdicts remain missing. Task-wise historical maxima differ in coverage, budgets, models, and versions, and do not estimate a controlled causal effect. T082 includes an extra user request; T035 includes artifact reconstruction; the inherited T003 alternative visual regrade is unchanged. Existing source and raw-result hashes are checked; no model, Actor, GUI, or evaluator is rerun.
"""
    zh = """附录图：Verifier记录、成品得分与已有恢复记录。
(a) 固定原82题审计选择的基线运行，将同一运行最后一条有效主Verifier verify2记录与该运行的已有得分对照。PASS：满分26/未满分32，共58；FAIL：2/7，共9；UNVERIFIED：2/4，共6；MISSING：2/7，共9。原始wrong按系统语义映射为FAIL；不从得分反推结论，不借用其他运行填补缺失。
(b) 在50题未满分基线内，互斥地统计“Hierarchical局部修复后满分 / Expert历史混合实现恢复后满分 / 未记录到满分恢复”。PASS为2/6/24；FAIL为0/1/6；UNVERIFIED为0/1/3；MISSING为0/2/5。条宽表示本组未满分任务中的比例，条内数字为任务数。Hierarchical两题为T004与T008：原记录均为PASS，且有归档Actor续作与满分结果。这只是现存的两个Hierarchical成功案例，不能据此把其他PASS低分题都称为已确认Verifier误判。
Expert的10题满分恢复来自历史混合实现，包括归因、不同专家配置、Memory与Skill，不是字面意义的“四专家组”。历史逐题最高分的44题满分=基线32+Hierarchical 2+Expert 10。“未记录到满分恢复”的38题同时包含未尝试分支及尝试但未满分，不能读成38次受控修复失败；50题中仅16题有已有恢复分支，其中4题未恢复满分。
时间与设计限制：T059、T069、T093、T098、T108共5题在最后一条Verifier结论后仍有Actor程序，结论与成品可能对应不同状态；无后续程序也不独立证明语义状态相同。9题缺失保持缺失。历史最优结果的覆盖、预算、模型与版本不同，不构成同预算因果消融。T082含额外用户请求，T035含成品重建；沿用的T003替代视觉重评分未更改。核对源文件及已有原始结果hash，不重跑模型、Actor、GUI或grader。
"""
    (support/"CAPTION_EN.txt").write_text(en,encoding="utf-8")
    (support/"CAPTION_中文.txt").write_text(zh,encoding="utf-8")
    draw(out,rows,stats)
    print(json.dumps(dict(figure=str(out/f"{STEM}.pdf"),support=str(support),counts=stats),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
