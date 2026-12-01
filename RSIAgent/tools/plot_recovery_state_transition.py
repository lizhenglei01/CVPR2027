#!/usr/bin/env python3
"""Plot the 82-task historical-best recovery transition, without new evaluation.

Only AUDIT.json's per_task field supplies measurements. Re-run this script to
recreate the figure, per-task data, transition table, gain accounting and audit.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch, Rectangle, PathPatch, Patch
from matplotlib.path import Path as MplPath
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runtime_runs/archival_component_metrics_actual_interventions_20261105/AUDIT.json"
OUTPUT = ROOT.parent / "OnlineMAM_Recovery_Analysis_Figures"
NAME = "Figure5_Recovery_State_Transition"
TOLERANCE = 1e-12
STATES = ["Zero", "Partial", "Full"]


def state(score):
    if abs(score - 1) <= TOLERANCE:
        return "Full"
    if abs(score) <= TOLERANCE:
        return "Zero"
    return "Partial"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(records):
    assert len(records) == 82 and len({r['task'] for r in records}) == 82
    counts = np.zeros((3, 3), dtype=int)  # after rows, before columns
    tasks = []
    for row in records:
        before, after = float(row["baseline"]), float(row["both"])
        assert all(math.isfinite(float(row[k])) and -TOLERANCE <= row[k] <= 1 + TOLERANCE
                   for k in ["baseline", "expert_guided", "hierarchical", "both"])
        assert abs(after - max(before, row['expert_guided'], row['hierarchical'])) <= TOLERANCE
        assert after >= before - TOLERANCE
        for branch, tested_key in [("expert_guided", "expert_tested"), ("hierarchical", "hierarchical_tested")]:
            if not row[tested_key]:
                assert abs(row[branch] - before) <= TOLERANCE
        start, end = state(before), state(after)
        counts[STATES.index(end), STATES.index(start)] += 1
        gain = after - before
        group = ("full_recovery" if start != "Full" and end == "Full"
                 else "partial_only_gain" if end != "Full" and gain > TOLERANCE
                 else "unchanged")
        tasks.append(dict(row, before_state=start, after_state=end, score_gain=gain,
                          gain_contribution_pp=100 * gain / len(records), gain_group=group))
    assert counts.sum() == 82
    assert not any(counts[after, before] for after in range(3) for before in range(3) if after < before)
    t084 = next(t for t in tasks if t['task'] == 'T084')
    assert t084['before_state'] == t084['after_state'] == 'Partial'
    total_gain = math.fsum(t['score_gain'] for t in tasks)
    groups = {}
    for key in ['full_recovery', 'partial_only_gain']:
        members = [t for t in tasks if t['gain_group'] == key]
        gain = math.fsum(t['score_gain'] for t in members)
        groups[key] = dict(tasks=len(members), task_ids=[t['task'] for t in members],
                           score_gain_sum=gain, mean_gain_pp=100 * gain / len(tasks),
                           fraction_of_total_gain=gain / total_gain)
    assert abs(sum(g['score_gain_sum'] for g in groups.values()) - total_gain) <= TOLERANCE
    summary = dict(tasks=len(tasks), baseline_mean_percent=100 * math.fsum(t['baseline'] for t in tasks) / len(tasks),
                   historical_best_mean_percent=100 * math.fsum(t['both'] for t in tasks) / len(tasks),
                   total_score_gain=total_gain, mean_gain_pp=100 * total_gain / len(tasks),
                   improved_tasks=sum(t['score_gain'] > TOLERANCE for t in tasks),
                   unchanged_tasks=sum(abs(t['score_gain']) <= TOLERANCE for t in tasks),
                   decreased_tasks=sum(t['score_gain'] < -TOLERANCE for t in tasks),
                   baseline_states=dict(zip(STATES, map(int, counts.sum(axis=0)))),
                   historical_best_states=dict(zip(STATES, map(int, counts.sum(axis=1)))),
                   gain_groups=groups)
    transitions = [dict(before_state=before, after_state=after,
                        count=int(counts[j, i]), before_state_count=int(counts[:, i].sum()),
                        column_percent=100 * counts[j, i] / counts[:, i].sum(),
                        task_ids=';'.join(t['task'] for t in tasks
                                          if t['before_state'] == before and t['after_state'] == after))
                   for i, before in enumerate(STATES) for j, after in enumerate(STATES)]
    assert all(abs(sum(t['column_percent'] for t in transitions if t['before_state'] == s) - 100) <= TOLERANCE
               for s in STATES)
    return tasks, transitions, counts, summary


def draw_heatmap(counts, summary):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.labelsize': 11, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    ink, muted = '#263841', '#64737B'
    cmap = LinearSegmentedColormap.from_list('pastel_teal', ['#F5F8F8', '#DBECEB', '#B8D7D6', '#96BFBE'])
    norm = Normalize(0, 100)
    fig = plt.figure(figsize=(8.2, 7.25), facecolor='white')
    fig.text(.5, .965, 'Historical Best Recovery', ha='center', va='top',
             color=ink, fontsize=19, fontweight='bold')
    fig.text(.5, .900, f"Recovery state transitions across {summary['tasks']} archived tasks", ha='center',
             color=muted, fontsize=11)
    ax = fig.add_axes([.205, .365, .69, .44])
    pct = counts / counts.sum(axis=0)[None, :] * 100
    # Rectangles keep every cell vector-native in PDF and SVG exports.
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(2.5, -.5)
    for i in range(3):
        for j in range(3):
            y = 2 - j
            count = counts[j, i]
            ax.add_patch(Rectangle((i - .5, y - .5), 1, 1,
                                   facecolor=cmap(norm(pct[j, i])), edgecolor='none'))
            ax.text(i, y - .105, str(count), ha='center', va='center', color=ink,
                    fontsize=25, fontweight='bold' if count else 'normal', alpha=1 if count else .42)
            ax.text(i, y + .205, f'{pct[j, i]:.1f}%', ha='center', va='center',
                    fontsize=11, color=muted if count else '#AAB2B6')
            # Upper transition cells denote observed historical improvements.
            if j > i and count:
                ax.add_patch(Rectangle((i - .48, y - .48), .96, .96, fill=False,
                                       edgecolor='#4A8682', linewidth=1.5))
    ax.set_xticks(range(3), [f'{s}\n(n = {counts[:, i].sum()})' for i, s in enumerate(STATES)])
    ax.set_yticks(range(3), [f'{s}  (n = {counts[j, :].sum()})' for j, s in reversed(list(enumerate(STATES)))])
    ax.tick_params(axis='both', length=0, pad=9, labelcolor=ink)
    ax.set_xlabel('Before: baseline', labelpad=11, color=ink, fontweight='bold')
    ax.set_ylabel('After: task-wise best', labelpad=12, color=ink, fontweight='bold')
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=4)
    ax.tick_params(which='minor', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.55, .845, 'Cell labels: task count / % of baseline-state column', ha='center',
             fontsize=9, color=muted)

    cards = [(.075, .27, '#EEF3F9', 'Overall mean gain', f"+{summary['mean_gain_pp']:.2f} pp",
              f"{summary['baseline_mean_percent']:.2f}% → {summary['historical_best_mean_percent']:.2f}%"),
             (.37, .27, '#EDF4F1', f"Full recovery · {summary['gain_groups']['full_recovery']['tasks']} tasks",
              f"+{summary['gain_groups']['full_recovery']['mean_gain_pp']:.2f} pp",
              f"{summary['gain_groups']['full_recovery']['fraction_of_total_gain'] * 100:.1f}% of total gain"),
             (.665, .27, '#F5F0F7', f"Partial-only gain · {summary['gain_groups']['partial_only_gain']['tasks']} tasks",
              f"+{summary['gain_groups']['partial_only_gain']['mean_gain_pp']:.2f} pp",
              f"{summary['gain_groups']['partial_only_gain']['fraction_of_total_gain'] * 100:.1f}% of total gain")]
    for x, width, color, title, value, detail in cards:
        fig.add_artist(FancyBboxPatch((x, .116), width, .126, transform=fig.transFigure,
                                      boxstyle='round,pad=0.009,rounding_size=0.01',
                                      facecolor=color, linewidth=0))
        fig.text(x + width / 2, .218, title, ha='center', va='center', fontsize=9, color=muted)
        fig.text(x + width / 2, .177, value, ha='center', va='center', fontsize=17,
                 color=ink, fontweight='bold')
        fig.text(x + width / 2, .137, detail, ha='center', va='center', fontsize=8.7, color=muted)
    fig.text(.5, .074, 'Historical task-wise maxima; heterogeneous attempts and incomplete intervention coverage.',
             ha='center', fontsize=8.1, color=muted)
    fig.text(.5, .049, 'Baseline carry-forward for untested branches. This is not a single-run trajectory.',
             ha='center', fontsize=8.1, color=muted)
    return fig


def draw(counts, summary):
    """Explicit before-to-after flows; width is proportional to task count."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    ink, muted = '#293B43', '#697780'
    fig = plt.figure(figsize=(12, 7.6), facecolor='white')
    fig.text(.5, .953, 'How Tasks Move from Failure to Full Success',
             ha='center', fontsize=19, weight='bold', color=ink)
    fig.text(.5, .909, '82 archived tasks  ·  Baseline state → historical best recovery state',
             ha='center', fontsize=10.5, color=muted)
    ax = fig.add_axes([.035, .255, .93, .57])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.axis('off')
    ax.text(.225, 1.045, 'BEFORE', ha='center', weight='bold', fontsize=11, color=muted)
    ax.text(.775, 1.045, 'AFTER', ha='center', weight='bold', fontsize=11, color=muted)
    scale, gap = .009, .075
    ordered = ['Full', 'Partial', 'Zero']
    before = summary['baseline_states']
    after = summary['historical_best_states']

    def intervals(totals):
        cursor, positions = .96, {}
        for name in ordered:
            positions[name] = (cursor - totals[name] * scale, cursor)
            cursor = positions[name][0] - gap
        return positions

    left, right = intervals(before), intervals(after)
    lcursor = {s: left[s][1] for s in ordered}
    rcursor = {s: right[s][1] for s in ordered}
    flows = []
    for start, end, color in [
        ('Full', 'Full', '#B7CBE0'),
        ('Partial', 'Full', '#9FC5B2'),
        ('Zero', 'Full', '#DDAA99'),
        ('Partial', 'Partial', '#E1E5E8'),
        ('Zero', 'Partial', '#DDC289'),
        ('Zero', 'Zero', '#E1E5E8'),
    ]:
        value = int(counts[STATES.index(end), STATES.index(start)])
        assert value > 0
        top_left, top_right = lcursor[start], rcursor[end]
        bottom_left = top_left - value * scale
        bottom_right = top_right - value * scale
        flows.append(dict(start=start, end=end, count=value, color=color,
                          left=(bottom_left, top_left), right=(bottom_right, top_right)))
        lcursor[start], rcursor[end] = bottom_left, bottom_right
    assert all(abs(lcursor[s] - left[s][0]) < 1e-12 for s in ordered)
    assert all(abs(rcursor[s] - right[s][0]) < 1e-12 for s in ordered)

    def ribbon(flow):
        lb, lt = flow['left']; rb, rt = flow['right']
        vertices = [(.235, lt), (.44, lt), (.56, rt), (.765, rt),
                    (.765, rb), (.56, rb), (.44, lb), (.235, lb), (.235, lt)]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                 MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
        changed = flow['start'] != flow['end']
        ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=flow['color'],
                               edgecolor='white', linewidth=.8,
                               alpha=.98 if changed else .78, zorder=3 if changed else 1))
    # Draw retained states first so the small improvement paths remain visible.
    for flow in sorted(flows, key=lambda f: f['start'] != f['end']):
        ribbon(flow)
    node_colors = {'Full': '#7F9FBD', 'Partial': '#B6BEC5', 'Zero': '#C8CFD4'}
    labels = {'Full': ('Full success', 'score = 1'), 'Partial': ('Partial completion', '0 < score < 1'),
              'Zero': ('Zero score', 'score = 0')}
    for positions, xx, totals, side in [(left, .217, before, 'left'), (right, .765, after, 'right')]:
        for name in ordered:
            bottom, top = positions[name]
            ax.add_patch(Rectangle((xx, bottom), .018, top - bottom, facecolor=node_colors[name], zorder=5))
            y = (top + bottom) / 2
            tx = .198 if side == 'left' else .802
            ha = 'right' if side == 'left' else 'left'
            ax.text(tx, y + .027, labels[name][0], ha=ha, va='center', fontsize=11,
                    color=ink, weight='bold')
            ax.text(tx, y - .027, f'{totals[name]} tasks  ·  {labels[name][1]}',
                    ha=ha, va='center', fontsize=9, color=muted)

    def label(x, y, headline, detail='', color=ink):
        text = headline + ('\n' + detail if detail else '')
        ax.text(x, y, text, ha='center', va='center', fontsize=10.3, color=color,
                linespacing=1.45, weight='bold', zorder=8,
                bbox=dict(boxstyle='round,pad=.37', facecolor='white', edgecolor='none', alpha=.95))

    label(.50, .817, '32 remain fully successful')
    label(.50, .590, '10 partial → full', color='#3B7359')
    label(.67, .494, '2 zero → full', color='#A46C54')
    label(.39, .435, '31 remain partial', 'includes 1 task with a higher score')
    label(.50, .174, '1 zero → partial', color='#967232')
    label(.50, .095, '6 remain at zero')
    handles = [Patch(facecolor='#B7CBE0', label='Already full'),
               Patch(facecolor='#9FC5B2', label='Partial → full'),
               Patch(facecolor='#DDAA99', label='Zero → full'),
               Patch(facecolor='#DDC289', label='Zero → partial'),
               Patch(facecolor='#E1E5E8', label='Retained non-full state')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.5, .862), ncol=5,
               frameon=False, fontsize=8.8, handlelength=1.4, columnspacing=1.8)
    cards = [(.058, .277, '#EAF3EF', '12 NEW FULL SUCCESSES', '2 from zero + 10 from partial'),
             (.362, .277, '#FAF3E4', '2 PARTIAL-ONLY IMPROVEMENTS', '1 zero → partial + 1 within partial'),
             (.666, .277, '#EDF2F8', 'FULL SUCCESS: 32 → 44', '39.02% → 53.66% of 82 tasks')]
    for x, width, color, title, detail in cards:
        fig.add_artist(FancyBboxPatch((x, .125), width, .103, transform=fig.transFigure,
                                      boxstyle='round,pad=.008,rounding_size=.012',
                                      facecolor=color, linewidth=0))
        fig.text(x + width / 2, .193, title, ha='center', fontsize=10.7, weight='bold', color=ink)
        fig.text(x + width / 2, .151, detail, ha='center', fontsize=9.2, color=muted)
    fig.text(.5, .079, 'Flow widths represent task counts. Remaining in the partial category does not mean the score stayed unchanged.',
             ha='center', fontsize=8.2, color=muted)
    fig.text(.5, .048, 'Historical task-wise best; baseline retained for untested branches. This is not a single-run recovery trajectory.',
             ha='center', fontsize=8.2, color=muted)
    return fig


def captions(s):
    full, partial = s['gain_groups']['full_recovery'], s['gain_groups']['partial_only_gain']
    zh = f'''图5｜历史最佳恢复状态转移。基于固定82题的档案记录，对比 baseline 与 both（逐题取 baseline、expert_guided、hierarchical 的最大值）。横轴为恢复前状态，纵轴为历史逐题最佳状态；每格标注题数及占对应 baseline 状态列的百分比，列百分比之和为100%。baseline 的零分/部分得分/满分为9/41/32题，历史最佳为6/32/44题：零分→满分2题、零分→部分得分1题、部分得分→满分10题；其余保持原状态。状态不变不代表分数未提升：partial→partial 中另有1题提升。均分从{s['baseline_mean_percent']:.8f}%提高至{s['historical_best_mean_percent']:.8f}%，增加{s['mean_gain_pp']:.8f}个百分点。其中12题达到满分贡献{full['mean_gain_pp']:.8f}个百分点（总增益的{100*full['fraction_of_total_gain']:.5f}%）；2题最终仍未满分的提升贡献{partial['mean_gain_pp']:.8f}个百分点（{100*partial['fraction_of_total_gain']:.5f}%）。两类贡献以全部82题为分母，合计为总体均分增益。

满分判定为 abs(score−1)≤1e−12，零分判定为 abs(score)≤1e−12，其余归为部分得分。T084=0.9999898000000003，明确归为部分得分。未测试的干预分支沿用 baseline，不能解读为恢复失败。图中没有退分源于保留 baseline 的历史逐题最大值定义，不能据此保证干预或单次运行不退分。本图是不同预算、模型与开发版本的历史最佳描述性汇总，不是单次运行轨迹，也不是严格控制消融。没有重新运行 Actor 或评分器。全部计算仅使用源 AUDIT.json 的 per_task 字段；来源文件路径和 SHA-256 见本目录 AUDIT.json。
'''
    en = f'''Figure 5 | Historical best recovery state transitions. For a fixed set of 82 archived tasks, baseline scores are compared with both, the task-wise maximum of baseline, expert_guided and hierarchical. Columns denote baseline states and rows denote historical-best states. Each cell gives its task count and percentage within its baseline-state column; percentages sum to 100% per column. Baseline zero/partial/full counts are 9/41/32, compared with 6/32/44 after historical-best selection. Two tasks move from zero to full, one from zero to partial, and ten from partial to full. State retention does not imply score retention: one partial-to-partial task also improves. The mean increases from {s['baseline_mean_percent']:.8f}% to {s['historical_best_mean_percent']:.8f}%, a gain of {s['mean_gain_pp']:.8f} percentage points. Twelve full recoveries contribute {full['mean_gain_pp']:.8f} percentage points ({100*full['fraction_of_total_gain']:.5f}% of the total gain); two improved tasks remaining partial contribute {partial['mean_gain_pp']:.8f} percentage points ({100*partial['fraction_of_total_gain']:.5f}%). Both contributions use the full 82-task denominator and sum to the overall mean gain.

Full means abs(score−1)≤1e−12; zero means abs(score)≤1e−12; all other scores are partial. T084=0.9999898000000003 is partial. Untested intervention branches retain baseline values and must not be interpreted as observed recovery failures. Absence of decreases follows from historical task-wise maximum selection with baseline retained, and is not a guarantee against regression from an intervention or individual run. This is a descriptive historical-best aggregate with heterogeneous budgets, models and development versions, not a single-run trajectory or controlled ablation. No Actor or evaluator was re-run. All measurements use only the source AUDIT.json per_task field; source path and SHA-256 are recorded in this directory's AUDIT.json.
'''
    zh = zh.replace('横轴为恢复前状态，纵轴为历史逐题最佳状态；每格标注题数及占对应 baseline 状态列的百分比，列百分比之和为100%。',
                    '左侧为恢复前状态，右侧为历史逐题最佳状态；连接带宽度与任务数成正比，标签直接标注状态流向和题数。灰色表示仍处于未满分类别，不表示所有分数保持不变。')
    en = en.replace('Columns denote baseline states and rows denote historical-best states. Each cell gives its task count and percentage within its baseline-state column; percentages sum to 100% per column.',
                    'Left nodes denote baseline states and right nodes denote historical-best states. Ribbon widths are proportional to task counts; labels explicitly identify each transition. Gray denotes retention in a non-full category, not necessarily retention of the exact score.')
    return zh, en


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--copy-dir', type=Path, default=ROOT.parent)
    args = parser.parse_args()
    source_bytes = SOURCE.read_bytes()
    records = json.loads(source_bytes)['per_task']
    tasks, transitions, counts, summary = analyze(records)
    data_dir = args.output_dir / 'data/state_transition'
    data_dir.mkdir(parents=True, exist_ok=True)
    args.copy_dir.mkdir(parents=True, exist_ok=True)
    write_csv(data_dir / 'TASK_SCORES_AND_TRANSITIONS.csv', tasks)
    write_csv(data_dir / 'TRANSITION_COUNTS_AND_COLUMN_PERCENTAGES.csv', transitions)
    metrics = [dict(metric=k, value=v) for k, v in summary.items() if not isinstance(v, dict)]
    metrics += [dict(metric=f'{group}.{state_name}', value=value)
                for group in ['baseline_states', 'historical_best_states']
                for state_name, value in summary[group].items()]
    write_csv(data_dir / 'SUMMARY_METRICS.csv', metrics)
    gain_rows = [dict(group='all_tasks', tasks=len(tasks), score_gain_sum=summary['total_score_gain'],
                      mean_gain_pp=summary['mean_gain_pp'], fraction_of_total_gain=1.,
                      task_ids=';'.join(t['task'] for t in tasks if t['score_gain'] > TOLERANCE))]
    gain_rows += [dict(group=k, **{a: b for a, b in v.items() if a != 'task_ids'}, task_ids=';'.join(v['task_ids']))
                  for k, v in summary['gain_groups'].items()]
    write_csv(data_dir / 'GAIN_CONTRIBUTIONS.csv', gain_rows)
    audit = dict(source_path=str(SOURCE), source_sha256=hashlib.sha256(source_bytes).hexdigest(),
                 source_field='per_task', script_path=str(Path(__file__).resolve()),
                 full_tolerance=TOLERANCE, zero_tolerance=TOLERANCE, summary=summary,
                 state_order=STATES, counts_after_rows_before_columns=counts.tolist(),
                 figure_type='before_after_flow_diagram',
                 flow_width='proportional_to_task_count',
                 validation=dict(unique_82_tasks=True, exclusive_exhaustive_state_partition=True,
                                 both_equals_max_of_available_rows_including_baseline=True,
                                 untested_branches_equal_baseline=True, no_decrease_by_construction=True,
                                 gain_contributions_sum_to_total=True, T084_is_partial=True,
                                 actor_calls=0, evaluator_calls=0),
                 caveats=['Untested branches carry baseline; they are not measured recovery failures.',
                          'No decreases follow from task-wise maximum selection, not a regression guarantee.',
                          'Historical mixed implementations and budgets; not a controlled ablation or a single run.'],
                 per_task=records)
    (data_dir / 'AUDIT.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    zh, en = captions(summary)
    (data_dir / 'CAPTION.zh.md').write_text(zh, encoding='utf-8')
    (data_dir / 'CAPTION.en.md').write_text(en, encoding='utf-8')
    (data_dir / 'CAPTION.md').write_text(zh + '\n' + en, encoding='utf-8')
    fig = draw(counts, summary)
    for ext in ['pdf', 'svg', 'png']:
        path = args.output_dir / f'{NAME}.{ext}'
        fig.savefig(path, dpi=300, facecolor='white')
        if path.resolve() != (args.copy_dir / path.name).resolve():
            shutil.copy2(path, args.copy_dir / path.name)
    plt.close(fig)
    print(json.dumps(dict(summary=summary, figure=str(args.output_dir / NAME), data_dir=str(data_dir)),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
