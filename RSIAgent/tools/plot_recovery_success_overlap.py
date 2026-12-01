"""Audit and draw archived success intersections; never run recovery/evaluation."""
from pathlib import Path
import csv
import hashlib
import json
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
SOURCE = ROOT / 'runtime_runs/archival_component_metrics_actual_interventions_20261105/AUDIT.json'
OUT = DATA / 'OnlineMAM_Recovery_Analysis_Figures'
NAME = 'Figure4_Recovery_Success_Overlap'
COLORS = ['#B6CAE2', '#C7D5A7', '#C5ADD0', '#DFE2E5']


def full(value):
    return abs(float(value) - 1.0) <= 1e-12


def main():
    support = OUT / 'data/success_overlap'
    support.mkdir(parents=True, exist_ok=True)
    raw = SOURCE.read_bytes()
    source = json.loads(raw)
    rows = source['per_task']
    universe = {r['task'] for r in rows}
    assert len(rows) == len(universe) == 82
    b = {r['task'] for r in rows if full(r['baseline'])}
    h = {r['task'] for r in rows if full(r['hierarchical'])}
    e = {r['task'] for r in rows if full(r['expert_guided'])}
    combined = {r['task'] for r in rows if full(r['both'])}
    assert all(abs(r['both'] - max(r['baseline'], r['expert_guided'], r['hierarchical'])) <= 1e-12 for r in rows)
    assert h | e == combined
    groups = [h & e, h - e, e - h, universe - (h | e)]
    assert [len(x) for x in groups] == [32, 2, 10, 38]
    assert groups[0] == b
    assert sum(map(len, groups)) == 82
    assert len(set.union(*groups)) == 82
    names = ['Common success', 'Hierarchical only', 'Expert only', 'Neither recorded']
    task_records = []
    for row in rows:
        bucket = next(names[i] for i, g in enumerate(groups) if row['task'] in g)
        task_records.append({**row, 'success_intersection': bucket,
                             'baseline_full': full(row['baseline']),
                             'hierarchical_full': full(row['hierarchical']),
                             'expert_full': full(row['expert_guided'])})
    with (support / 'ALL_82_SUCCESS_MEMBERSHIPS.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(task_records[0]))
        writer.writeheader()
        writer.writerows(task_records)
    summary = [{'intersection': n, 'tasks': len(g), 'percent_of_82': 100 * len(g) / 82,
                'task_ids': ';'.join(sorted(g))} for n, g in zip(names, groups)]
    with (support / 'INTERSECTION_COUNTS.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    fig = plt.figure(figsize=(11.4, 6.5), facecolor='white')
    fig.text(.51, .952, 'Complementary Success Sets of Two Recovery Paths',
             ha='center', fontsize=17, weight='bold', color='#272B30')
    fig.text(.51, .909, '82 tasks  |  Baseline: 32  |  Hierarchical: 34  |  Expert-guided: 42  |  Union: 44',
             ha='center', fontsize=10, color='#646B72')
    x = np.array([0., 1., 2., 3.35])
    counts = [len(g) for g in groups]
    bars = fig.add_axes([.455, .435, .515, .405])
    bars.set_ylim(0, 47)
    bars.set_xlim(-.55, 3.9)
    bars.set_axisbelow(True)
    bars.grid(axis='y', color='#E9ECEF', linewidth=.65)
    bars.bar(x, counts, width=.60, color=COLORS, edgecolor='white', linewidth=.8, zorder=3)
    bars.set_yticks([0, 10, 20, 30, 40])
    bars.set_ylabel('Tasks in each intersection', fontsize=10, labelpad=9)
    bars.set_xticks([])
    for spine in ['top', 'right', 'bottom']:
        bars.spines[spine].set_visible(False)
    bars.spines['left'].set_color('#B8BEC5')
    bars.tick_params(axis='y', colors='#70767C', length=0, pad=6)
    for xx, count in zip(x, counts):
        bars.text(xx, count + 1.0, str(count), ha='center', va='bottom', fontsize=16, weight='bold', color='#30353A')
        bars.text(xx, count + 6.0, f'{100 * count / 82:.2f}%', ha='center', fontsize=8.5, color='#7A8289')
    bars.text(x[0], 15.8, 'Baseline\nalready successful', ha='center', va='center', fontsize=9,
              color='#425970', linespacing=1.5)
    bars.axvline(2.68, color='#C7CDD2', linestyle=(0, (3, 4)), linewidth=.8)

    matrix = fig.add_axes([.455, .275, .515, .132], sharex=bars)
    matrix.set_ylim(-.50, 1.50)
    matrix.axhspan(-.37, .37, color='#F6F7F8', zorder=0)
    matrix.axhspan(.63, 1.37, color='#F6F7F8', zorder=0)
    membership = [(True, True), (True, False), (False, True), (False, False)]
    for i, (hh, ee) in enumerate(membership):
        matrix.scatter([x[i], x[i]], [1, 0], color='#DEE2E6', s=70, zorder=2)
        if hh and ee:
            matrix.plot([x[i], x[i]], [0, 1], color='#526980', linewidth=2.1, zorder=3)
        for active, yy in [(hh, 1), (ee, 0)]:
            if active:
                matrix.scatter(x[i], yy, color=COLORS[i], edgecolor='#5F6970', linewidth=.6, s=90, zorder=4)
    matrix.axvline(2.68, color='#C7CDD2', linestyle=(0, (3, 4)), linewidth=.8)
    matrix.set_xticks(x, ['Common\nsuccess', 'Hierarchical\nonly', 'Expert\nonly', 'Neither\nrecorded'])
    matrix.tick_params(axis='x', length=0, pad=10, labelsize=9)
    bars.tick_params(axis='x', bottom=False, labelbottom=False)
    matrix.set_yticks([])
    for spine in matrix.spines.values():
        spine.set_visible(False)

    sizes = fig.add_axes([.218, .275, .147, .132])
    sizes.barh([1, 0], [len(h), len(e)], height=.45, color=[COLORS[1], COLORS[2]])
    sizes.set_ylim(-.5, 1.5)
    sizes.set_xlim(0, 48)
    sizes.set_yticks([1, 0], ['Hierarchical\ninspection', 'Expert-guided\nrecovery*'])
    sizes.tick_params(axis='y', length=0, pad=8, labelsize=9)
    sizes.set_xticks([0, 20, 40])
    sizes.tick_params(axis='x', length=0, pad=5, labelsize=8, colors='#767E85')
    sizes.set_xlabel('Set size', fontsize=8.5, color='#767E85', labelpad=5)
    for yy, count in [(1, len(h)), (0, len(e))]:
        sizes.text(count + 1, yy, str(count), ha='left', va='center', fontsize=10, weight='bold', color='#465058')
    for spine in sizes.spines.values():
        spine.set_visible(False)
    fig.text(.057, .735, 'Recorded additional\nfull recoveries', fontsize=13, weight='bold',
             color='#3A4249', linespacing=1.45)
    fig.text(.057, .625, '+12', fontsize=35, weight='bold', color='#B27E6D')
    fig.text(.057, .580, '2 hierarchical + 10 expert-guided', fontsize=8.6, color='#717980')
    fig.text(.057, .145, 'HIERARCHICAL ONLY', fontsize=8, weight='bold', color='#7B8F51')
    fig.text(.245, .145, ', '.join(sorted(groups[1])), fontsize=9, color='#434B53')
    fig.text(.057, .106, 'EXPERT ONLY', fontsize=8, weight='bold', color='#8B6A9A')
    fig.text(.245, .106, ', '.join(sorted(groups[2])), fontsize=9, color='#434B53')
    fig.text(.057, .055, 'Archived task-wise best; baseline retained for untested branches. Common success is not joint recovery.',
             fontsize=8, color='#7B8187')
    fig.text(.057, .025, '* Historical expert route includes attribution, Skill and Memory variants. Exclusive sets do not prove the other route cannot recover them.',
             fontsize=7.7, color='#7B8187')
    for ext in ('pdf', 'svg', 'png'):
        path = OUT / f'{NAME}.{ext}'
        fig.savefig(path, dpi=220, facecolor='white')
        shutil.copy2(path, DATA / path.name)
    plt.close(fig)
    caption_en = ('Archived full-success intersections on 82 tasks. Hierarchical inspection and expert-guided recovery retain 34 and 42 full successes, respectively, with a union of 44. Their 32 common successes are exactly the baseline successes; documented additional recoveries comprise two hierarchical-only and ten expert-only cases. Branch coverage differs and untested branches retain baseline values; exclusivity describes the archive, not counterfactual inability. The expert route combines historical implementations, not a four-expert-only controlled ablation.')
    caption_zh = ('82项任务的历史满分集合交集。层次化检查与专家恢复分别保留34和42项满分，二者并集为44项；共同满分32项恰为基线已满分任务，不是32项共同恢复。新增满分包括层次化路径独有2项、专家路径独有10项。未测试分支沿用基线，路径覆盖不一致；独有仅描述现有记录，不能证明另一条路径无法恢复。专家路径包含历史归因、Skill、Memory及不同专家配置，非严格四专家消融。')
    (support / 'CAPTION_EN.txt').write_text(caption_en + '\n')
    (support / 'CAPTION_中文.txt').write_text(caption_zh + '\n')
    audit = {'source': str(SOURCE), 'source_sha256': hashlib.sha256(raw).hexdigest(),
             'tasks': 82, 'full_tolerance': 1e-12, 'baseline_full': len(b),
             'hierarchical_full': len(h), 'expert_full': len(e), 'union_full': len(combined),
             'common_success_equals_baseline': groups[0] == b,
             'groups': summary, 'hierarchical_tested': sum(r['hierarchical_tested'] for r in rows),
             'expert_tested': sum(r['expert_tested'] for r in rows),
             'actor_calls': 0, 'evaluator_calls': 0, 'model_calls': 0,
             'strict_matched_ablation': False, 'caption': caption_zh}
    (support / 'AUDIT.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'output': str(OUT / f'{NAME}.pdf'), 'counts': counts, 'union': len(combined)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
