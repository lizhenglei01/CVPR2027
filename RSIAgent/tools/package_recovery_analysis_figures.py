"""Collect existing statistical figures and their provenance, without experiments."""
from pathlib import Path
from hashlib import sha256
import json
import shutil

import fitz
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
OUT = DATA / 'OnlineMAM_Recovery_Analysis_Figures'
FIGURES = [
    ('Figure4_Recovery_Success_Overlap', '正文图4：双路径成功集合交集'),
    ('Figure5_Recovery_State_Transition', '正文图5：历史最优结果状态转移'),
    ('Figure6_Official_Challenge_Category_Success', '正文图6：官方挑战类别成功率'),
    ('Appendix_Recovery_By_Initial_Score', '附录：三区间恢复表现（全部方法统一使用17、25、8作分母，1页）'),
    ('Appendix_Verifier_Inspection_Recovery', '附录：Verifier结论与已记录恢复结果'),
]


def main():
    writer = PdfWriter()
    checks = []
    for stem, label in FIGURES:
        path = OUT / (stem + '.pdf')
        reader = PdfReader(path)
        writer.append(reader)
        doc = fitz.open(path)
        pages = []
        for index, page in enumerate(doc):
            assert page.get_text().strip(), (stem, index, 'No selectable text')
            outside = []
            for block in page.get_text('blocks'):
                if block[6] == 0 and (block[0] < -1 or block[1] < -1 or block[2] > page.rect.width + 1 or block[3] > page.rect.height + 1):
                    outside.append(block[4][:120])
            pages.append({'page': index + 1, 'raster_images': len(page.get_images()),
                          'text_blocks_outside_page': outside})
            assert not outside, (stem, pages[-1])
        checks.append({'file': path.name, 'label': label, 'pages': len(reader.pages),
                       'sha256': sha256(path.read_bytes()).hexdigest(), 'page_checks': pages})
        for ext in ['pdf', 'svg', 'png']:
            original = OUT / (stem + '.' + ext)
            if original.exists():
                shutil.copy2(original, DATA / original.name)
    combined = OUT / 'OnlineMAM_Recovery_Analysis_All_Figures.pdf'
    with combined.open('wb') as handle:
        writer.write(handle)
    shutil.copy2(combined, DATA / combined.name)

    source = json.loads((OUT / 'data/SOURCE_COMPONENT_AUDIT.json').read_text())
    rows = source['per_task']
    full = lambda s: abs(s - 1.) <= 1e-12
    improved = [r for r in rows if r['both'] - r['baseline'] > 1e-12]
    partial_only = [r for r in improved if not full(r['both'])]
    baseline = 100 * sum(r['baseline'] for r in rows) / 82
    final = 100 * sum(r['both'] for r in rows) / 82
    lines = [
        'Online-MAM：已有82项归档结果的恢复分析图件',
        '生成日期：2026-11-09；不新增模型、Actor或评测器调用。',
        '', '文件索引：',
        *[f'{label}\n  {stem}.pdf' for stem, label in FIGURES],
        'OnlineMAM_Recovery_Analysis_All_Figures.pdf：上述全部图件，按索引顺序合并。',
        'PDF为可选择文字的矢量图，SVG便于编辑，PNG用于预览。',
        'Appendix_Recovery_By_Initial_Score_Evaluated_Subsets为旧文件名兼容副本，已改成相同的17、25、8共同分母，不再表示实测子集统计。',
        'data/：每图的逐任务数据、汇总、来源哈希与图注。scripts/：绘图代码快照。',
        '', '统计口径与主要结果：',
        '1. 同一冻结逐任务成绩表，82题；基线已满分32，层次化汇总34，专家汇总42，组合历史最优44。',
        '2. 交集32恰为基线已满分任务；新增满分：层次化独有T004/T008；专家独有T010/T020/T029/T034/T035/T038/T045/T076/T082/T101。',
        '3. 0分→满分2题，0分→部分完成1题；部分完成→满分10题；原已满分32题沿用。',
        '4. 初始分段[0,0.5)、[0.5,0.9)、[0.9,1)分别17、25、8题；组合记录到满分恢复4、4、4题。',
        f'5. 总共{len(improved)}题出现分数增加，其中12题达到满分，{len(partial_only)}题仅部分改善：' + ', '.join(f"{r['task']} {r['baseline']:.6g}→{r['both']:.6g}" for r in partial_only) + '。',
        f'6. 当前归档精确均分为{baseline:.8f}%→{final:.8f}%，提升{final-baseline:.8f}个百分点。旧稿72.25来自不同的台账口径，未将旧值强行代入。',
        '', '解释边界：',
        'A. Both是已有结果的逐任务最高分汇总，不是本次新运行的联合系统，也不是单次恢复轨迹。',
        'B. 层次化实际覆盖2题，专家路径实际覆盖14题。未测试分支只沿用基线；不能把缺少记录解释为该机制修复失败。',
        'C. “独有”指现有档案中的成功归属，不证明另一机制不能恢复该任务；32共同成功不代表32共同恢复。',
        'D. 专家路径包含历史归因、四/五专家、Skill、Memory等变体，不能统一称为严格四专家消融。',
        'E. 官方10个挑战标签允许重叠；每类按其成员为分母，不能将类别样本数或收益相加。',
        'F. Verifier图采用原始记录并保留UNVERIFIED与MISSING；最后一次记录与最终产物可能不同时，不能把PASS但未满分全称为已证实误判。',
        'G. 档案包含T003视觉评分模型更换、T035离线重建、T082追加用户请求等既有口径限制；本轮不重新归因或改写实验结果。',
        'H. 历史最优汇总天然不下降；状态转移图无退分不构成在线修复无退化保证。',
        'I. 图5现为左右流向图；旧热力图保存在data/state_transition/previous_heatmap_20261109。初始得分图旧的实测分母版本保存在data/initial_score_bins/previous_evaluated_denominators_20261109。',
    ]
    readme = OUT / '图件索引与统计说明.txt'
    readme.write_text('\n'.join(lines) + '\n')
    scripts = OUT / 'scripts'
    scripts.mkdir(exist_ok=True)
    for name in ['plot_recovery_success_overlap.py', 'plot_recovery_state_transition.py',
                 'plot_recovery_three_score_bins.py', 'plot_verifier_inspection_recovery.py',
                 'plot_official_category_success.py', 'package_recovery_analysis_figures.py']:
        shutil.copy2(ROOT / 'tools' / name, scripts / name)
    manifest = {'source': str(ROOT / 'runtime_runs/archival_component_metrics_actual_interventions_20261105/AUDIT.json'),
                'source_sha256': sha256((OUT / 'data/SOURCE_COMPONENT_AUDIT.json').read_bytes()).hexdigest(),
                'figures': checks, 'combined_pages': len(PdfReader(combined).pages),
                'model_calls': 0, 'actor_calls': 0, 'evaluator_calls': 0,
                'all_tasks': 82, 'baseline_full': 32, 'combined_full': 44}
    (OUT / 'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'directory': str(OUT), 'combined': str(combined),
                      'pages': manifest['combined_pages'], 'figure_count': len(checks)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
