#!/usr/bin/env python3
"""Isolated T076 movement-only geometry tests with the unchanged official grader."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
OSWORLD = ROOT.parent / 'OSWorld-V2'
SOURCE = ROOT / 'results/task_076/seed0_t076_restored_095_20261023/assets/Rainforest_Monitoring_Draft.pptx'
OUT = ROOT / 'runtime_runs/t076_movement_only_gap_test_20261026'
OUT.mkdir(parents=True, exist_ok=False)
GRADER_PATH = OSWORLD / 'evaluation_examples/task_class/task_076.py'
spec = importlib.util.spec_from_file_location('official_task_076', GRADER_PATH)
grader = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = grader
spec.loader.exec_module(grader)
NS = {'p': grader.NS['p'], 'a': grader.NS['a']}

with ZipFile(SOURCE) as z:
    root = etree.fromstring(z.read('ppt/slides/slide2.xml'))

def shape(name):
    rows = root.xpath('//p:sp[p:nvSpPr/p:cNvPr[@name=$name]]', namespaces=NS,
                      name=name)
    if len(rows) != 1:
        raise RuntimeError(f'Expected exactly one shape named {name}, found {len(rows)}')
    return rows[0]

upper = shape('Content Placeholder 2')
lower = shape('TextBox 3')

def geom(node):
    xfrm = node.find('p:spPr/a:xfrm', NS)
    off, ext = xfrm.find('a:off', NS), xfrm.find('a:ext', NS)
    return {'x': int(off.get('x')), 'y': int(off.get('y')),
            'cx': int(ext.get('cx')), 'cy': int(ext.get('cy'))}

original = {'upper': geom(upper), 'lower': geom(lower)}
original_gap = grader._shape_edge_distance(
    grader._extract_shape(upper), grader._extract_shape(lower))
threshold = grader.SLIDE2_MIN_BOX_GAP_EMU
delta = int(threshold - original_gap)
if delta <= 0:
    raise RuntimeError('Baseline already meets the official gap requirement')

cases = {
    # A one-object movement pushes the lower box downward to the evaluator gap.
    'lower_only_to_threshold': (0, delta),
    # A one-object movement lifts the upper box by the same amount.
    'upper_only_to_threshold': (-delta, 0),
    # Move both boxes apart equally; no box is resized.
    'split_movement_to_threshold': (-delta // 2, delta - delta // 2),
}

summary = {'source': str(SOURCE), 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           'official_grader': str(GRADER_PATH), 'official_grader_unchanged': True,
           'threshold_emu': threshold, 'baseline_gap_emu': original_gap,
           'required_movement_total_emu': delta, 'baseline_geometry': original,
           'cases': {}}

for name, (upper_dy, lower_dy) in cases.items():
    out = OUT / f'{name}.pptx'
    with ZipFile(SOURCE) as src, ZipFile(out, 'w') as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == 'ppt/slides/slide2.xml':
                r = etree.fromstring(data)
                for shape_name, dy in (('Content Placeholder 2', upper_dy),
                                       ('TextBox 3', lower_dy)):
                    rows = r.xpath('//p:sp[p:nvSpPr/p:cNvPr[@name=$name]]',
                                   namespaces=NS, name=shape_name)
                    if len(rows) != 1:
                        raise RuntimeError(f'Non-unique target {shape_name}')
                    off = rows[0].find('p:spPr/a:xfrm/a:off', NS)
                    off.set('y', str(int(off.get('y')) + dy))
                data = etree.tostring(r, xml_declaration=True, encoding='UTF-8',
                                      standalone=True)
            dst.writestr(info, data)

    with ZipFile(out) as z:
        su, sl = grader._parse_slide_shapes(z, 2), grader._parse_slide_shapes(z, 2)
        upper_shape = grader._get_shape_by_name(su, 'Content Placeholder 2')
        lower_shape = grader._get_shape_by_name(sl, 'TextBox 3')
        gap = grader._shape_edge_distance(upper_shape, lower_shape)
        slide2_score, slide2_details = grader._check_slide2_details(z)
        scores = {
            'slide1': grader._check_slide1(z),
            'slide2': slide2_score,
            'slide4': grader._check_slide4(z),
            'slide5': grader._check_slide5(z),
            'slide6': grader._check_slide6(z),
            'notes_penalty': grader._notes_penalty(z),
        }
        weighted = max(0.0, scores['slide1'] * 0.10 + scores['slide2'] * 0.10
                       + scores['slide4'] * 0.50 + scores['slide5'] * 0.20
                       + scores['slide6'] * 0.10 - scores['notes_penalty'])
        final_geometry = {'upper': geom(etree.fromstring(z.read('ppt/slides/slide2.xml')).xpath(
            '//p:sp[p:nvSpPr/p:cNvPr[@name="Content Placeholder 2"]]', namespaces=NS)[0]),
            'lower': geom(etree.fromstring(z.read('ppt/slides/slide2.xml')).xpath(
            '//p:sp[p:nvSpPr/p:cNvPr[@name="TextBox 3"]]', namespaces=NS)[0])}
    bounds = {}
    for key, box in final_geometry.items():
        bounds[key] = {'within_slide': (box['x'] >= 0 and box['y'] >= 0
                         and box['x'] + box['cx'] <= grader.SLIDE_W
                         and box['y'] + box['cy'] <= grader.SLIDE_H),
                       'left': box['x'], 'top': box['y'],
                       'right_margin': grader.SLIDE_W - box['x'] - box['cx'],
                       'bottom_margin': grader.SLIDE_H - box['y'] - box['cy']}
    summary['cases'][name] = {
        'file': str(out), 'upper_delta_y': upper_dy, 'lower_delta_y': lower_dy,
        'measured_gap_emu': gap, 'gap_meets_official_requirement': gap >= threshold,
        'geometry': final_geometry, 'bounds': bounds, 'component_scores': scores,
        'weighted_score': weighted, 'slide2_details': slide2_details,
        'movement_only': True,
    }

summary_path = OUT / 'summary.json'
summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(summary, ensure_ascii=False, indent=2))
