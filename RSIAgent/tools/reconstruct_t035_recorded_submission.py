#!/usr/bin/env python3
"""Reconstruct a lost Actor submission from recorded edits, with no model calls.

Work only on a new host copy in an isolated LibreOffice profile. This is a
reconstruction, never an assertion that the original lost ZIP was recovered.
No evaluator, hidden reference, live guest, or task-generation code is used.
"""
import ast
from copy import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import signal
import socket
import subprocess
import time
from zoneinfo import ZoneInfo
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/task_035/seed0_t035_five_experts_online_20261021_205956'
TRACE = RUN / 'transport_resume_001/candidate_batches/batch_001/trial_1/method_002/post_score/repair_001'
BASELINE = RUN / 'transport_resume_001/retained_start.xlsx'
BASELINE_SHA = '856d9e7180d43fb74ab77f301105572a558cbcc0ee8917d8c834beb036770044'
LOST_SHA = '38e18c7df8ea9eeebdec1bd1080b99c9ca508c736cb21d8eef8cbd515d2076b4'
S = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
RID = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def literal(step, variable):
    tree = ast.parse((TRACE / f'iter_{step:02d}/program.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == variable for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing recorded literal: ' + variable)


def sheet_parts(archive):
    rels = {r.get('Id'): r.get('Target')
            for r in ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
    return {s.get('name'): (rels[s.get(RID)].lstrip('/') if rels[s.get(RID)].startswith('/')
                           else posixpath.normpath(posixpath.join('xl', rels[s.get(RID)])))
            for s in ET.fromstring(archive.read('xl/workbook.xml')).find(S + 'sheets')}


def restore_recorded_widths(target):
    # The retained baseline is already at the exact initial widths recorded in
    # iter_01 and restored by the Actor in iter_24. Preserve those XML subtrees.
    patches = {}
    with zipfile.ZipFile(BASELINE) as before, zipfile.ZipFile(target) as after:
        bp, ap = sheet_parts(before), sheet_parts(after)
        for name, part in bp.items():
            source, current = before.read(part).decode(), after.read(ap[name]).decode()
            old_fmt = re.search(r'<sheetFormatPr\b[^>]*>', source).group()
            current_fmt = re.search(r'<sheetFormatPr\b[^>]*>', current).group()
            new_fmt = current_fmt
            for attr in ('defaultColWidth', 'baseColWidth'):
                value = re.search(r'\s' + attr + r'="([^"]*)"', old_fmt)
                new_fmt = re.sub(r'\s' + attr + r'="[^"]*"', '', new_fmt)
                if value:
                    new_fmt = new_fmt[:-1] + ' ' + attr + '="' + value[1] + '">'
            patched = current.replace(current_fmt, new_fmt, 1)
            old_cols = re.search(r'<cols\b[^>]*>.*?</cols>', source, re.S).group()
            current_cols = re.search(r'<cols\b[^>]*>.*?</cols>', patched, re.S)
            patched = patched[:current_cols.start()] + old_cols + patched[current_cols.end():]
            # Validate the patch only changes the two width attributes and cols.
            roots = [ET.fromstring(current), ET.fromstring(patched)]
            for element in roots:
                for attr in ('defaultColWidth', 'baseColWidth'):
                    element.find(S + 'sheetFormatPr').attrib.pop(attr, None)
                element.remove(element.find(S + 'cols'))
            assert ET.tostring(roots[0]) == ET.tostring(roots[1])
            patches[ap[name]] = patched.encode()
        entries = [(i, after.read(i.filename)) for i in after.infolist()]
    temporary = target.with_suffix('.widths.xlsx')
    with zipfile.ZipFile(temporary, 'w') as archive:
        for info, data in entries:
            archive.writestr(info, patches.get(info.filename, data))
    os.replace(temporary, target)


def verify(target, evidence):
    import openpyxl
    before, after = (openpyxl.load_workbook(p, data_only=False) for p in (BASELINE, target))
    source_name = evidence['entries'][0]['sheet']
    changes, differences = [], []
    assert after.sheetnames == before.sheetnames + ['Approval Review']
    for old in before:
        new = after[old.title]
        assert old.sheet_state == new.sheet_state
        assert set(map(str, old.merged_cells.ranges)) == set(map(str, new.merged_cells.ranges))
        assert list(old.print_area) == list(new.print_area)
        for row in old.iter_rows(max_row=max(old.max_row, new.max_row),
                                 max_col=max(old.max_column, new.max_column)):
            for cell in row:
                actual = new[cell.coordinate]
                if old.title == source_name and cell.coordinate in ('H1', 'H2', 'H3', 'H4'):
                    assert cell.value and actual.value is None
                    changes.append({'sheet': old.title, 'cell': cell.coordinate,
                                    'before': cell.value, 'after': None})
                else:
                    assert cell.value == actual.value, (old.title, cell.coordinate, cell.value, actual.value)
                    if cell.value is not None:
                        assert cell.data_type == actual.data_type
                # Compare actual properties, not serialization-dependent style IDs.
                for prop in ('font', 'fill', 'border', 'alignment', 'protection', 'number_format'):
                    if copy(getattr(cell, prop)) != copy(getattr(actual, prop)):
                        differences.append({'sheet': old.title, 'cell': cell.coordinate, 'property': prop})
        for key in set(old.row_dimensions) | set(new.row_dimensions):
            assert old.row_dimensions[key].height == new.row_dimensions[key].height
    with zipfile.ZipFile(BASELINE) as old, zipfile.ZipFile(target) as new:
        assert new.testzip() is None
        a, b = sheet_parts(old), sheet_parts(new)
        for name in a:
            x, y = old.read(a[name]).decode(), new.read(b[name]).decode()
            assert re.search(r'<cols\b[^>]*>.*?</cols>', x, re.S).group() == re.search(
                r'<cols\b[^>]*>.*?</cols>', y, re.S).group()
            for attr in ('defaultColWidth', 'baseColWidth'):
                assert ET.fromstring(x).find(S+'sheetFormatPr').get(attr) == ET.fromstring(y).find(S+'sheetFormatPr').get(attr)
    review = after['Approval Review']
    assert review['I1'].value == evidence['header']
    links = []
    for index, entry in enumerate(evidence['entries'], 2):
        assert [review[f'{c}{index}'].value for c in 'ABCDE'] == [entry['record'][i] for i in (0, 1, 3, 5, 6)]
        assert review[f'F{index}'].value == entry['sheet']
        assert review[f'G{index}'].value == entry['range']
        assert review[f'I{index}'].value == entry['status']
        location = review[f'H{index}'].hyperlink.location
        sheet, ref = location.rsplit('!', 1)
        assert sheet.strip("'").replace("''", "'") == entry['sheet']
        assert ref.replace('$', '') == entry['target']
        links.append({'cell': f'H{index}', 'location': location})
    before.close(); after.close()
    return {'recorded_content_and_structure_match': True, 'cleared_cells': changes,
            'source_links': links, 'cell_format_differences': differences,
            'original_widths_preserved': True}


def main():
    assert sha(BASELINE) == BASELINE_SHA
    name = 'reconstruction_' + datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    out = RUN / name
    out.mkdir()
    target = out / 'purchase_order_form.xlsx'
    shutil.copy2(BASELINE, target)
    trace7 = (TRACE/'iter_07/trace.txt').read_text()
    evidence, _ = json.JSONDecoder().raw_decode(trace7.split('APPROVAL_SOURCE_EVIDENCE ', 1)[1])
    dump(out/'approval_sources.json', evidence)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    common = literal(2, 'common').replace(
        "P=pathlib.Path('/tmp/approval_trial');TARGET=pathlib.Path('/home/user/Desktop/purchase_order_form.xlsx')",
        f'P=pathlib.Path({str(out)!r});TARGET=pathlib.Path({str(target)!r})').replace('port=2002;', f'port={port};')
    # Headless inspection must never open another profile or unrelated file.
    common = common.replace("(prop('ReadOnly',readonly),prop('UpdateDocMode',0))",
                            "(prop('ReadOnly',readonly),prop('UpdateDocMode',0),prop('Hidden',True))")
    (out/'native_common.py').write_text(common)
    apply = literal(8, 's')
    apply = apply.replace("assert TARGET.read_bytes()==(P/'checkpoint.xlsx').read_bytes(),'Concurrent disk change after checkpoint'",
                          "assert hashlib.sha256(TARGET.read_bytes()).hexdigest()==" + repr(BASELINE_SHA))
    apply = apply.replace("writejson('presave_native.json',snapshot(doc));doc.store();print('NATIVE_STORE_RETURNED','MODIFIED',doc.isModified())",
                          "doc.store(); assert not doc.isModified(); doc.close(True); print('RECORDED_EDIT_SAVED')")
    # UI dispatch crashes this Calc build in a headless profile. It was only a
    # check in the trace, not an artifact edit. Retain the actual hyperlink fields
    # and resolve their source ranges directly instead of clicking UI controls.
    start = apply.index("helper=ctx.ServiceManager.createInstanceWithContext")
    end = apply.index("source.getCellRangeByName('H1:H4')", start)
    apply = apply[:start] + '''for link in links:
 assert link['url']=="#'"+link['entry']['sheet'].replace("'","''")+"'."+link['entry']['target']
 assert list(source.getCellRangeByName(link['entry']['range']).getDataArray()[0])==link['entry']['record']
print('RECORDED_LINKS_RESOLVED_WITHOUT_UI_DISPATCH')
''' + apply[end:]
    (out/'replay_recorded_edit.py').write_text(apply)
    sources = [TRACE/f'iter_{n:02d}'/name for n, name in [
        (1, 'trace.txt'), (2, 'program.py'), (7, 'trace.txt'), (8, 'program.py'),
        (24, 'program.py'), (25, 'trace.txt'), (28, 'trace.txt')]]
    report = {'status': 'reconstructing', 'source_baseline': str(BASELINE),
        'source_baseline_sha256': BASELINE_SHA, 'lost_original_sha256': LOST_SHA,
        'artifact': str(target), 'trace': str(TRACE),
        'source_hashes': {str(p): sha(p) for p in sources},
        'model_calls': 0, 'actor_called': False, 'live_vm_modified': False,
        'official_evaluation_run': False, 'original_binary_recovered': False,
        'adaptations': ['Host-only copied path and isolated UNO port/profile.',
            'Hidden loading; skipped bulky snapshot/log collection.',
            'Headless hyperlink checks resolve source ranges directly; no GUI dispatch.',
            'Replayed recorded approval relocation, formatting and link checks.',
            'Restored original column widths exactly from the retained baseline.']}
    dump(out/'reconstruction.json', report)
    log = (out/'libreoffice.log').open('w')
    process = subprocess.Popen(['/usr/bin/libreoffice', '--headless', '--nologo', '--nodefault',
        '--norestore', '--nofirststartwizard', '-env:UserInstallation=' + (out/'profile').as_uri(),
        f'--accept=socket,host=127.0.0.1,port={port};urp;StarOffice.ServiceManager'],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        # Read-only readiness probe; no repeated edit attempts.
        probe = common + '\nconnect();print("ready")\n'
        deadline = time.monotonic() + 20
        while True:
            ready = subprocess.run(['/usr/bin/python3', '-c', probe], capture_output=True, text=True, timeout=5)
            if ready.returncode == 0: break
            if time.monotonic() > deadline: raise RuntimeError(ready.stderr)
            time.sleep(.2)
        completed = subprocess.run(['/usr/bin/python3', str(out/'replay_recorded_edit.py')],
                                   text=True, capture_output=True, timeout=90)
        (out/'replay.log').write_text(completed.stdout + completed.stderr)
        completed.check_returncode()
        restore_recorded_widths(target)
        report['validation'] = verify(target, evidence)
        # Reopen read-only in Calc, activate links, and export three-page preview.
        readback = literal(28, 'live').replace('port=2019;', f'port={port};')
        readback = readback.replace(
            "  helper.executeDispatch(doc.CurrentController.Frame,'.uno:OpenHyperlink','',0,(prop('URL',field.URL),prop('Referer',doc.URL)))\n"
            "  active=doc.CurrentController.ActiveSheet;address=doc.CurrentSelection.RangeAddress\n"
            "  assert active.Name==e['sheet'] and address.StartRow==int(e['target'][1:])-1",
            "  assert field.URL==\"#'\"+e['sheet'].replace(\"'\",\"''\")+\"'.\"+e['target']\n"
            "  active=doc.Sheets.getByName(e['sheet'])")
        readback = readback.replace(" print('LIVE_DISK_URL',doc.URL,'READONLY',doc.isReadonly());print('PASS')",
            " doc.storeToURL(uno.systemPathToFileUrl(str(P/'reconstructed_preview.pdf')),"
            "(prop('FilterName','calc_pdf_Export'),prop('Overwrite',True)))\n"
            " assert hashlib.sha256(TARGET.read_bytes()).hexdigest()==h\n"
            " print('LIVE_DISK_URL',doc.URL,'READONLY',doc.isReadonly());print('PASS')")
        # The check refers only to approval_sources; no generated report is needed.
        (out/'verify_reopened.py').write_text(readback)
        checked = subprocess.run(['/usr/bin/python3', str(out/'verify_reopened.py')],
                                 text=True, capture_output=True, timeout=60)
        (out/'readback.log').write_text(checked.stdout + checked.stderr)
        checked.check_returncode()
        pdf = subprocess.run(['pdftotext', '-layout', str(out/'reconstructed_preview.pdf'), '-'],
                             text=True, capture_output=True, check=True)
        (out/'reconstructed_preview.txt').write_text(pdf.stdout)
        pages = pdf.stdout.split('\f')
        assert len([p for p in pages if p.strip()]) == 3
        assert 'Approval Status' not in pages[0]
        assert 'Purchasing guidance' in pages[1]
        assert pages[2].count('Approved') == 3
        assert all(t in pages[2] for t in ('A2:G2', 'A3:G3', 'A4:G4'))
        report.update(status='reconstructed_and_verified', artifact_sha256=sha(target),
            original_binary_hash_matches=sha(target) == LOST_SHA,
            native_readonly_readback_passed=True, three_page_render_passed=True)
        assert sha(BASELINE) == BASELINE_SHA
        dump(out/'reconstruction.json', report)
        print(json.dumps({'status': report['status'], 'artifact': str(target),
                          'report': str(out/'reconstruction.json'),
                          'format_differences': report['validation']['cell_format_differences']}, ensure_ascii=False))
    except BaseException as error:
        report.update(status='reconstruction_incomplete', error=f'{type(error).__name__}: {error}')
        dump(out/'reconstruction.json', report)
        raise
    finally:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try: os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        log.close()


if __name__ == '__main__':
    main()
