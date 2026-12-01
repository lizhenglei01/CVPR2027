"""Apply exact expert text values to isolated T093 copies and run local grading."""
from copy import deepcopy
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import run_t093_remaining_format_offline as grading

NS = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'p': 'http://schemas.openxmlformats.org/presentationml/2006/main'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(source, home, names):
    (home / 'Desktop').mkdir(parents=True)
    (home / 'Documents').mkdir()
    for name in names:
        shutil.copy2(source / name, home / 'Desktop' / name)


def replace_ppt_text(path, old, new):
    with ZipFile(path) as z:
        entries = [(info, z.read(info.filename)) for info in z.infolist()]
    changed, matches = [], 0
    for index, (info, data) in enumerate(entries):
        if not re.fullmatch(r'ppt/slides/slide\d+\.xml', info.filename):
            continue
        node = ET.fromstring(data)
        targets = [t for t in node.findall('.//a:t', NS) if old and old in (t.text or '')]
        if not targets:
            continue
        for t in targets:
            matches += t.text.count(old)
            t.text = t.text.replace(old, new)
        # Presentation layout dependency only; no words are added or reordered.
        if info.filename == 'ppt/slides/slide1.xml' and len(new) > 40:
            for shape in node.findall('.//p:sp', NS):
                if not any(t in targets for t in shape.findall('.//a:t', NS)):
                    continue
                resized = False
                for props in (shape.findall('.//a:rPr', NS) + shape.findall('.//a:defRPr', NS)
                              + shape.findall('.//a:endParaRPr', NS)):
                    if int(props.get('sz', '0')) > 2400:
                        props.set('sz', '2400')
                        resized = True
                extent = shape.find('p:spPr/a:xfrm/a:ext', NS)
                if resized and extent is not None:
                    extent.set('cy', str(round(.9 * 914400)))
        entries[index] = (info, ET.tostring(node, encoding='utf-8', xml_declaration=True))
        changed.append(info.filename)
    if matches != 1:
        raise ValueError(f'Expected one literal source value, found {matches}')
    with ZipFile(path, 'w') as z:
        for info, data in entries:
            z.writestr(info, data)
    return changed


def update_ubz(path, pdf=None, title_change=None):
    import fitz
    from PIL import Image
    with ZipFile(path) as z:
        entries = [(info, z.read(info.filename)) for info in z.infolist()]
    original_images = {i.filename: data for i, data in entries if i.filename.startswith('images/')}
    pages = []
    if pdf:
        with fitz.open(pdf) as document:
            for page in document:
                pix = page.get_pixmap(matrix=fitz.Matrix(400 / page.rect.width, 400 / page.rect.width))
                pages.append(Image.frombytes('RGB', (pix.width, pix.height), pix.samples))
    updated = []
    for info, data in entries:
        if pdf and info.filename.endswith('.pdf'):
            data = pdf.read_bytes()
        if title_change and info.filename == 'metadata.rdf':
            node = ET.fromstring(data)
            titles = [t for t in node.iter('{http://purl.org/dc/elements/1.1/}title')
                      if t.text == title_change[0]]
            if len(titles) != 1:
                raise ValueError('Document title does not have a unique exact match')
            titles[0].text = title_change[1]
            data = ET.tostring(node, encoding='utf-8', xml_declaration=True)
        match = re.fullmatch(r'page(\d{3})\.thumbnail\.jpg', info.filename)
        if pdf and match:
            index = int(match.group(1)); page = 0 if index == 0 else (index + 1) // 2
            thumb = pages[page].copy()
            if index and index % 2 == 0:
                image = Image.open(io.BytesIO(original_images[f'images/answer_{page}.png'])).convert('RGB')
                image = image.resize((round(thumb.width * 1720 / 1893.3), round(thumb.height * 580 / 1065)))
                thumb.paste(image, (round(thumb.width * (946.648 - 860) / 1893.3),
                                    round(thumb.height * (532.5 - 90) / 1065)))
            buffer = io.BytesIO(); thumb.save(buffer, 'JPEG', quality=90); data = buffer.getvalue()
        updated.append((info, data))
    with ZipFile(path, 'w') as z:
        for info, data in updated:
            z.writestr(info, data)
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert all(z.read(name) == data for name, data in original_images.items())
        if pdf:
            assert all(z.read(n) == pdf.read_bytes() for n in z.namelist() if n.endswith('.pdf'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attribution-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.attribution_run / 'manifest.json').read_text())
    result = json.loads((args.attribution_run / 'result.json').read_text())
    source = Path(manifest['source_assets'])
    names = [row['file'] for row in manifest['source_files']]
    original_hashes = {name: sha(source / name) for name in names}
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    grading.RUN = root
    ppt = next(n for n in names if n.endswith('.pptx'))
    pdf = next(n for n in names if n.endswith('.pdf'))
    ubz = next(n for n in names if n.endswith('.ubz'))
    base = root / 'baseline/guestfs/home/user'; stage(source, base, names)
    baseline = grading.local_evaluate(base, 'baseline')
    if baseline != .91:
        raise ValueError(f'Offline baseline mismatch: {baseline}')
    rows = []
    for index, candidate in enumerate(result['candidate_hypotheses'], 1):
        old = candidate.get('trial_priority', {}).get('change_quote')
        quote_field = 'trial_priority.change_quote'
        if old is None:
            old = candidate.get('change_quote')
            quote_field = 'change_quote'
        new = candidate.get('alternative_value')
        row = {'candidate_id': candidate['id'], 'statement': candidate['statement'],
               'old': old, 'new': new, 'source_quote_field': quote_field,
               'host_reworded_proposal': False}
        if not isinstance(old, str) or not isinstance(new, str):
            row.update(status='not_executed', reason='No exact string substitution supplied')
            rows.append(row); continue
        label = f'candidate_{index:02d}'; home = root / label / 'guestfs/home/user'
        stage(source, home, names); desktop = home / 'Desktop'
        before_text = grading.Task093()._extract_all_slides_text(str(desktop / ppt), 'pptx')
        with ZipFile(desktop / ubz) as z:
            metadata = ET.fromstring(z.read('metadata.rdf'))
            titles = [t.text for t in metadata.iter('{http://purl.org/dc/elements/1.1/}title')]
        if old in before_text and old not in titles:
            row['changed_slide_entries'] = replace_ppt_text(desktop / ppt, old, new)
            (desktop / pdf).unlink()
            export = subprocess.run(['libreoffice', '-env:UserInstallation=' + (root / label / 'lo_profile').as_uri(),
                                     '--headless', '--convert-to', 'pdf', '--outdir', str(desktop), str(desktop / ppt)],
                                    capture_output=True, text=True, timeout=120)
            (root / label / 'export.log').write_text(export.stdout + export.stderr)
            if export.returncode or not (desktop / pdf).exists():
                raise RuntimeError('PDF export failed')
            update_ubz(desktop / ubz, pdf=desktop / pdf)
            row.update(operation='exact_presentation_text_replacement_and_export_sync',
                       title_layout_dependency='For long replacements, cover fonts above 24 points are reduced and their text box fitted; no wording added')
        elif old in titles:
            update_ubz(desktop / ubz, title_change=(old, new))
            row['operation'] = 'exact_openboard_metadata_title_replacement'
        else:
            row.update(status='not_executed', reason='Exact value does not locate a supported target')
            rows.append(row); continue
        scored = grading.local_evaluate(home, label)
        scorer = grading.Task093(); text = scorer._extract_all_slides_text(str(desktop / ppt), 'pptx')
        row.update(status='executed', baseline_score=baseline, score=scored,
                   topic_score=scorer._check_quiz_topic(text), multiple_choice_score=scorer._check_multiple_choice(text),
                   deliverables=str(desktop), files={n: {'sha256': sha(desktop / n), 'bytes': (desktop / n).stat().st_size} for n in names},
                   native_openboard_reopen_verified=False)
        rows.append(row)
    summary = {'mode': 'host_offline_exact_proposal_execution_and_full_local_grading',
               'baseline_score': baseline, 'candidates': rows, 'actor_started': False,
               'vm_started': False, 'live_vm_score_performed': False,
               'grading_adapter': 'Unchanged official evaluator with local-file getters; GUI save preamble skipped.',
               'source_assets_unchanged': all(sha(source / n) == h for n, h in original_hashes.items())}
    (root / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
