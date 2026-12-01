"""One compatibility-expert probe on final written content; no history or scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.types import MAMConfig

from mam.expert_attribution import _run_worker, digest, expert_prompt, merge_candidates, prepare_evidence


FINAL_CONTENT_SCOPE = '''
For this probe inspect only the written content and its organization in the final
submissions against the original task. Prioritize core deliverable content.
Do not investigate authoring workflow, overlay placement, hypothetical assistive
requirements, or replacing image lettering with native text. Read the lettering
itself. Treat attached images as final written content, not execution screenshots.

For each retained candidate, explain task requirement -> literal final wording
-> possible recognition or completeness issue -> smallest meaning-preserving
alternative -> which part is still a conjecture. Separate explicitly required
formats from compatibility guesses. An ordinary reader understanding the content
does not by itself exclude a bounded representation trial, but no hidden scoring
rule is supplied or known. Do not enumerate arbitrary replacement strings.
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_submission(assets, output):
    import fitz
    files = []
    images = []
    for path in sorted(assets.iterdir()):
        if not path.is_file() or path.suffix not in ('.pptx', '.pdf', '.ubz'):
            continue
        data = path.read_bytes()
        row = {'file': path.name, 'sha256': sha(data)}
        if path.suffix == '.pptx':
            with ZipFile(path) as archive:
                parts = sorted((n for n in archive.namelist()
                                if re.fullmatch(r'ppt/slides/slide\d+\.xml', n)),
                               key=lambda n: int(re.search(r'slide(\d+)', n).group(1)))
                row['slides'] = []
                for part in parts:
                    tree = ET.fromstring(archive.read(part))
                    ns = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
                    paragraphs = [''.join(t.text or '' for t in p.iter(ns + 't'))
                                  for p in tree.findall('.//' + ns + 'p')]
                    row['slides'].append({'part': part, 'paragraphs': paragraphs})
        elif path.suffix == '.pdf':
            with fitz.open(path) as document:
                row['pages'] = [{'page': i + 1, 'text': page.get_text()}
                                for i, page in enumerate(document)]
        else:
            with ZipFile(path) as archive:
                rdf = ET.fromstring(archive.read('metadata.rdf'))
                row['document_titles'] = [node.text or '' for node in rdf.iter()
                                          if node.tag == '{http://purl.org/dc/elements/1.1/}title']
                row['pages'] = []
                for name in sorted(n for n in archive.namelist() if re.fullmatch(r'page\d+\.svg', n)):
                    tree = ET.fromstring(archive.read(name))
                    page = {'part': name, 'text': [], 'background_pdf_pages': [], 'written_images': []}
                    for node in tree.iter():
                        local = node.tag.split('}')[-1]
                        if local in ('text', 'tspan', 'p', 'span') and node.text:
                            page['text'].append(node.text)
                        href = node.attrib.get('{http://www.w3.org/1999/xlink}href', '')
                        if local == 'foreignObject' and '.pdf#page=' in href:
                            page['background_pdf_pages'].append(int(href.rsplit('=', 1)[1]))
                        elif local == 'image' and href in archive.namelist():
                            image_bytes = archive.read(href)
                            target = output / 'final_written_images' / Path(href).name
                            target.parent.mkdir(exist_ok=True)
                            target.write_bytes(image_bytes)
                            image_path = str(target.resolve())
                            if image_path not in images:
                                images.append(image_path)
                            page['written_images'].append({'part': href, 'sha256': sha(image_bytes)})
                    row['pages'].append(page)
        files.append(row)
    return {'files': files}, images


def written_content_stdout(readback):
    """Keep literal line breaks quotable; do not embed page text in JSON strings."""
    blocks = []
    for file in readback['files']:
        blocks.append('FILE: ' + file['file'] + '\nSHA256: ' + file['sha256'])
        for slide in file.get('slides', []):
            blocks.append('SLIDE: ' + slide['part'] + '\n' + '\n'.join(slide['paragraphs']))
        for title in file.get('document_titles', []):
            blocks.append('DOCUMENT TITLE: ' + title)
        for page in file.get('pages', []):
            if isinstance(page.get('text'), str):
                blocks.append('PAGE: ' + str(page['page']) + '\n' + page['text'])
            else:
                blocks.append('PAGE: ' + page['part'] + '\n' + '\n'.join(page['text'])
                              + '\nBACKGROUND PDF PAGES: ' + json.dumps(page['background_pdf_pages'])
                              + '\nWRITTEN IMAGES: ' + json.dumps(page['written_images'], ensure_ascii=False))
    return '\n\n'.join(blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--instruction-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int,
                        default=MAMConfig.load(ROOT / 'config/osworld/mam.parallel_experts.json').attribution_expert_timeout,
                        help='Defaults to the shared parallel-expert timeout (%(default)s seconds).')
    parser.add_argument('--prompt-root', type=Path,
                        help='Frozen prompt directory containing common.md and compatibility.md')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(exist_ok=True)
    if (root / 'request.json').exists():
        raise ValueError('Probe output already contains a request')
    readback, images = read_submission(args.assets.resolve(), root)
    instruction = json.loads(args.instruction_source.read_text())['instruction']
    stdout = written_content_stdout(readback)
    data = prepare_evidence({'instruction': instruction, 'events': [
        {'kind': 'program', 'iters': 1, 'stdout': stdout,
         'exit_code': 0},
        {'kind': 'look', 'iters': 2, 'question': 'Read the written content of these final solution images.',
         'image_paths': images}]})
    if args.prompt_root:
        system = '\n\n'.join((args.prompt_root / name).read_text()
                               for name in ('common.md', 'compatibility.md'))
    else:
        system = expert_prompt('compatibility')
    system += '\n\n' + FINAL_CONTENT_SCOPE
    from config.cc_switch import configure_runtime
    from config.settings import Config
    cfg, route = configure_runtime(Config())
    request = {'expert_id': 'compatibility', 'model': cfg.model,
               'reasoning_effort': cfg.reasoning_effort, 'system': system, 'data': data}
    manifest = {'mode': 'isolated_final_written_content_compatibility_probe', 'route': route,
                'source_assets': str(args.assets.resolve()), 'history_supplied': False,
                'prior_expert_conclusions_supplied': False, 'score_details_supplied': False,
                'final_files': [{'file': f['file'], 'sha256': f['sha256']} for f in readback['files']],
                'final_written_images': len(images), 'evidence_sha256': digest(data),
                'system_sha256': sha(system.encode()), 'model_calls_planned': 1,
                'examples_policy': 'Only examples from the compatibility prompt; no extra harness examples.',
                'text_readback_format': 'Literal slide paragraphs and page text, with original line breaks.',
                'vm_started': False, 'actor_started': False, 'official_evaluator_calls': 0,
                'comparison_limit': 'Final-content-only input differs from earlier full-history probes.'}
    manifest.update(timeout_seconds=args.timeout, host_output_character_limit=0)
    (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (root / 'final_content_readback.json').write_text(json.dumps(readback, ensure_ascii=False, indent=2))
    (root / 'final_text_readback.txt').write_text(stdout)
    (root / 'system_prompt.txt').write_text(system)
    (root / 'request.json').write_text(json.dumps(request, ensure_ascii=False, indent=2))
    started = time.monotonic()
    result = _run_worker(request, args.timeout, root / 'expert')
    candidates, rejected = merge_candidates([result], data)
    comparisons = result.get('output', {}).get('comparison_records', [])
    (root / 'comparison_records.json').write_text(json.dumps(comparisons, ensure_ascii=False, indent=2))
    summary = {'status': result['status'], 'wall_seconds': time.monotonic() - started,
               'model_calls': 1, 'candidate_hypotheses': candidates,
               'pending_candidates': result.get('pending_candidates', []),
               'comparison_records': comparisons,
               'rejected_candidates': rejected, 'usage': result.get('usage', []),
               'actor_started': False, 'official_evaluator_calls': 0,
               'score_improvement_verified': False}
    (root / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({'result': str(root / 'result.json'), 'status': result['status'],
                      'admitted_candidates': len(candidates),
                      'comparison_records': len(comparisons)}, ensure_ascii=False))
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
