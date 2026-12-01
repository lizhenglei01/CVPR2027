"""One mapping-only compatibility probe on final content, without repair decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.types import MAMConfig

from mam.expert_attribution import _run_worker, digest
from tools.probe_final_submission_compatibility import read_submission


CHECK_SCOPES = '''
1. Meaning correctness: requested meaning, subject, scope and substantive claims;
   classification here identifies what needs a meaning check, not a proven error.
2. Title completeness: faithfully restate the task-derived subject/domain,
   object, deliverable type, form and necessary scope in natural order. Preserve
   every applicable core concept; listed subtopics do not replace their broader
   subject. Briefly map concepts to proposed wording in the existing reason and
   fix omissions before returning it. Compare a plain complete replacement,
   not appended keywords. Subtitle coverage alone excludes no trial. Respect
   readability and length limits; this preference does not prove a defect.
3. Expression completeness: presence of required information and explanatory
   components, including quantities/units where relevant; not limited to numbers.
4. Identifier/body boundaries: how labels, numbering or item markers are separated
   from their associated content.
5. Field/value correspondence: associations between labels/items and values or
   related content; not limited to any particular field names or business domain.
6. Exported structure: preservation and association of records, fields, rows,
   columns, sections, pages or linked content in exported/read-back artifacts.
7. Template/pre-state changes: additions, deletions or replacements relative to
   an available original template or pre-state; mark missing comparison inputs.
8. Records versus explanatory notes: distinctions between record-like entries and
   surrounding instructions/comments that might be interpreted as extra records.
9. Optional symbols: standalone/within-word symbols relevant to a concrete
   representation concern affecting the task. In reviewed text or proposals,
   avoid optional hyphenated compounds when equivalent grammatical words/phrases
   preserve meaning. Convention alone cannot justify a hyphen; explain exceptions.
   Preserve required names, mathematical meaning, units,
   identifiers, grammar and item boundaries. This category is not an instruction
   to inventory symbols or produce a trial for every equivalent spelling.
'''


def content_units(readback, images):
    units = []
    image_parts = {}

    def add(file, location, kind, content):
        units.append({'unit_id': f'u{len(units) + 1:04d}', 'file': file,
                      'location': location, 'kind': kind, 'content': content})

    for file in readback['files']:
        name = file['file']
        for slide in file.get('slides', []):
            for i, paragraph in enumerate(slide['paragraphs'], 1):
                if paragraph.strip():
                    add(name, f"{slide['part']}, paragraph {i}", 'paragraph', paragraph)
        for title in file.get('document_titles', []):
            add(name, 'metadata.rdf, document title', 'document_title', title)
        for page in file.get('pages', []):
            if isinstance(page['text'], str):
                add(name, f"page {page['page']}", 'page_text', page['text'])
            else:
                add(name, page['part'], 'page_structure', page)
                for image in page['written_images']:
                    image_parts.setdefault((name, image['part']), []).append(page['part'])
    for (name, part), pages in image_parts.items():
        matching = [path for path in images if Path(path).name == Path(part).name]
        if len(matching) != 1:
            raise ValueError('Ambiguous final image association: ' + part)
        add(name, part, 'image_lettering', {'image_path': matching[0], 'used_on_pages': pages})
    return units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--instruction-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int,
                        default=MAMConfig.load(ROOT / 'config/osworld/mam.parallel_experts.json').attribution_expert_timeout,
                        help='Defaults to the shared parallel-expert timeout (%(default)s seconds).')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    prompt = (ROOT / 'mam/expert_prompts/compatibility.md').read_text()
    examples = '\n'.join(re.sub(r'^C([1-9])\b', r'\1.', line)
                         for line in prompt.splitlines()
                         if re.match(r'^(?:[1-9]\. |C[1-9]\b)', line))
    if len(examples.splitlines()) != 9:
        raise ValueError('Expected the nine existing compatibility checks')
    readback, images = read_submission(args.assets.resolve(), root)
    units = content_units(readback, images)
    instruction = json.loads(args.instruction_source.read_text())['instruction']
    system = '''You perform ONLY the content-to-check mapping stage of the compatibility expert.
Use the original task and actual final submitted content. Classify which existing
check(s) are relevant to each content unit; relevance does not establish a defect.
Do not judge correctness, infer a scoring rule, propose a change, retain/reject a
repair candidate, or decide whether an existing expression is sufficient.

Existing check IDs and definitions:
''' + CHECK_SCOPES + '''

Illustrative examples from the existing specialist prompt:
''' + examples + '''
These examples illustrate methods, not category boundaries. Their particular
domains and field names are not applicability conditions. Use the general check
scopes to classify the actual task. An example's absence does not make its check
inapplicable, and a category's relevance does not mean a defect exists.

Return JSON with mappings:list, unmatched:list, and not_applicable_checks:list.
Each mapping is {unit_ids:list[string], checks:list[{check_id:int,reason:string}],
observed_quote:string}. Use one concise relevance reason per check, not a full
analysis. Include a short literal example from that group (image lettering may be
read from the actual attached final image). Classify complete units; a unit may
relate to more than one check. Group repeated content with the same check set and
list every covered unit ID. Cover every supplied unit exactly once, in mappings
or unmatched. unmatched entries are {unit_ids:list[string],reason:string}.
not_applicable_checks entries are {check_id:int,reason:string}; do not force all
nine categories to apply or invent unavailable templates or historical changes.
Filenames, locations and unit IDs are provenance, not category assignments.
'''
    packet = {'instruction': instruction, 'content_units': units,
              'events': [{'kind': 'look', 'iters': 1,
                          'question': 'Read the final image lettering for classification only.',
                          'image_paths': images}]}
    from config.cc_switch import configure_runtime
    from config.settings import Config
    cfg, route = configure_runtime(Config())
    request = {'expert_id': 'compatibility', 'model': cfg.model,
               'reasoning_effort': cfg.reasoning_effort, 'system': system, 'data': packet}
    manifest = {'mode': 'isolated_compatibility_mapping_only', 'route': route,
                'content_unit_count': len(units), 'source_files': [
                    {'file': f['file'], 'sha256': f['sha256']} for f in readback['files']],
                'source_assets': str(args.assets.resolve()), 'system_sha256': hashlib.sha256(system.encode()).hexdigest(),
                'input_sha256': digest(packet), 'preassigned_categories': False,
                'history_supplied': False, 'prior_expert_conclusions_supplied': False,
                'score_details_supplied': False, 'candidate_generation_requested': False,
                'model_calls_planned': 1, 'vm_started': False, 'actor_started': False,
                'official_evaluator_calls': 0,
                'prompt_policy': 'Mapping-only instructions, abstract scopes of the existing nine checks, and separately labeled existing examples; causal attribution instructions not used.'}
    manifest.update(timeout_seconds=args.timeout, host_output_character_limit=0)
    for name, value in [('manifest.json', manifest), ('request.json', request),
                        ('content_units.json', units), ('final_content_readback.json', readback)]:
        (root / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))
    (root / 'compatibility_prompt_snapshot.md').write_text(prompt)
    (root / 'system_prompt.txt').write_text(system)
    started = time.monotonic()
    result = _run_worker(request, args.timeout, root / 'expert')
    output = result.get('output', {})
    (root / 'mapping_output.json').write_text(json.dumps(output, ensure_ascii=False, indent=2))
    summary = {'status': result['status'], 'wall_seconds': time.monotonic() - started,
               'model_calls': 1, 'output': output, 'usage': result.get('usage', []),
               'actor_started': False, 'official_evaluator_calls': 0}
    (root / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({'status': result['status'], 'result': str(root / 'result.json'),
                      'content_units': len(units)}, ensure_ascii=False))
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
