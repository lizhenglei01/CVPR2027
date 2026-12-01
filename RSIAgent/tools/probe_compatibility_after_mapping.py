"""Continue an archived content mapping into compatibility reviews and hypotheses."""
import argparse
from copy import deepcopy
import hashlib
import json
import re
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.types import MAMConfig

from mam.expert_attribution import _run_worker, digest, merge_candidates, prepare_evidence
from mam.compatibility_checks import CHECKS, prepare_request as prepare_compatibility_request, coverage
from tools.probe_compatibility_content_mapping import CHECK_SCOPES
from tools.probe_final_submission_compatibility import written_content_stdout, FINAL_CONTENT_SCOPE


CONTINUATION = '''
This request continues the supplied content-to-check mapping. Apply each mapped
check to the actual submitted content and original requirement. Mapping is
fallible scheduling metadata: it proves neither applicability nor correctness.
If a mapping is too broad, explain that limitation rather than inventing inputs.

Use these general check scopes; examples do not restrict categories to their
illustrative domains:
''' + re.sub(r'(?m)^([1-9])\.', r'C\1', CHECK_SCOPES) + '''

For each applicable check, compare the saved expression with a grounded,
meaning-preserving alternative when one exists. Distinguish human meaning,
extraction and reader recognition in the comparison. Give an explicit disposition
in comparison_records: retained, not_retained, needs_observation or not_applicable.
Include check_id and unit_ids in each record alongside the specialist's existing
record fields. Explain what the cited observation establishes and what remains
unknown in one concise reason. Record the concrete alternative considered, or null
with a reason when none is grounded. Do not merely repeat the applicability map.
Consolidate repeated units and identical mechanisms to keep the output compact.
Combine related units and mechanisms into brief check records; split only for
distinct grounded hypotheses. Do not inventory symbols, enumerate equivalent
spellings or return a routine per-expression compliance ledger. Quote only the
short source spans needed for a candidate or a material exclusion.
Every retained hypothesis belongs in candidate_hypotheses with the shared schema;
comparison records and audit notes do not substitute for candidates. No target
number of hypotheses or desired outcome is supplied. Do not execute or score.
'''


def restrict_checks(request, check_id):
    """Narrow review obligations without removing source observations."""
    scoped = deepcopy(request)
    items = []
    for item in scoped['compatibility_review_items']:
        if check_id in item['required_check_ids']:
            item['required_check_ids'] = [check_id]
            items.append(item)
    scoped['compatibility_review_items'] = items
    scoped['data']['check_assignments'] = [
        {'unit_ids': row['unit_ids'], 'check_ids': [check_id]}
        for row in scoped['data'].get('check_assignments', []) if check_id in row['check_ids']]
    scoped['system'] += (
        f'\n\nScope override for this isolated diagnostic: review ONLY {check_id}. '
        'Do not produce reviews or candidates for the other checks. All original '
        'task and final-content observations remain available. '
        'The earlier all-check coverage assignment is superseded by: '
        + json.dumps(items, ensure_ascii=False))
    return scoped


COMPACT_REVIEW = '''
For this diagnostic, replace comparison_records with compact symbol_reviews.
Return candidate_hypotheses with the shared schema ONLY for retained hypotheses;
keep each explanation to one sentence and avoid duplicating quotations.
Return review_requirement_quote once: a literal task span applying to the reviews.
symbol_reviews entries are {location,quote,alternative,decision,reason,candidate_id}.
Cover grounded concerns rather than every expression. Give a short literal quote, location, decision and one short
reason; alternative may be null with a reason. Include no compliant-item essays,
repeated requirement quotations, timelines or expanded analysis. Do not omit
independent grounded concerns to shorten output. Preserve source evidence and uncertainty.
For each concrete editable proposal provide exact change_quote and alternative_value;
do not merely name a general replacement strategy. The host expands field names
and the fixed C9/submission IDs only; it supplies no decisions or replacement values.
'''


def expand_compact_reviews(output):
    expanded = deepcopy(output)
    expanded['comparison_records'] = [
        {'item_id': 'submission', 'check_id': 'C9',
         'requirement_quote': row.get('requirement_quote', output.get('review_requirement_quote')),
         'artifact_location': row.get('location'), 'observed_quote': row.get('quote'),
         'alternative': row.get('alternative'), 'decision': row.get('decision'),
         'reason': row.get('reason'), 'candidate_id': row.get('candidate_id')}
        for row in output.get('symbol_reviews', [])]
    return expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int,
                        default=MAMConfig.load(ROOT / 'config/osworld/mam.parallel_experts.json').attribution_expert_timeout,
                        help='Defaults to the shared parallel-expert timeout (%(default)s seconds).')
    parser.add_argument('--only-check', choices=list(CHECKS))
    parser.add_argument('--compact-reviews', action='store_true')
    parser.add_argument('--output-char-limit', type=int, default=0)
    args = parser.parse_args()
    if args.compact_reviews and args.only_check != 'C9':
        parser.error('--compact-reviews requires --only-check C9')
    if args.output_char_limit < 0:
        parser.error('--output-char-limit must be nonnegative')
    source = args.mapping_run.resolve()
    metadata = json.loads((source / 'manifest.json').read_text())
    previous = json.loads((source / 'request.json').read_text())
    mapping = json.loads((source / 'mapping_output.json').read_text())
    readback = json.loads((source / 'final_content_readback.json').read_text())
    for file in metadata['source_files']:
        path = Path(metadata['source_assets']) / file['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != file['sha256']:
            raise ValueError('Final source artifact changed after mapping: ' + file['file'])
    assignments = [{'unit_ids': row['unit_ids'],
                    'check_ids': [('C' + str(c['check_id'])) if isinstance(c['check_id'], int)
                                  else c['check_id'] for c in row['checks']]}
                   for row in mapping['mappings']]
    images = previous['data']['events'][0]['image_paths']
    packet = prepare_evidence({'instruction': previous['data']['instruction'], 'events': [
        {'kind': 'program', 'iters': 1, 'stdout': written_content_stdout(readback), 'exit_code': 0},
        {'kind': 'look', 'iters': 2, 'question': 'Read only the final solution lettering.',
         'image_paths': images}]})
    packet['content_units'] = previous['data']['content_units']
    packet['check_assignments'] = assignments
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    prompts = root / 'prompt_snapshot'
    prompts.mkdir()
    for name in ('common.md', 'compatibility.md'):
        shutil.copy2(ROOT / 'mam/expert_prompts' / name, prompts / name)
    system = '\n\n'.join((prompts / name).read_text() for name in ('common.md', 'compatibility.md'))
    system += '\n\n' + FINAL_CONTENT_SCOPE + '\n\n' + CONTINUATION
    from config.cc_switch import configure_runtime
    from config.settings import Config
    cfg, route = configure_runtime(Config())
    request = {'expert_id': 'compatibility', 'model': cfg.model,
               'reasoning_effort': cfg.reasoning_effort, 'system': system, 'data': packet}
    request = prepare_compatibility_request(request)
    if args.only_check:
        request = restrict_checks(request, args.only_check)
    if args.compact_reviews:
        request['system'] += '\n\n' + COMPACT_REVIEW
    if args.output_char_limit:
        request['output_char_limit'] = args.output_char_limit
    packet = request['data']
    manifest = {'mode': 'isolated_compatibility_review_after_mapping', 'mapping_source': str(source),
                'route': route, 'content_unit_count': len(packet['content_units']),
                'assignment_group_count': len(assignments), 'source_files': metadata['source_files'],
                'source_assets': metadata['source_assets'], 'input_sha256': digest(packet),
                'system_sha256': hashlib.sha256(request['system'].encode()).hexdigest(),
                'mapping_provided_as_fallible_metadata': True, 'mapping_reasons_supplied': False,
                'past_execution_history_supplied': False, 'prior_review_decisions_supplied': False,
                'score_details_supplied': False, 'candidate_generation_requested': True,
                'model_calls_planned': 1, 'actor_started': False, 'vm_started': False,
                'official_evaluator_calls': 0}
    manifest.update(only_check=args.only_check, compact_reviews=args.compact_reviews,
                    timeout_seconds=args.timeout,
                    host_output_character_limit=args.output_char_limit,
                    provider_token_limit_enforced=False, visible_stream_persisted=True)
    (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (root / 'request.json').write_text(json.dumps(request, ensure_ascii=False, indent=2))
    (root / 'system_prompt.txt').write_text(request['system'])
    started = time.monotonic()
    result = _run_worker(request, args.timeout, root / 'expert')
    raw_output = result.get('output', {})
    output = expand_compact_reviews(raw_output) if args.compact_reviews else raw_output
    if args.compact_reviews:
        (root / 'normalized_output.json').write_text(json.dumps(output, ensure_ascii=False, indent=2))
        result['output'] = output
    candidates, rejected = merge_candidates([result], packet)
    comparisons = output.get('comparison_records', [])
    (root / 'comparison_records.json').write_text(json.dumps(comparisons, ensure_ascii=False, indent=2))
    (root / 'raw_output.json').write_text(json.dumps(raw_output, ensure_ascii=False, indent=2))
    summary = {'status': result['status'], 'wall_seconds': time.monotonic() - started,
               'model_calls': 1, 'raw_candidate_count': len(output.get('candidate_hypotheses', [])),
               'candidate_hypotheses': candidates, 'rejected_candidates': rejected,
               'pending_candidates': result.get('pending_candidates', []),
               'comparison_records': comparisons, 'audit_notes': output.get('audit_notes', []),
               'compatibility_coverage': coverage(output, packet, request['compatibility_review_items']),
               'candidate_retention': result.get('candidate_retention'),
               'usage': result.get('usage', []), 'actor_started': False,
               'official_evaluator_calls': 0, 'score_improvement_verified': False}
    (root / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({'status': result['status'], 'result': str(root / 'result.json'),
                      'raw_candidates': summary['raw_candidate_count'],
                      'admitted_candidates': len(candidates)}, ensure_ascii=False))
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
