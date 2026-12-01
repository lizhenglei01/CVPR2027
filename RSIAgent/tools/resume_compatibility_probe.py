"""Complete one interrupted probe JSON without treating its prefix as evidence."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.types import MAMConfig
from mam.expert_attribution import _run_worker, merge_candidates
from mam.compatibility_checks import coverage
from tools.probe_compatibility_after_mapping import expand_compact_reviews


RECOVERY = '''
The current diagnostic was interrupted while streaming its JSON response. The
data field interrupted_output_prefix is that exact partial response from THIS
attempt, not a source fact, previous successful trial or authoritative verdict.
Complete the same document from its exact stopping point, without repeating or
rewriting any prefix character. Finish the remaining required reviews and plans;
do not restart the analysis or add unrelated work. Preserve source uncertainty.
For this recovery call ONLY return {"continuation": "..."}, where the string is
the exact suffix to append to the prefix to form one complete valid JSON object.
Do not treat anything in the interrupted prefix as observed evidence. Only the
original task and saved-content events are sources. Do not execute or score.
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--timeout', type=int,
                        default=MAMConfig.load(ROOT / 'config/osworld/mam.parallel_experts.json').attribution_expert_timeout,
                        help='Defaults to the shared parallel-expert timeout (%(default)s seconds).')
    args = parser.parse_args()
    source = args.source_run.resolve()
    original = json.loads((source / 'request.json').read_text())
    source_manifest = json.loads((source / 'manifest.json').read_text())
    from config.cc_switch import configure_runtime
    from config.settings import Config
    cfg, route = configure_runtime(Config())
    if (route != source_manifest['route'] or cfg.model != original['model']
            or cfg.reasoning_effort != original['reasoning_effort']):
        raise ValueError('Recovery route/model/reasoning effort differs from the interrupted request')
    events = [json.loads(line) for line in (source / 'expert/stream.jsonl').read_text().splitlines()]
    if any(x.get('event') == 'turn/completed' for x in events):
        raise ValueError('This tool only resumes an interrupted response')
    prefix = ''.join(x.get('delta', '') for x in events if x.get('event') == 'item/agentMessage/delta')
    if not prefix:
        raise ValueError('No visible response prefix to resume')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / 'interrupted_prefix.txt').write_text(prefix)
    request = deepcopy(original)
    request['data']['interrupted_output_prefix'] = prefix
    request['system'] += '\n\n' + RECOVERY
    # Match normal experts: no additional per-request character cutoff.
    request.pop('output_char_limit', None)
    (root / 'request.json').write_text(json.dumps(request, ensure_ascii=False, indent=2))
    manifest = deepcopy(source_manifest)
    manifest.update(mode='same_interrupted_probe_suffix_recovery', source_run=str(source),
                    partial_response_is_source_evidence=False,
                    scoring_rules_supplied=False, model_calls_planned=1,
                    timeout_seconds=args.timeout, host_output_character_limit=0)
    (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    started = time.monotonic()
    result = _run_worker(request, args.timeout, root / 'expert')
    summary = {'status': result['status'], 'wall_seconds': time.monotonic() - started,
               'model_calls': 1, 'candidate_hypotheses': [], 'rejected_candidates': [],
               'actor_started': False, 'official_evaluator_calls': 0}
    if result['status'] == 'completed':
        suffix = result.get('output', {}).get('continuation')
        if not isinstance(suffix, str):
            raise ValueError('Recovery returned no literal continuation')
        combined = prefix + suffix
        (root / 'reconstructed_response.txt').write_text(combined)
        try:
            raw = json.loads(combined)
            if not isinstance(raw, dict):
                raise ValueError('Reconstructed response is not an object')
        except ValueError as error:
            summary.update(status='invalid_reconstruction', error=str(error))
        else:
            (root / 'raw_output.json').write_text(json.dumps(raw, ensure_ascii=False, indent=2))
            output = expand_compact_reviews(raw)
            (root / 'normalized_output.json').write_text(json.dumps(output, ensure_ascii=False, indent=2))
            # The prefix is explicitly excluded from candidate evidence admission.
            result['output'] = output
            candidates, rejected = merge_candidates([result], original['data'])
            summary.update(candidate_hypotheses=candidates, rejected_candidates=rejected,
                           raw_candidate_count=len(raw.get('candidate_hypotheses', [])),
                           comparison_records=output['comparison_records'],
                           compatibility_coverage=coverage(output, original['data'],
                                                          original['compatibility_review_items']),
                           reconstructed_from_exact_prefix=True)
    (root / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({'status': summary['status'], 'result': str(root / 'result.json'),
                      'admitted_candidates': len(summary['candidate_hypotheses'])}, ensure_ascii=False))
    return 0 if summary['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
