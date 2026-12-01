"""Replay archived attribution inputs with UNKNOWN inspection leads added only.

Attribution-only test: no Actor, grader, new asset extraction, or old repair
candidate is supplied. Uses the existing four-expert adapter and merge pipeline.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.attribution import source_only_attribution_input
from mam.budget import BudgetController
from mam.expert_attribution import ExpertAttributionAdapter
from mam.inspection_recovery_router import plan_recovery, attribution_event
from mam.store import atomic_json
from mam.types import MAMConfig


def read(path):
    return json.loads(Path(path).read_text())


def prepare(task, output):
    hierarchy = ROOT / 'runtime_runs/t029_t076_hierarchical_evidence_trial_20261104' / task
    source = (ROOT / 'runtime_runs/t029_09697_blind_attribution_20261020/requests/request_01.json'
              if task == 't029' else ROOT / 'runtime_runs/t076_object_dimension_blind_parallel_1_20261026/evidence.json')
    archived = read(source)
    base = source_only_attribution_input(archived.get('data', archived))
    tree = read(hierarchy / 'check_generation/check_tree.json')
    bundle = read(hierarchy / 'evidence_bundle.json')
    scores = {row['id']: row for row in read(hierarchy / 'scoring/field_results.json')}
    unknown = []
    by_id = {}
    for group in tree['groups']:
        for subgroup in group['subgroups']:
            for item in subgroup['items']:
                item['assessment'] = {**item.get('assessment', {}), **scores[item['id']]}
                by_id[item['id']] = item
                if item['assessment']['state'] == 'UNKNOWN':
                    unknown.append(item['id'])
    plan = plan_recovery(bundle, tree, focus_check_ids=unknown)
    if plan['route'] != 'AMA' or set(plan['attribution_check_ids']) != set(unknown):
        raise ValueError('UNKNOWN checks did not all reach attribution')
    event = attribution_event(plan, iters=max(e.get('iters', 0) for e in base['events']) + 1,
                              remaining=500)
    # Keep the previous source corpus unchanged. New quotations from the
    # inspection bundle must not turn this into an additional-evidence trial.
    event['inspection_source_observations'] = []
    for lead in event['inspection_leads']:
        item = by_id[lead['check_id']]
        assessment = item['assessment']
        if len(assessment.get('hypotheses', {})) != 2:
            raise ValueError('Saved paired hypotheses are missing')
        lead.update(scope=item.get('scope'), hypotheses=assessment.get('hypotheses', {}),
                    support=assessment.get('comprehensive_support', 0),
                    counter_support=assessment.get('comprehensive_refutation', 0),
                    uncertainty_reason=assessment.get('reason', ''))
    enriched = deepcopy(base)
    enriched['events'].append(event)
    without_new_event = deepcopy(enriched)
    without_new_event['events'].pop()
    assert without_new_event == base
    atomic_json(output / 'base_input.json', base)
    atomic_json(output / 'input_with_unknown.json', enriched)
    atomic_json(output / 'routing_plan.json', plan)
    atomic_json(output / 'input_audit.json', dict(
        original_input=str(source), original_sha256=sha256(source.read_bytes()).hexdigest(),
        original_events=len(base['events']), added_events=1, unknown_check_count=len(unknown),
        new_source_observations=0, original_input_unchanged=True,
        only_added_input='UNKNOWN check judgments, paired hypotheses, existing scores and uncertainty reasons',
        new_assets_read=False, old_candidates_supplied=False, repair_outcomes_supplied=False,
        actor_calls=0, grader_calls=0,
        input_characters=len(json.dumps(enriched, ensure_ascii=False)),
        historical_analyzer='legacy attribution' if task == 't029' else 'four experts',
        limitation='Current prompts and backend are used; historical candidate reproduction is not guaranteed.'))
    print('PREPARED', task, len(unknown), 'UNKNOWN checks', flush=True)
    return enriched


def run_case(task, packet, output, actor, timeout):
    settings = MAMConfig(attribution_mode='parallel_experts', attribution_expert_timeout=timeout,
                         attribution_compatibility_expert_enabled=False)
    budget = BudgetController(settings)
    started = time.monotonic()
    adapter = ExpertAttributionAdapter(actor.model, actor, budget, settings=settings,
                                       archive_root=output / 'four_experts')
    try:
        _, attribution, queue = adapter.analyze(packet)
        atomic_json(output / 'attribution.json', attribution)
        atomic_json(output / 'queue.json', queue)
        result = dict(task=task, status='COMPLETE', candidates=len(queue),
                      attribution_status=attribution.get('attribution_status'),
                      expert_analysis=attribution.get('expert_analysis'),
                      seconds=time.monotonic() - started, budget=budget.summary())
    except Exception as exc:
        result = dict(task=task, status='ERROR', error_type=type(exc).__name__, error=str(exc),
                      seconds=time.monotonic() - started, budget=budget.summary())
    atomic_json(output / 'execution.json', result)
    print('FINISHED', task, result['status'], round(result['seconds'], 2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--cases', nargs='+', choices=['t029','t076'],default=['t029','t076'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    workspace = args.output.resolve() / 'empty_model_workspace'
    workspace.mkdir()
    os.environ.update(RSIAGENT_LLM_BACKEND='codex_relay', CODEX_RELAY_CWD=str(workspace),
                      CODEX_RELAY_DISABLE_HOST_TOOLS='1', CODEX_RELAY_DISABLE_APPS='1')
    packets = {task: prepare(task, args.output / task) for task in args.cases}
    if not args.execute:
        return
    from config.cc_switch import configure_runtime
    from config.settings import Config
    actor, route = configure_runtime(Config())
    atomic_json(args.output / 'experiment.json', dict(
        status='RUNNING', model=actor.model, reasoning_effort=actor.reasoning_effort,
        provider=route.get('provider_name'), case_parallelism=min(2,len(packets)), experts_per_case=4,
        actor_started=False, grader_started=False, candidate_generation_only=True))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run_case, task, packet, args.output / task, actor, args.timeout)
                for task, packet in packets.items()]
        results = [job.result() for job in as_completed(jobs)]
    atomic_json(args.output / 'results.json', results)


if __name__ == '__main__':
    main()
