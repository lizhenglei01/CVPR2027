"""Prefix-only policy comparison. Never load a result.json or run a GUI action."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

from mam.adapters import ModelAdapter
from mam.budget import BudgetController
from mam.monitor import OnlineMonitor
from mam.progress import ProgressTracker
from mam.store import atomic_json
from mam.types import MAMConfig
from llm.usage import observe_requests


class CachedExtractor:
    def __init__(self, model, budget, cache, live):
        self.model, self.budget, self.cache, self.live = model, budget, cache, live
        self.live_calls = 0

    def json(self, system, data, role):
        key = hashlib.sha256(json.dumps(dict(system=system, data=data), sort_keys=True).encode()).hexdigest()
        path = self.cache / (key + '.json')
        if path.exists():
            cached = json.loads(path.read_text())
            if cached['prefix_sha256'] != key:
                raise ValueError('Cached extraction does not match this exact prefix')
            self.budget.charge_call()
            return cached['response']
        if not self.live:
            raise ValueError('No cached extraction for this prefix; no live call was made')
        self.live_calls += 1
        response = self.model.json(system, data, role)
        atomic_json(path, dict(prefix_sha256=key, response=response,
                               scope='report_field_extraction_only'))
        return response


def replay_case(case, root, config, actor_config, live=False, cache=None, validate_candidates=False,
                controller_feedback=False):
    root.mkdir(parents=True, exist_ok=True)
    legacy = OnlineMonitor(MAMConfig())
    modern = OnlineMonitor(config)
    budget = BudgetController(config)
    model = ModelAdapter(config.model or actor_config.model, actor_config, budget)
    extractor = CachedExtractor(model, budget, cache or root / 'extraction_cache', live)
    tracker = ProgressTracker(case['instruction'], config, root, extractor, budget)
    controller = None
    if controller_feedback and not validate_candidates:
        config = replace(config, evolution_enabled=False)
    if validate_candidates or controller_feedback:
        from mam.controller import Controller
        controller = Controller(case['instruction'], None, actor_config, root / 'pipeline', config,
                                offline_validation_only=True)
        controller.budget = budget
        controller.model = model
        controller.memory.model = model
        controller.skill.model = model
        controller.progress = tracker
    legacy_alarms, modern_alarms, requests, reviews, decisions = [], [], [], [], []
    verification_count = structured_count = 0
    prefix_hash = hashlib.sha256()
    count = 0
    started = time.monotonic()
    # Read chronologically, streaming: no future rows are provided to either policy.
    with Path(case['events']).open() as stream, observe_requests(requests.append):
        for line in stream:
            row = json.loads(line)
            event = row.get('event', {})
            if not event.get('kind'):
                continue
            if event['iters'] > case.get('cutoff_iters', float('inf')):
                break
            event = {key: value for key, value in event.items()
                     if key in {'kind', 'iters', 'remaining', 'code', 'stdout', 'infra_fail',
                                'observation', 'path', 'question', 'image_paths', 'verdict', 'findings',
                                'doubts', 'items', 'status', 'timestamp', 'exit_code',
                                'requirement_evidence', 'goal_annotations', 'action_event_id',
                                'artifact_changes'}}
            if event['kind'] == 'verification':
                verification_count += 1
                structured_count += isinstance(event.get('requirement_evidence'), dict)
            count += 1
            prefix_hash.update(json.dumps(event, sort_keys=True).encode())
            old = legacy.observe(event)
            if old:
                legacy_alarms.append(dict(iters=event['iters'], trigger=old))
            if controller:
                decision = controller(event)
                if event['kind'] == 'verification' or decision.get('feedback') or decision.get('reason'):
                    decisions.append(dict(iters=event['iters'], event_kind=event['kind'],
                                          decision=decision, prefix_events=count,
                                          prefix_sha256=prefix_hash.hexdigest(),
                                          feedback_delivered_to_actor=False))
                review = tracker.last_review
            else:
                review = tracker.observe(event)
            trigger = modern.observe(event, review)
            request_evidence = event['kind'] == 'verification' and (
                event.get('verdict') == 'unverified'
                or (review['request_evidence'] and not review['goal_ids']
                    and not review.get('fallback_diagnosis')))
            gap = trigger == 'pass_with_explicit_evidence_gap'
            if event['kind'] == 'verification' or trigger:
                reviews.append(dict(iters=event['iters'], trigger=trigger, review=review,
                    prefix_sha256=prefix_hash.hexdigest(), prefix_events=count,
                    action='REQUEST_EVIDENCE' if request_evidence or gap else
                           'DIAGNOSE' if trigger else 'CONTINUE'))
            if trigger and not request_evidence and not gap:
                modern_alarms.append(dict(iters=event['iters'], trigger=trigger,
                                         goal_ids=review['goal_ids']))
                tracker.ledger.mark_diagnosed(review['goal_ids'], event['iters'])
            atomic_json(root / 'replay_progress.json', dict(events=count, iters=event['iters'],
                legacy_alarms=legacy_alarms, new_diagnosis_candidates=modern_alarms,
                parser_live_calls=extractor.live_calls))
    pipeline_events = []
    if controller:
        controller.save()
        pipeline_events = [json.loads(line) for line in
                           (controller.store.root / 'events.jsonl').read_text().splitlines()
                           if json.loads(line)['kind'] != 'observation']
    summary = dict(case=case['name'], source=str(case['events']), prefix_events=count,
        source_prefix_sha256=prefix_hash.hexdigest(), legacy_alarms=legacy_alarms,
        new_diagnosis_candidates=modern_alarms, risk_reviews=reviews,
        parser=tracker.summary(), transport_requests=requests,
        actual_additional_model_calls=len(requests),
        progress_live_calls=extractor.live_calls,
        known_input_tokens=sum(r['input_tokens'] or 0 for r in requests),
        known_output_tokens=sum(r['output_tokens'] or 0 for r in requests),
        token_usage_complete=all(r['input_tokens'] is not None and r['output_tokens'] is not None
                                 for r in requests) if requests else None,
        elapsed_seconds=time.monotonic()-started,
        candidate_validation_enabled=validate_candidates, pipeline_events=pipeline_events,
        controller_feedback_enabled=controller_feedback, controller_decisions=decisions,
        verification_events=verification_count, structured_verification_events=structured_count,
        evidence_contract_replay_supported=verification_count > 0 and structured_count == verification_count,
        goal_accounting=tracker.ledger.snapshot(),
        mam_calls_including_cache_replay=budget.calls,
        trigger_precision=None, false_intervention_rate=None, detection_delay=None,
        metric_limits='No independent key-error labels or counterfactual interventions; '
                      'candidate alarms are not measured repair gains or false intervention rates.',
        online_evaluator_calls=0, gui_actions=0, intervention_executed=False)
    atomic_json(root / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', default='config/osworld/mam.v11.json')
    parser.add_argument('--actor-config', required=True)
    parser.add_argument('--extract-live', action='store_true')
    parser.add_argument('--cache-root', type=Path)
    parser.add_argument('--validate-candidates', action='store_true')
    parser.add_argument('--controller-feedback', action='store_true',
                        help='Replay Controller feedback without installing components or running Actor')
    args = parser.parse_args()
    from config.settings import load
    actor = load(args.actor_config)
    config = MAMConfig.load(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.manifest.read_text())['cases']
    results = []
    for case in cases:
        print('Replaying ' + case['name'], flush=True)
        work = args.output / case['name']
        os.environ.setdefault('RSIAGENT_LLM_BACKEND', 'codex_relay')
        os.environ.setdefault('RSIAGENT_CODEX_MODEL', 'gpt-6-sol')
        os.environ.setdefault('OSWORLD_ROOT', '/home/lzl/OSWorld-V2')
        os.environ.setdefault('CODEX_RELAY_DISABLE_HOST_TOOLS', '1')
        os.environ.setdefault('CODEX_RELAY_DISABLE_APPS', '1')
        os.environ.setdefault('RSIAGENT_CODEX_RELAY_WORKSPACE', str(args.output.resolve()/'relay'))
        os.environ.setdefault('CODEX_RELAY_CWD', str(args.output.resolve()/'relay'))
        os.environ.setdefault('RSIAGENT_CODEX_TIMEOUT', '180')
        cache = args.cache_root / case['name'] / 'extraction_cache' if args.cache_root else None
        result = replay_case(case, work, config, actor, args.extract_live, cache,
                             args.validate_candidates, args.controller_feedback)
        results.append(result)
        atomic_json(args.output / 'summary.json', dict(runs=results, complete=len(results)==len(cases),
            policy=config.trigger_policy, official_score_used=False, future_evidence_used=False,
            precision_and_causal_benefit_unmeasured=True))
        print(json.dumps(dict(case=case['name'], old=result['legacy_alarms'],
                              new=result['new_diagnosis_candidates'],
                              calls=result['actual_additional_model_calls'])), flush=True)


if __name__ == '__main__':
    main()
