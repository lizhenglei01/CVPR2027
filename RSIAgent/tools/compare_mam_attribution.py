"""Offline attribution-only comparison; no Actor, VM, scoring or evolution.

Without --execute, archive the three prompt/input configurations without making
model calls. Input must be a saved formal instruction/events packet (or the data
member of an archived request), not a hand-written failure summary.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.usage import observe_requests
from mam.adapters import ModelAdapter
from mam.attribution import candidate_validation_queue, source_only_attribution_input
from mam.budget import BudgetController
from mam.expert_attribution import (EXPERTS, OPTIONAL_EXPERTS, ExpertAttributionAdapter, digest,
                                    expert_prompt, prepare_evidence)
from mam.store import atomic_json
from mam.types import MAMConfig


def load_input(path):
    document = json.loads(Path(path).read_text())
    if isinstance(document, dict) and isinstance(document.get('data'), dict):
        document = document['data']
    if (not isinstance(document, dict) or not isinstance(document.get('instruction'), str)
            or not document['instruction'].strip() or not isinstance(document.get('events'), list)):
        raise ValueError('Input must contain the original instruction and formal events list')
    return source_only_attribution_input(document)


def legacy_prompt():
    class Captured(Exception):
        pass
    found = []
    model = ModelAdapter('not-called', None, None)
    def capture(system, data, role):
        found.append(system)
        raise Captured()
    model.json = capture
    try:
        model.route_attribution('', {'instruction': 'Prompt capture only.', 'events': []})
    except Captured:
        return found[0]
    raise RuntimeError('Legacy prompt capture did not intercept the model boundary')


class StageComplete(Exception):
    def __init__(self, attribution):
        self.attribution = attribution


class LegacyAttributionOnly(ModelAdapter):
    """Run original analysis/guards, stopping before any Router request."""
    def __init__(self, *args, root, **kwargs):
        super().__init__(*args, **kwargs)
        self.root = root
        self.requests = 0

    def json(self, system, data, role):
        if role == 'mam_router':
            raise StageComplete(data['attribution'])
        self.requests += 1
        atomic_json(self.root / f'request_{self.requests:03d}.json',
                    {'system': system, 'data': data, 'role': role})
        output = super().json(system, data, role)
        atomic_json(self.root / f'response_{self.requests:03d}.json', output)
        return output

    def classify_candidate_hypothesis(self, data, attribution, queue):
        raise StageComplete(attribution)

    def classify_supported_attribution(self, data, attribution):
        raise StageComplete(attribution)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output')
    parser.add_argument('--modes', nargs='+', choices=['legacy', 'compact_single', 'parallel_experts'],
                        default=['legacy', 'compact_single', 'parallel_experts'])
    parser.add_argument('--execute', action='store_true', help='Make real attribution model calls')
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--compatibility-expert', action='store_true',
                        help='Include the optional fifth expert in parallel_experts only')
    args = parser.parse_args(argv)
    if args.timeout < 1 or len(set(args.modes)) != len(args.modes):
        parser.error('Timeout must be positive and modes must not repeat')
    if args.compatibility_expert and 'parallel_experts' not in args.modes:
        parser.error('--compatibility-expert requires parallel_experts in --modes')
    packet = load_input(args.input)
    root = (Path(args.output) if args.output else Path.cwd() / (
        'mam_attribution_compare_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]))
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    prompt = legacy_prompt()
    actor = SimpleNamespace(reasoning_effort='high')
    model_name = 'gpt-6.1-sol'
    route_metadata = None
    if args.execute:
        from config.cc_switch import configure_runtime
        from config.settings import Config
        actor, route = configure_runtime(Config())
        model_name = actor.model
        route_metadata = route
    manifest = {'source': str(Path(args.input).resolve()),
                'source_sha256': hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
                'evidence_sha256': digest(packet), 'event_count': len(packet['events']),
                'executed': args.execute, 'modes': args.modes, 'route': route_metadata,
                'compatibility_expert_enabled': args.compatibility_expert,
                'legacy_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                'vm_started': False, 'actor_started': False, 'router_called': False,
                'official_evaluator_calls': 0, 'evolution_performed': False,
                'image_policy': 'latest visual event, identical to legacy',
                'evidence_policy': 'same complete formal source-filtered history; no manual event selection',
                'ground_truth_supplied': False,
                'quality_metrics': 'not inferred from candidate counts; requires independent adjudication'}
    atomic_json(root / 'manifest.json', manifest)
    atomic_json(root / 'evidence.json', packet)
    rows = []
    for mode in args.modes:
        folder = root / mode
        folder.mkdir()
        selected_experts = EXPERTS + (OPTIONAL_EXPERTS if args.compatibility_expert else ())
        identities = ('legacy',) if mode == 'legacy' else (
            selected_experts if mode == 'parallel_experts' else ('compact_single',))
        prompts = {identity: prompt if identity == 'legacy' else expert_prompt(identity)
                   for identity in identities}
        atomic_json(folder / 'prepared.json', {
            'mode': mode, 'prompts': prompts, 'evidence_sha256': digest(packet),
            'expert_packet_sha256': digest(prepare_evidence(packet)) if mode != 'legacy' else None,
            'system_characters': {key: len(value) for key, value in prompts.items()}})
        row = {'mode': mode, 'status': 'prepared',
               'system_characters': {key: len(value) for key, value in prompts.items()}}
        if args.execute:
            settings = MAMConfig(attribution_mode=mode, attribution_expert_timeout=args.timeout,
                attribution_compatibility_expert_enabled=(
                    args.compatibility_expert and mode == 'parallel_experts'))
            budget = BudgetController(settings)
            started = time.monotonic()
            try:
                with observe_requests(budget.record):
                    if mode == 'legacy':
                        adapter = LegacyAttributionOnly(model_name, actor, budget, root=folder)
                        try:
                            _, attribution = adapter.route_attribution('Do not classify.', deepcopy(packet))
                        except StageComplete as completed:
                            attribution = completed.attribution
                        queue = candidate_validation_queue(attribution,
                            packet.get('candidate_validation_history', []), data=packet)
                    else:
                        adapter = ExpertAttributionAdapter(model_name, actor, budget,
                            settings=settings, archive_root=folder)
                        _, attribution, queue = adapter.analyze(deepcopy(packet))
                atomic_json(folder / 'attribution.json', attribution)
                atomic_json(folder / 'queue.json', queue)
                row.update(status='completed', admitted_candidates=len(queue),
                           candidate_accuracy=None, missed_causes=None,
                           coverage_complete=attribution.get('expert_analysis', {}).get('coverage_complete'))
            except Exception as error:
                row.update(status='error', error_type=type(error).__name__, error=str(error))
            row.update(wall_seconds=time.monotonic() - started, budget=budget.summary())
        rows.append(row)
        atomic_json(root / 'comparison.json', rows)
    print(json.dumps({'output': str(root), 'executed': args.execute, 'results': rows}, ensure_ascii=False))
    return 0 if all(row['status'] in ('prepared', 'completed') for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
