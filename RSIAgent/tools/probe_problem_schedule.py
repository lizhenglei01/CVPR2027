#!/usr/bin/env python3
"""Replay an archived admitted queue through the opt-in scheduler only.

No attribution, Router, Actor, VM, or evaluator is run. Inputs are read-only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from config.cc_switch import configure_runtime
    from config.settings import Config
    from llm.usage import observe_requests
    from llm.codex_relay import close
    from mam.budget import BudgetController
    from mam.expert_attribution import ExpertAttributionAdapter
    from mam.attribution import candidate_validation_queue
    from mam.problem_schedule import rank_scheduled_queue
    from mam.store import atomic_json
    from mam.types import MAMConfig

    rows = json.loads(args.queue.read_text())
    packet = json.loads(args.evidence.read_text())
    os.environ.update(RSIAGENT_CODEX_RELAY_WORKSPACE=str(args.output / 'relay'),
                      RSIAGENT_RUN_ID=args.output.name,
                      CODEX_RELAY_DISABLE_HOST_TOOLS='1', CODEX_RELAY_DISABLE_APPS='1')
    cfg, route = configure_runtime(Config())
    settings = MAMConfig(attribution_mode='parallel_experts')
    budget = BudgetController(settings)
    adapter = ExpertAttributionAdapter(cfg.model, cfg, budget, settings=settings,
                                       archive_root=args.output / 'unused')
    atomic_json(args.output / 'manifest.json', {
        'source_queue': str(args.queue.resolve()),
        'source_queue_sha256': hashlib.sha256(args.queue.read_bytes()).hexdigest(),
        'source_evidence': str(args.evidence.resolve()),
        'source_evidence_sha256': hashlib.sha256(args.evidence.read_bytes()).hexdigest(),
        'route': route, 'attribution_calls': 0, 'actor_or_vm_started': False,
        'evaluator_calls': 0, 'hidden_score_details_supplied': False,
        'scheduler_sha256': hashlib.sha256((ROOT/'mam/problem_schedule.py').read_bytes()).hexdigest()})
    started = time.monotonic()
    try:
        with observe_requests(budget.record):
            prepared, audit = adapter._schedule(rows, packet, args.output)
        native = candidate_validation_queue({'candidate_hypotheses': prepared}, [], data=packet)
        queue = rank_scheduled_queue(native)
        atomic_json(args.output / 'queue_before.json', rows)
        atomic_json(args.output / 'queue_after.json', queue)
        result = {'candidate_count': len(queue), 'audit': audit,
                  'elapsed_seconds': time.monotonic() - started, 'budget': budget.summary()}
        atomic_json(args.output / 'result.json', result)
        print(json.dumps({'candidate_count': len(queue), 'groups': len(audit.get('groups', [])),
                          'elapsed_seconds': result['elapsed_seconds'],
                          'status': audit['status']}, ensure_ascii=False), flush=True)
    finally:
        close()


if __name__ == '__main__':
    main()
