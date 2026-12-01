#!/usr/bin/env python3
"""Independent offline router. Default: prepare inputs without calling a model."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mam.failure_signal_router import (SIGNAL_PROMPT, prepare_signal_input,
    validate_signals, decide_route, start_recovery)
from mam.store import atomic_json


def run(bundle_path, context_path, output, cutoff_iteration, *, live=False,
        signals_path=None, model='gpt-6.1-sol'):
    if live and signals_path is not None:
        raise ValueError('Choose a live call or saved signals, not both')
    out = Path(output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new output directory')
    bundle = json.loads(Path(bundle_path).read_text())
    context = json.loads(Path(context_path).read_text())
    packet, boundary = prepare_signal_input(bundle, context, cutoff_iteration)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'model_input.json', packet)
    atomic_json(out / 'input_boundary.json', boundary)
    (out / 'prompt.txt').write_text(SIGNAL_PROMPT)
    status = dict(status='PREPARED', model_calls=0, actor_executed=False,
        evaluator_executed=False, task_ids_supplied_to_model=False,
        model_input_chars=len(json.dumps(packet, ensure_ascii=False)),
        preparation_errors=len(boundary['preparation_errors']))
    atomic_json(out / 'execution.json', status)
    if not live and signals_path is None:
        return status
    started = time.monotonic()
    if live:
        workspace = out / 'empty_workspace'
        workspace.mkdir()
        env = dict(CODEX_RELAY_CWD=str(workspace),
            RSIAGENT_CODEX_RELAY_WORKSPACE=str(out / 'model_transport'),
            CODEX_RELAY_DISABLE_HOST_TOOLS='1', CODEX_RELAY_DISABLE_APPS='1')
        old = {key: os.environ.get(key) for key in env}
        os.environ.update(env)
        try:
            from tools.run_requirement_ledger_shadow import ModelJSON
            status.update(status='EXTRACTING_SIGNALS', model_calls=1)
            atomic_json(out / 'execution.json', status)
            raw = ModelJSON(model, 'codex_relay', [])(SIGNAL_PROMPT, packet, 'failure_signal_extraction')
        except Exception as exc:
            # A transport failure is an unknown signal set, not task failure.
            raw = {}
            status['model_error'] = dict(type=type(exc).__name__, message=str(exc))
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    else:
        raw = json.loads(Path(signals_path).read_text())
        status['mode'] = 'VALIDATE_SAVED_SIGNALS'
    atomic_json(out / 'raw_signals.json', raw)
    signals, errors = validate_signals(raw, bundle, packet)
    decision = decide_route(signals)
    decision['input_boundary_sha256'] = boundary['packet_sha256']
    atomic_json(out / 'validated_signals.json', signals)
    atomic_json(out / 'validation_errors.json', errors)
    atomic_json(out / 'decision.json', decision)
    atomic_json(out / 'recovery_state.json', start_recovery(decision))
    status.update(status='ROUTED_WITH_UNCERTAINTY' if errors else 'ROUTED',
        route=decision['route'], rule=decision['rule'],
        validation_errors=len(errors), seconds=time.monotonic() - started,
        signal_semantics_independently_verified=False,
        model_seconds_not_instrumented_separately=True)
    atomic_json(out / 'execution.json', status)
    return status


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('context', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--cutoff-iteration', type=int, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--live', action='store_true')
    mode.add_argument('--signals-json', type=Path)
    p.add_argument('--model', default='gpt-6.1-sol')
    a = p.parse_args()
    print(json.dumps(run(a.bundle, a.context, a.output, a.cutoff_iteration,
        live=a.live, signals_path=a.signals_json, model=a.model), ensure_ascii=False))
