"""Paired offline reports on frozen investigation evidence; execute no actions."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import time

from config.settings import load
from core.actor import Program, parse_turn
from core.verifier_runtime import agentic_verifier_system_for
from llm.client import chat, parse_object
from llm.codex_relay import close
from llm.usage import observe_requests, request_role
from mam.offline import artifact_events, instruction_from_run
from mam.replay import replay_case
from mam.store import atomic_json
from mam.types import MAMConfig
from mam.verifier_policy import REPORT_CONTRACT, assess_report, current_observations


def historical_inspection(run, turn):
    path = run / f'iter_{turn:02d}' / 'verify2.json'
    report = json.loads(path.read_text())
    history = report['transcript']
    # Remove the old conclusion and anything after it. Keep actual investigative
    # observations, including archived Look pixels, without adding future evidence.
    end = next((i for i, message in enumerate(history)
                if message.get('role') == 'assistant'
                and isinstance(parse_turn(message.get('content', '')), Program)
                and parse_turn(message['content']).lang == 'verifier-report'), None)
    if end is None:
        raise ValueError('Cannot locate the historical report publication boundary')
    history = history[:end]
    if not history or history[-1]['role'] != 'user':
        raise ValueError('Inspection must end on an actual observation')
    return report, history, current_observations(history)


def terminal_report(raw):
    action = parse_turn(raw)
    obj = parse_object(raw) or {}
    if isinstance(action, Program) and action.lang == 'verifier-report':
        text = action.code
    elif obj.get('verdict') in {'pass', 'wrong', 'unverified'}:
        text = str(obj.get('findings', ''))
        if isinstance(obj.get('requirement_evidence'), dict):
            from mam.verifier_policy import MARKER
            text += '\n' + MARKER + '\n' + json.dumps(obj['requirement_evidence'])
        return obj['verdict'], text
    else:
        text = raw
    verdicts = re.findall(r'^VERDICT:\s*(PASS|FAIL|UNVERIFIED)\s*$', text, re.M)
    if len(verdicts) != 1:
        raise ValueError('No unambiguous terminal report; no returned action was executed')
    return {'PASS': 'pass', 'FAIL': 'wrong', 'UNVERIFIED': 'unverified'}[verdicts[0]], text


def run_case(case, root, cfg):
    run = Path(case['run'])
    instruction = instruction_from_run(run)
    original, history, witnesses = historical_inspection(run, case['turn'])
    events = [e for e in artifact_events(run, root / 'images') if e['iters'] <= case['turn']]
    if sum(e['kind'] == 'verification' for e in events) != 1:
        raise ValueError('This completion-boundary comparison requires one historical inspection')
    base = agentic_verifier_system_for(cfg.verifier_execution_mode, allow_unverified=True)
    user = ('ORIGINAL TASK:\n' + instruction +
            '\n\nOffline report-only review. The preceding history contains the saved '
            'investigation of this candidate. No new tool or GUI action can be executed. '
            'Use only those observations. Publish one terminal verifier-report action. '
            'If evidence is incomplete, say what targeted check is missing; do not invent '
            'observations or replace the task environment date with the host date.')
    frozen = dict(instruction=instruction, history=history, user=user,
                  systems={'ordinary': base, 'mam': base + '\n' + REPORT_CONTRACT})
    atomic_json(root / 'frozen_input.json', frozen)
    manifest = dict(source_run=str(run.resolve()), cutoff=case['turn'],
                    input_sha256=hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest(),
                    original_report_excluded=True, official_score_used=False,
                    future_evidence_used=False, gui_actions=0, evaluator_calls=0,
                    observation_count=len(witnesses), prefix_events=len(events),
                    scope='full event accounting plus paired report-only completion review',
                    semantic_accuracy_or_repair_benefit_proven=False)
    atomic_json(root / 'manifest.json', manifest)
    responses = {}
    for arm in ('ordinary', 'mam'):
        work = root / arm
        work.mkdir(parents=True, exist_ok=False)
        os.environ['RSIAGENT_CODEX_RELAY_WORKSPACE'] = str(work / 'relay')
        os.environ['CODEX_RELAY_CWD'] = str(work / 'relay')
        requests = []
        started = time.monotonic()
        result = dict(arm=arm, gui_actions=0, evaluator_calls=0)
        print(case['name'] + ' ' + arm + ' report started', flush=True)
        try:
            with observe_requests(requests.append), request_role('offline_verifier_' + arm):
                raw = chat(cfg.model, frozen['systems'][arm], user, history=history,
                           max_tokens=16000, temperature=0.0, reasoning_effort='high')
            result['raw_response'] = raw
            verdict, text = terminal_report(raw)
            result.update(status='completed', raw_verdict=verdict, report=text)
            if arm == 'mam':
                result['assessment'] = assess_report(instruction, verdict, text, witnesses)
                result['verdict'] = result['assessment']['verdict']
            else:
                result['verdict'] = verdict
        except Exception as error:
            result.update(status='error', error_type=type(error).__name__, error=str(error))
        finally:
            close()
            result.update(seconds=time.monotonic() - started, requests=requests)
            atomic_json(work / 'response.json', result)
        responses[arm] = result
        replay_events = [dict(e) for e in events]
        if result['status'] == 'completed':
            final = next(e for e in replay_events if e['kind'] == 'verification')
            final.update(verdict=result['verdict'], findings=result['report'])
            if arm == 'mam':
                final['requirement_evidence'] = result['assessment']
        atomic_json(work / 'report_status.json', dict(report_generation_status=result['status'],
                    replay_uses_historical_fallback=result['status'] != 'completed'))
        path = work / 'events.jsonl'
        path.write_text(''.join(json.dumps({'event': e}, ensure_ascii=False) + '\n'
                                for e in replay_events))
        policy = replace(MAMConfig.load('config/osworld/mam.evidence.json'),
                         progress_parse_reports=False, evolution_enabled=False,
                         evidence_aware_verifier=arm == 'mam')
        summary = replay_case(dict(name=case['name'], instruction=instruction,
                                   events=str(path), cutoff_iters=case['turn']),
                              work / 'replay', policy, cfg, controller_feedback=True)
        print(case['name'] + ' ' + arm + ' ' + result['status'] + ' ' +
              str(result.get('verdict')), flush=True)
        responses[arm]['controller_decisions'] = summary['controller_decisions']
    result = dict(manifest=manifest, historical_verdict=original['verdict'], arms=responses,
                  report_only=True, actor_received_feedback=False, actor_repair_executed=False,
                  historical_new_contract_missing='requirement_evidence' not in original)
    atomic_json(root / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--actor-config', required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(RSIAGENT_LLM_BACKEND='codex_relay', RSIAGENT_CODEX_MODEL='gpt-6-sol',
                      OSWORLD_ROOT='/home/lzl/OSWorld-V2', CODEX_RELAY_DISABLE_HOST_TOOLS='1',
                      CODEX_RELAY_DISABLE_APPS='1', RSIAGENT_CODEX_TIMEOUT='180')
    cfg = load(args.actor_config)
    cases = json.loads(args.manifest.read_text())['cases']
    results = []
    for case in cases:
        results.append(run_case(case, args.output / case['name'], cfg))
        atomic_json(args.output / 'summary.json', dict(runs=results,
                    complete=len(results) == len(cases), official_score_used=False,
                    future_evidence_used=False, gui_actions=0, evaluator_calls=0,
                    repair_or_score_improvement_proven=False))


if __name__ == '__main__':
    main()
