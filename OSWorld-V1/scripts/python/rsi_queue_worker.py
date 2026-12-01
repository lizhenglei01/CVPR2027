"""Run the existing RSI entrypoint with a shared role-turn watchdog."""
import argparse
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--deadline', type=float,
                        help='optional task wall deadline; omit for round-only runs')
    parser.add_argument('--rounds', type=int, default=500)
    args, task_args = parser.parse_known_args()
    root = args.run_dir.resolve()
    progress = {'pid': os.getpid(), 'actor_rounds': 0, 'verifier_rounds': 0,
                'total_rounds': 0, 'status': 'running', 'started_at': time.time()}
    progress_path = root / 'worker.json'

    def persist():
        progress['updated_at'] = time.time()
        atomic_json(progress_path, progress)

    def stop(reason, code):
        progress['status'] = reason
        persist()
        raise SystemExit(code)

    persist()
    signal.signal(signal.SIGALRM, lambda *_: stop('timeout', 124))
    if args.deadline is not None:
        signal.setitimer(signal.ITIMER_REAL, max(.001, args.deadline - time.time()))
    sys.path.insert(0, os.environ['RSIAGENT_ROOT'])
    sys.path.insert(0, os.environ['OSWORLD_ROOT'])
    if args.deadline is None:
        os.environ.pop('RSIAGENT_AGENT_DEADLINE', None)
        os.environ['RSIAGENT_NO_TIME_LIMIT'] = '1'
    else:
        os.environ['RSIAGENT_AGENT_DEADLINE'] = str(args.deadline)
        os.environ.pop('RSIAGENT_NO_TIME_LIMIT', None)
    os.environ['RSIAGENT_TOTAL_ROUND_LIMIT'] = str(args.rounds)
    from core.trace import ArtifactSink

    original_save = ArtifactSink.save_turn
    original_grading = ArtifactSink.save_grading_state

    def save_turn(sink, n, text):
        original_save(sink, n, text)
        role = 'verifier' if 'verifier_agent' in Path(sink.root).parts else 'actor'
        progress[role + '_rounds'] += 1
        progress['total_rounds'] += 1
        progress['last_role'] = role
        persist()

    def save_grading_state(sink, payload):
        original_grading(sink, payload)
        progress['status'] = 'grading'
        progress['grading_status'] = payload['status']
        if payload.get('agent_status'):
            progress['agent_status'] = payload['agent_status']
        persist()

    ArtifactSink.save_turn = save_turn
    ArtifactSink.save_grading_state = save_grading_state
    sys.argv = ['benchmarks.osworld.task'] + task_args
    try:
        runpy.run_module('benchmarks.osworld.task', run_name='__main__')
    except SystemExit as exc:
        progress['exit_code'] = exc.code if isinstance(exc.code, int) else 1
        raise
    except BaseException as exc:
        progress['exit_code'] = 1
        progress['error_type'] = type(exc).__name__
        progress['error'] = str(exc)[:2000]
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        progress.setdefault('exit_code', 0)
        if progress['status'] == 'running':
            progress['status'] = 'exited'
        elif progress['status'] == 'grading' and progress.get('grading_status') == 'complete':
            progress['status'] = 'scored'
        persist()


if __name__ == '__main__':
    main()
