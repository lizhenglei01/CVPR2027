"""Persistent RSI queue with configurable concurrency and benchmark reporting."""
import csv
import argparse
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request
import uuid

import docker
import psutil

from rsi_queue_worker import atomic_json

RSI = Path('/mnt/docker_disk/tmp/data/RSIAgent')
OSWORLD = Path('/home/lzl/OSWorld-V2')
PYTHON = OSWORLD / '.venv/bin/python'
WORKER = Path(__file__).with_name('rsi_queue_worker.py').resolve()
BASE_CONFIG = RSI / 'results/osworld_v2/task_012/rsi_codex_relay_host_tools_off_20261009/actor_config.yaml'
RUNTIME = Path('/mnt/docker_disk/tmp/data/OSWorld-V1/runtime_runs')
TERMINAL = {'scored', 'timeout', 'round_limit', 'infra_error', 'unscored', 'launch_interrupted'}
SCORE_THRESHOLD = 0.8
BENCHMARK_TASKS = tuple(f'task_{number:03d}' for number in (
    1, 2, 3, 4, 5, 7, 8, 10, 12, 13, 15, 18, 19, 20, 21,
    22, 24, 25, 26, 28, 29, 30, 31, 34, 35, 38, 40, 42, 43, 44,
    45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 56, 57, 58, 59, 60,
    61, 63, 64, 65, 66, 67, 68, 69, 70, 72, 73, 76, 77, 79, 80,
    81, 82, 84, 85, 87, 88, 89, 90, 91, 92, 93, 94, 98, 100, 101,
    102, 103, 104, 105, 106, 107, 108,
))


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def process_alive(job):
    try:
        p = psutil.Process(job['pid'])
        return (p.status() != psutil.STATUS_ZOMBIE
                and abs(p.create_time() - job['process_started_at']) < .1)
    except (psutil.Error, KeyError):
        return False


def running_tasks():
    tasks = []
    for p in psutil.process_iter(['pid', 'cmdline', 'create_time', 'status']):
        try:
            args = p.info['cmdline'] or []
            if p.info['status'] == psutil.STATUS_ZOMBIE:
                continue
            if not ('benchmarks.osworld.task' in args or str(WORKER) in args):
                continue
            task = next((a for a in args if a.startswith('task_') and a[5:].isdigit()), None)
            if task:
                tasks.append({'pid': p.pid, 'process_started_at': p.create_time(),
                              'task': task, 'argv': args, 'env': p.environ()})
        except psutil.Error:
            continue
    return tasks


def tail(path, length=10000):
    try:
        with Path(path).open('rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - length))
            return f.read().decode(errors='replace')
    except OSError:
        return ''


def finish_status(job):
    result = read_json(job['result_path'])
    score = result.get('score')
    if (result.get('task') == job['task'] and isinstance(score, (float, int))
            and not isinstance(score, bool) and math.isfinite(score)):
        job['score'] = score
        job['official_result'] = result
        job['grading_status'] = 'scored'
        return 'scored'
    progress = read_json(Path(job['run_dir']) / 'worker.json')
    job['grading_status'] = 'not_scored'
    if progress.get('status') in {'timeout', 'round_limit'}:
        return progress['status']
    if job.get('stop_reason'):
        return job['stop_reason']
    log_tail = tail(job['log_path'])
    job['failure_detail'] = progress.get('error') or log_tail[-3000:]
    if read_json(Path(job['result_path']).with_name('grading.json')).get('status') in {'blocked', 'pending'}:
        job['grading_status'] = 'evaluation_failed'
    if 'Traceback' in log_tail or progress.get('error_type') or progress.get('exit_code', 0):
        return 'infra_error'
    return 'unscored'


def make_job(task, run_dir, tag, port, started, result_path=None):
    return {'task': task, 'run_dir': str(run_dir), 'tag': tag, 'port': port,
            'started_at': started, 'status': 'reserved', 'score': None,
            'grading_status': 'not_scored', 'log_path': str(run_dir / 'run.log'),
            'result_path': str(result_path or run_dir / 'artifacts' / task / ('seed0_' + tag)) + '/result.json',
            'container_ids': []}


def benchmark_results(baseline=None, jobs=None, task_scope=None):
    """Select each task's highest valid official score across all attempts."""
    output = {}
    baseline = baseline or {}
    jobs = jobs or {}
    for task in BENCHMARK_TASKS if task_scope is None else task_scope:
        files = set()
        for root in (RSI / 'results' / task, RSI / 'results/osworld_v2' / task):
            if root.exists():
                files.update(root.glob('**/result.json'))
        job = jobs.get(task, {})
        if job.get('result_path') and Path(job['result_path']).exists():
            files.add(Path(job['result_path']))
        files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
        latest = read_json(files[0]) if files else {}
        valid = None
        valid_path = None
        for path in files:
            result = read_json(path)
            score = result.get('score')
            grading = read_json(path.with_name('grading.json'))
            evaluation_ok = (result.get('official_evaluator_successful_calls', 0) > 0
                             or grading.get('status') == 'complete')
            # Older runs omit evaluation counters; done + numeric score is
            # their only recorded grading evidence.
            if 'official_evaluator_successful_calls' not in result and not grading:
                evaluation_ok = result.get('status') == 'done'
            if result.get('task') == task and isinstance(score, (int, float)) \
                    and not isinstance(score, bool) and math.isfinite(score) \
                    and 0 <= score <= 1 and evaluation_ok:
                # Files are newest first, so equal scores keep the newest file.
                if valid is None or score > valid['score']:
                    valid, valid_path = result, path
        score = valid.get('score') if valid else None
        if not isinstance(score, (int, float)) or isinstance(score, bool) \
                or not math.isfinite(score) or not 0 <= score <= 1:
            score = None
        source = 'official_result' if score is not None else 'missing'
        output[task] = {
            'task': task,
            'score': score,
            'scored': score is not None,
            'score_source': source,
            'user_reported_score': baseline.get(task),
            'latest_status': job.get('stop_reason') or job.get('status')
                             or (latest.get('status') if latest else 'missing'),
            'result_path': str(valid_path) if valid_path else '',
            'latest_result_path': str(files[0]) if files else '',
            'score_selection': 'highest_valid_official_score',
            'candidate_next_round': score is None or score < SCORE_THRESHOLD,
        }
    return output


def validate_queue(tasks):
    if not isinstance(tasks, list) or any(not isinstance(t, str) for t in tasks):
        raise ValueError('Queue tasks must be a list of task identifiers')
    if len(tasks) != len(set(tasks)) or any(t not in BENCHMARK_TASKS for t in tasks):
        raise ValueError('Queue must contain unique tasks from the configured 82-task scope')


def select_continuous_candidate(results, jobs, previous_attempts, running):
    """Prefer tasks with fewer attempts, then the oldest attempt, without overlap."""
    counts = {}
    for attempt in previous_attempts:
        task = attempt['task']
        counts[task] = counts.get(task, 0) + 1
    eligible = []
    for order, task in enumerate(BENCHMARK_TASKS):
        if not results[task]['candidate_next_round'] or task in running:
            continue
        job = jobs.get(task)
        if job and job['status'] not in TERMINAL:
            continue
        attempts = counts.get(task, 0) + int(job is not None)
        eligible.append((attempts, job.get('started_at', 0) if job else 0, order, task))
    return min(eligible)[-1] if eligible else None


def write_benchmark_report(root, baseline=None, jobs=None):
    results = benchmark_results(baseline, jobs)
    next_tasks = [task for task, item in results.items() if item['candidate_next_round']]
    report = {
        'generated_at': time.time(),
        'benchmark_tasks': list(BENCHMARK_TASKS),
        'task_count': len(BENCHMARK_TASKS),
        'score_selection': 'highest_valid_official_score',
        'score_threshold': SCORE_THRESHOLD,
        'rule': 'highest official score < 0.8 or no valid official score',
        'tasks': results,
        'next_candidate_queue': next_tasks,
    }
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'benchmark_summary_82.json', report)
    csv_path = root / 'benchmark_summary_82.csv'
    temporary = csv_path.with_suffix('.tmp')
    with temporary.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(next(iter(results.values()))))
        writer.writeheader()
        writer.writerows(results.values())
    os.replace(temporary, csv_path)
    atomic_json(root / 'next_candidate_queue.json', {
        'generated_at': report['generated_at'],
        'benchmark_tasks': list(BENCHMARK_TASKS),
        'score_threshold': SCORE_THRESHOLD,
        'rule': report['rule'],
        'tasks': next_tasks,
    })
    return next_tasks


class Scheduler:
    def __init__(self, root, interval=60, model='gpt-5.6-sol', backend=None,
                 queue_file=None, max_parallel=None, continuous=None):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self.model = model
        self.queue_file = queue_file
        self.max_parallel = max_parallel
        self.owner = 'rsi-queue-' + self.root.name
        self.state_path = self.root / 'state.json'
        self.state = read_json(self.state_path) or {
            'tasks': None, 'jobs': {},
            'max_parallel': 8, 'seconds_limit': None, 'rounds_limit': 500,
            'created_at': time.time(), 'model': model,
            'backend': backend or 'codex_relay'}
        self.model = self.state['model']
        # This queue is round-limited; legacy state files may still say 3600.
        self.state['seconds_limit'] = None
        self.state['rounds_limit'] = 500
        # An explicit override changes only future launches. Existing workers keep
        # their recorded backend and artifact tag, so a resumed queue can switch
        # transports without moving or overwriting results.
        self.backend = backend or self.state.get('backend', 'codex_relay')
        self.state['backend'] = self.backend
        if continuous is not None:
            self.state['continuous'] = continuous
        self.client = docker.from_env(timeout=10)
        self.children = {}
        # Recover reservations even if the scheduler died before saving state.
        journal = self.root / 'launches.jsonl'
        if journal.exists():
            for line in journal.read_text().splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event['event'] == 'reserved':
                    recorded = event['job']
                    current = self.state['jobs'].get(recorded['task'])
                    if current is None or recorded['started_at'] > current['started_at']:
                        self.state['jobs'][recorded['task']] = recorded

    def event(self, event, job):
        record = {'at': time.time(), 'event': event, 'job': job}
        with (self.root / 'launches.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
            f.flush()
            os.fsync(f.fileno())
        logging.info('%s %s %s', event, job['task'], job['status'])

    def persist(self):
        self.state['updated_at'] = time.time()
        self.state['scheduler_pid'] = os.getpid()
        atomic_json(self.state_path, self.state)
        jobs = list(self.state['jobs'].values())
        atomic_json(self.root / 'summary.json', {
            'updated_at': time.time(), 'queue': self.state['tasks'],
            'remaining': [t for t in self.state['tasks'] if t not in self.state['jobs']],
            'runs': jobs, 'previous_attempts': self.state.get('previous_attempts', []),
            'complete': self.state.get('complete', False),
            'max_parallel': self.state.get('max_parallel', 8),
            'continuous': self.state.get('continuous', False),
            'eligible_candidates': self.state.get('next_candidate_queue', []),
            'pending_candidates': self.state.get('pending_candidates', []),
            'next_candidate_queue': self.state.get('next_candidate_queue', [])})

    def finalize_benchmark(self):
        """Recompute candidates within the same fixed scope after each round."""
        next_tasks = write_benchmark_report(
            self.root, self.state.get('reported_scores'), self.state['jobs'])
        self.state['next_candidate_queue'] = next_tasks
        self.state['benchmark_summary_path'] = str(self.root / 'benchmark_summary_82.json')
        self.state['next_candidate_queue_path'] = str(self.root / 'next_candidate_queue.json')

    def adopt(self, tasks):
        for info in tasks:
            task, env = info['task'], info['env']
            if task in self.state['jobs']:
                job = self.state['jobs'][task]
                if job['status'] not in TERMINAL:
                    if job.get('pid') and job['pid'] != info['pid']:
                        continue
                    job.update(pid=info['pid'], process_started_at=info['process_started_at'], status='running')
                continue
            # Existing tasks reserve slots; adopt their original start time.
            args = info['argv']
            tag = args[args.index('--tag') + 1] if '--tag' in args else ''
            run_dir = Path(env.get('RSIAGENT_OSWORLD_CACHE_DIR', str(RUNTIME / tag / 'cache'))).parent
            result_dir = RSI / 'results' / task / ('seed0_' + tag if tag else 'seed0')
            job = make_job(task, run_dir, tag, int(env.get('OSWORLD_DOCKER_PORT_BASE', '5000')),
                           info['process_started_at'], result_dir)
            job.update(pid=info['pid'], process_started_at=info['process_started_at'],
                       status='running', adopted=True, managed=task in {'task_018', 'task_034', 'task_035', 'task_038'} or task in self.state['tasks'])
            self.state['jobs'][task] = job
            self.event('adopted', job)

    def import_recent(self):
        # Record the latest four historical runs without repeating them.
        for n in (18, 34, 35, 38):
            task = f'task_{n:03d}'
            if task in self.state['jobs'] or task in self.state['tasks']:
                continue
            candidates = [p for p in RUNTIME.glob(f'rsi_task{n:03d}_*') if (p / 'run.log').exists()]
            if not candidates:
                continue
            run_dir = max(candidates, key=lambda p: p.stat().st_mtime)
            tag = run_dir.name
            job = make_job(task, run_dir, tag, 0, run_dir.stat().st_mtime,
                           RSI / 'results' / task / ('seed0_' + tag))
            job['adopted'] = True
            job['status'] = finish_status(job)
            self.state['jobs'][task] = job
            self.event('historical', job)

    def containers(self):
        return [c for c in self.client.containers.list(all=True)
                if c.name.startswith('osworld-')]

    def owned_containers(self, job, containers):
        out = []
        for c in containers:
            labels = c.labels or {}
            owned = labels.get('rsiagent.owner') == self.owner and labels.get('rsiagent.host_pid') == str(job.get('pid'))
            if job.get('adopted') and job.get('port'):
                mappings = c.attrs.get('NetworkSettings', {}).get('Ports', {}).get('5000/tcp') or []
                owned = any(int(p['HostPort']) == job['port'] for p in mappings)
            if owned or c.id in job.get('container_ids', []):
                out.append(c)
        return out

    def stop(self, job, reason):
        if job.get('stop_reason'):
            return
        job['stop_reason'] = reason
        job['stop_requested_at'] = time.time()
        self.persist()
        if process_alive(job):
            try:
                p = psutil.Process(job['pid'])
                # Capture descendants now so relay cleanup remains possible.
                job['descendants'] = [{'pid': c.pid, 'process_started_at': c.create_time()} for c in p.children(recursive=True)]
                if reason == 'round_limit':
                    p.send_signal(signal.SIGUSR1)
                else:
                    p.terminate()
            except psutil.Error:
                pass
        self.event('stop_requested', job)

    def cleanup(self, job, containers):
        if process_alive(job):
            return False
        grading = read_json(Path(job['result_path']).with_name('grading.json'))
        if grading.get('status') in {'pending', 'blocked'} and any(
                c.status in {'running', 'paused', 'restarting'}
                for c in self.owned_containers(job, containers)):
            if job.get('grading_status') != 'evaluation_failed':
                job.update(grading_status='evaluation_failed', status='grading_blocked',
                           failure_detail=grading.get('error', 'Evaluation requires recovery'))
                self.event('candidate_preserved', job)
                self.persist()
            return False
        for child in job.get('descendants', []):
            if process_alive(child):
                try:
                    psutil.Process(child['pid']).kill()
                except psutil.Error:
                    pass
        for c in self.owned_containers(job, containers):
            try:
                c.remove(force=True, v=True)
                logging.info('released owned disposable container %s (%s)', c.name, job['task'])
            except docker.errors.NotFound:
                pass
            except docker.errors.DockerException:
                logging.exception('container cleanup failed for %s', c.name)
                return False
        return True

    def launch(self, task, retry=False):
        if task not in BENCHMARK_TASKS:
            raise ValueError('Cannot launch a task outside the configured 82-task scope')
        suffix = ('_retry_' + time.strftime('%Y%m%d_%H%M%S')
                  + '_' + uuid.uuid4().hex[:6]) if retry else ''
        tag = self.root.name + '_' + task + suffix
        run_dir = self.root / (task + suffix)
        run_dir.mkdir(exist_ok=True)
        for name in ('cache', 'relay', 'tmp'):
            (run_dir / name).mkdir(exist_ok=True)
        port = self.available_port()
        started = time.time()
        result_dir = RSI / 'results' / task / ('seed0_' + tag)
        job = make_job(task, run_dir, tag, port, started, result_dir)
        job['managed'] = True
        job['backend'] = self.backend
        job['retry'] = retry
        if retry:
            previous = self.state['jobs'][task]
            job['previous_tag'] = previous['tag']
            self.state.setdefault('previous_attempts', []).append(dict(previous))
        self.state['jobs'][task] = job
        # Durable reservation precedes Popen: a crash can never relaunch it.
        self.event('reserved', job)
        self.persist()
        env = os.environ.copy()
        for key in ('OSWORLD_DOCKER_VM_STATE_DIR', 'OSWORLD_DOCKER_RESTORE_SNAPSHOT', 'LH_HARNESS_CODEX_MODEL'):
            env.pop(key, None)
        env.update({
            'PYTHONPATH': str(RSI) + ':' + str(OSWORLD), 'RSIAGENT_ROOT': str(RSI),
            'OSWORLD_ROOT': str(OSWORLD), 'OSWORLD_FILE_BASE_URL': '/mnt/docker_disk/tmp/data/image',
            'OSWORLD_DOCKER_VM_DIR': os.environ.get('OSWORLD_DOCKER_VM_DIR', '/media/lzl/Windows-SSD1/Windows/WINDOWS/image'),
            'RSIAGENT_GUEST_APT_PROXY': os.environ.get('RSIAGENT_GUEST_APT_PROXY', 'http://172.17.0.1:7890'),
            'OSWORLD_DOCKER_RAM_SIZE': '1536M', 'OSWORLD_DOCKER_RAM_CHECK': 'N',
            'OSWORLD_DOCKER_PORT_BASE': str(port), 'WEBSITE_HOST_SUFFIX': 'site.hku.icu',
            'RSIAGENT_LLM_BACKEND': self.backend, 'CODEX_RELAY_DISABLE_APPS': '1',
            'CODEX_RELAY_DISABLE_HOST_TOOLS': '1', 'RSIAGENT_CODEX_MODEL': self.model,
            'RSIAGENT_DIRECT_API_MODEL': self.model,
            'RSIAGENT_DIRECT_API_WORKSPACE': str(run_dir / 'relay'),
            'RSIAGENT_CODEX_TIMEOUT': '3600', 'RSIAGENT_VM_OWNER': self.owner,
            'OSWORLD_DOCKER_RUN_ID': 'rsi-' + task + '-' + uuid.uuid4().hex[:8],
            'RSIAGENT_OSWORLD_CACHE_DIR': str(run_dir / 'cache'),
            'RSIAGENT_CODEX_RELAY_WORKSPACE': str(run_dir / 'relay'),
            'CODEX_RELAY_CWD': str(run_dir / 'relay'), 'TMPDIR': str(run_dir / 'tmp'),
            'RSIAGENT_RUN_ID': tag,
            'RSIAGENT_BOOT_DIAGNOSTICS_DIR': str(run_dir / 'boot_failures'),
        })
        command = [str(PYTHON), '-u', str(WORKER), '--run-dir', str(run_dir),
                   '--rounds', '500',
                   task, '--seed', '0', '--config', str(self.root / 'actor_config.yaml'),
                   '--tag', tag, '--max-iters', '500']
        atomic_json(run_dir / 'launch.json', {'command': command, 'model': self.model,
                                            'backend': self.backend, 'seconds_limit': None,
                                            'rounds_limit': 500,
                                            'port': port, 'started_at': started})
        try:
            with (run_dir / 'run.log').open('ab') as log:
                child = subprocess.Popen(command, env=env, cwd=run_dir, stdout=log,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True)
            self.children[task] = child
            job.update(pid=child.pid, process_started_at=psutil.Process(child.pid).create_time(), status='running')
            self.event('started', job)
        except Exception as exc:
            job.update(status='infra_error', failure_detail=str(exc), ended_at=time.time())
            self.event('launch_failed', job)
        self.persist()

    def available_port(self):
        reserved = {job['port'] + offset
                    for job in self.state['jobs'].values()
                    if job['status'] not in TERMINAL
                    for offset in (0, 3006, 3080, 4222)}
        for base in range(30000, 55000, 100):
            sockets = []
            try:
                for offset in (0, 3006, 3080, 4222):
                    port = base + offset
                    if port in reserved:
                        raise OSError('Port reserved by another booting worker')
                    probe = socket.socket()
                    sockets.append(probe)
                    probe.bind(('127.0.0.1', port))
                return base
            except OSError:
                continue
            finally:
                for probe in sockets:
                    probe.close()
        raise RuntimeError('No free VM port group available')

    def tick(self):
        for task, child in list(self.children.items()):
            if child.poll() is not None:
                self.state['jobs'][task]['exit_code'] = child.returncode
                del self.children[task]
        tasks = running_tasks()
        self.adopt(tasks)
        containers = self.containers()
        requests = self.state.setdefault('retry_requests', {})
        for task, previous_tag in list(requests.items()):
            job = self.state['jobs'][task]
            if job['tag'] != previous_tag:
                del requests[task]
                continue
            if job['status'] not in TERMINAL:
                job['failure_detail'] = 'Operator requested a fresh attempt'
                self.stop(job, 'infra_error')
        for job in self.state['jobs'].values():
            if job['status'] in TERMINAL:
                continue
            owned = self.owned_containers(job, containers)
            job['container_ids'] = list(set(job.get('container_ids', []) + [c.id for c in owned]))
            progress = read_json(Path(job['run_dir']) / 'worker.json')
            if not progress and job.get('adopted'):
                artifact_root = Path(job['result_path']).parent
                progress = {'actor_rounds': 0, 'verifier_rounds': 0}
                if artifact_root.exists():
                    for p in artifact_root.rglob('turn.txt'):
                        role = 'verifier' if 'verifier_agent' in p.parts else 'actor'
                        progress[role + '_rounds'] += 1
                progress['total_rounds'] = progress['actor_rounds'] + progress['verifier_rounds']
            job['progress'] = progress
            job['elapsed_seconds'] = round(time.time() - job['started_at'], 1)
            job['container_status'] = {c.name: c.status for c in owned}
            job['relay_last_update'] = None
            metrics = Path(job['run_dir']) / 'relay/codex_relay/metrics.jsonl'
            if metrics.exists():
                job['relay_last_update'] = metrics.stat().st_mtime
            if process_alive(job):
                grading = read_json(Path(job['result_path']).with_name('grading.json'))
                if grading.get('status') in {'pending', 'blocked'}:
                    job['status'] = 'grading'
                    job['grading_status'] = grading['status']
                elif job.get('managed', True):
                    stderr = Path(job['run_dir']) / 'relay/codex_relay/app_server.stderr.log'
                    protocol = stderr.with_name('app_server.protocol.jsonl')
                    if (job.get('backend', 'codex_relay') == 'codex_relay'
                            and stderr.exists() and protocol.exists()
                            and 'OutputTextDelta without active item' in tail(stderr, 8000)
                            and time.time() - max(stderr.stat().st_mtime, protocol.stat().st_mtime) > 180):
                        job['failure_detail'] = 'Relay internal panic: OutputTextDelta without active item; no protocol activity for over 180 seconds'
                        self.stop(job, 'infra_error')
                    elif progress.get('total_rounds', 0) >= 500:
                        self.stop(job, 'round_limit')
                    if job.get('stop_requested_at') and time.time() - job['stop_requested_at'] >= 300:
                        try:
                            psutil.Process(job['pid']).kill()
                        except psutil.Error:
                            pass
                if owned:
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{job["port"]}/screenshot', timeout=2) as response:
                            job['vm_http_status'] = response.status
                    except Exception as exc:
                        job['vm_http_status'] = str(exc)[:120]
                continue
            if not self.cleanup(job, containers):
                continue
            job['status'] = finish_status(job)
            if job['status'] == 'unscored' and not job.get('pid'):
                job['status'] = 'launch_interrupted'
            job['ended_at'] = time.time()
            self.event('finished', job)
        self.persist()
        # A booting worker reserves a slot before it has a container.
        containers = self.containers()
        active = [j for j in self.state['jobs'].values() if j['status'] not in TERMINAL]
        attached = {cid for j in active for cid in j.get('container_ids', [])}
        occupied = len(active) + sum(c.status in {'running', 'restarting', 'paused'} and c.id not in attached for c in containers)
        represented_pids = {j.get('pid') for j in active}
        container_pids = {c.labels.get('rsiagent.host_pid') for c in containers
                          if c.status in {'running', 'restarting', 'paused'}}
        occupied += sum(info['pid'] not in represented_pids
                        and str(info['pid']) not in container_pids for info in tasks)
        continuous = self.state.get('continuous', False)
        results = None
        # Other experiment campaigns also reserve their task identifiers.
        running = {info['task'] for info in tasks}
        if continuous:
            # Upgrade existing state using its last generated candidate list.
            # Already active tasks have consumed their entries in this batch.
            pending = self.state.setdefault('pending_candidates', [
                t for t in self.state.get('next_candidate_queue', [])
                if t not in running and (t not in self.state['jobs']
                    or self.state['jobs'][t]['status'] in TERMINAL)])
            free = max(0, int(self.state.get('max_parallel', 8)) - occupied)
            if free:
                eligible = [t for t in pending if t not in running
                            and (t not in self.state['jobs']
                                 or self.state['jobs'][t]['status'] in TERMINAL)]
                if len(eligible) < free:
                    self.finalize_benchmark()
                    pending[:] = [t for t in self.state['next_candidate_queue']
                                  if t not in running and (t not in self.state['jobs']
                                      or self.state['jobs'][t]['status'] in TERMINAL)]
                    self.state['candidates_generated_at'] = time.time()
                results = {t: {'candidate_next_round': t in pending}
                           for t in BENCHMARK_TASKS}
        while occupied < int(self.state.get('max_parallel', 8)):
            pending_retry = next((t for t in requests
                                  if self.state['jobs'][t]['status'] in TERMINAL
                                  and t not in running), None)
            if continuous:
                task = pending_retry or select_continuous_candidate(
                    results, self.state['jobs'],
                    self.state.get('previous_attempts', []), running)
            else:
                task = pending_retry or next((t for t in self.state['tasks']
                                             if t not in self.state['jobs']
                                             and t not in running), None)
            if task is None:
                break
            # Recheck processes before reservation: an independent campaign may
            # have admitted this task since the initial monitoring snapshot.
            if task in {info['task'] for info in running_tasks()}:
                running.add(task)
                continue
            if continuous and not pending_retry:
                # A queued task may have passed in another campaign since this
                # batch was generated. Check just this task, not all 82 tasks.
                latest = benchmark_results(self.state.get('reported_scores'),
                                           self.state['jobs'], task_scope=(task,))[task]
                pending.remove(task)
                results[task]['candidate_next_round'] = False
                if not latest['candidate_next_round']:
                    self.persist()
                    continue
            if task not in self.state['tasks']:
                self.state['tasks'].append(task)
            self.launch(task, retry=pending_retry is not None or task in self.state['jobs'])
            running.add(task)
            if pending_retry:
                del requests[task]
            occupied += 1
        self.state['occupied_slots'] = occupied
        active = [j for j in self.state['jobs'].values() if j['status'] not in TERMINAL]
        if continuous:
            self.state['complete'] = not self.state.get('next_candidate_queue') and not active and not requests
        else:
            self.state['complete'] = (all(t in self.state['jobs'] and self.state['jobs'][t]['status'] in TERMINAL for t in self.state['tasks']) and not active and not requests)
        if self.state['complete'] and not self.state.get('benchmark_summary_path'):
            self.finalize_benchmark()
        self.persist()
        logging.info('heartbeat occupied=%d pending=%d', occupied,
                     sum(t not in self.state['jobs'] for t in self.state['tasks']))

    def run(self, retry_tasks=()):
        lock = (self.root / 'scheduler.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if self.queue_file:
            queue = read_json(self.queue_file)
            tasks = queue.get('tasks')
            validate_queue(tasks)
            if self.state.get('continuous') and self.state['tasks'] is not None:
                tasks = list(dict.fromkeys(self.state['tasks'] + tasks))
            if tasks != self.state['tasks']:
                self.state['tasks'] = tasks
                self.state['complete'] = False
                self.state.pop('benchmark_summary_path', None)
                self.state.pop('next_candidate_queue', None)
            self.state['reported_scores'] = queue.get('reported_scores', {})
        elif self.state['tasks'] is None:
            results = benchmark_results()
            self.state['tasks'] = [t for t, item in results.items()
                                   if item['candidate_next_round']]
        validate_queue(self.state['tasks'])
        if self.state.get('benchmark_tasks') != list(BENCHMARK_TASKS):
            self.state['benchmark_tasks'] = list(BENCHMARK_TASKS)
            self.state.pop('benchmark_summary_path', None)
            self.state.pop('next_candidate_queue', None)
        if any(t not in BENCHMARK_TASKS for t in retry_tasks):
            raise ValueError('Retry tasks must belong to the configured 82-task scope')
        if self.max_parallel is not None:
            if self.max_parallel < 1:
                raise ValueError('max-parallel must be positive')
            self.state['max_parallel'] = self.max_parallel
        self.state['check_interval_seconds'] = self.interval
        # A second process cannot perform even initialization while locked.
        if not (self.root / 'actor_config.yaml').exists():
            (self.root / 'actor_config.yaml').write_bytes(BASE_CONFIG.read_bytes())
        self.adopt(running_tasks())
        self.import_recent()
        requests = self.state.setdefault('retry_requests', {})
        if any(t not in BENCHMARK_TASKS for t in requests):
            raise ValueError('Saved retry requests contain tasks outside the 82-task scope')
        for task in retry_tasks:
            if task not in self.state['jobs']:
                raise ValueError('Cannot retry a task that has not been launched: ' + task)
            requests.setdefault(task, self.state['jobs'][task]['tag'])
        if retry_tasks:
            self.state['complete'] = False
        self.persist()
        logging.info('scheduler started pid=%d model=%s backend=%s interval=%ds',
                     os.getpid(), self.model, self.backend, self.interval)
        while True:
            try:
                self.tick()
                if self.state.get('complete'):
                    logging.info('all queued tasks finished')
                    break
            except Exception:
                # Fail closed: Docker/monitor failures never trigger blind launches.
                logging.exception('monitor failed; no new task admitted this tick')
            time.sleep(self.interval)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--interval', type=int, default=60)
    parser.add_argument('--queue-file', type=Path, help='JSON file with ordered tasks')
    parser.add_argument('--max-parallel', type=int, help='Global active-task/container limit')
    parser.add_argument('--continuous', action='store_true', default=None,
                        help='Keep filling free slots from tasks below the historical score threshold')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Summarize the 82 tasks and write candidates without launching tasks')
    parser.add_argument('--model', default='gpt-5.6-sol')
    parser.add_argument('--backend', choices=['codex_relay', 'direct_api'],
                        default=None,
                        help='transport for future launches; omitted means keep existing queue setting')
    parser.add_argument('--retry', nargs='+', default=[],
                        help='Explicitly authorize fresh attempts for already launched tasks')
    args = parser.parse_args()
    if args.prepare_only:
        candidates = write_benchmark_report(args.state_dir)
        print(f'Summarized {len(BENCHMARK_TASKS)} tasks; {len(candidates)} candidates; no tasks launched')
        return
    args.state_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(args.state_dir / 'scheduler.log'), logging.StreamHandler()])
    Scheduler(args.state_dir, args.interval, args.model, args.backend,
              args.queue_file, args.max_parallel, args.continuous).run(args.retry)


if __name__ == '__main__':
    main()
