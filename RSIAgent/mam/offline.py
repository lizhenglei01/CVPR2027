"""Select low historical scores separately, then adapt only Actor-visible artifacts."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re

from mam.store import atomic_json


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def score_inventory(results, scope):
    rows = []
    for task in scope:
        attempts = []
        paths = set()
        for directory in (results / task, results / 'osworld_v2' / task):
            if directory.exists():
                paths.update(directory.rglob('result.json'))
        for path in sorted(paths):
            data = read(path)
            score = data.get('score')
            grading = read(path.with_name('grading.json'))
            official = (data.get('official_evaluator_successful_calls', 0) > 0
                        or grading.get('status') == 'complete')
            if 'official_evaluator_successful_calls' not in data and not grading:
                official = data.get('status') == 'done'
            if (data.get('task') == task and isinstance(score, (int, float))
                    and not isinstance(score, bool) and math.isfinite(score)
                    and 0 <= score <= 1 and official):
                attempts.append(dict(score=score, result=str(path.resolve()),
                                     status=data.get('status'), iters=data.get('iters')))
        maximum = max((run['score'] for run in attempts), default=None)
        rows.append(dict(task=task, highest_official_score=maximum, attempts=attempts,
                         eligible=maximum is not None and maximum < .8,
                         unscored=maximum is None))
    return rows


def segments(run):
    output = [(run, 0)]
    offset = max((int(p.name[5:]) for p in run.glob('iter_*') if p.is_dir()), default=0)
    for resume in sorted(run.glob('resume*'), key=lambda p: p.name):
        if not resume.is_dir() or not re.fullmatch(r'resume\d+', resume.name):
            continue
        output.append((resume, offset))
        offset += max((int(p.name[5:]) for p in resume.glob('iter_*') if p.is_dir()), default=0)
    return output


def instruction_from_run(run):
    data = read(run / 'transcript.json')
    for row in data.get('messages', []):
        content = row.get('content')
        if row.get('role') == 'user' and isinstance(content, str) and content.startswith('TASK:\n'):
            return content[6:].split('\n\nYou are at a fresh shell', 1)[0].strip()
    raise ValueError('Cannot recover original user instruction from saved Actor opening')


def look_observations(segment, image_root=None):
    messages = read(segment / 'transcript.json').get('messages', [])
    result = {}
    for i, message in enumerate(messages[:-1]):
        if message.get('role') != 'assistant' or not isinstance(message.get('content'), str):
            continue
        following = messages[i + 1]
        if following.get('role') != 'user':
            continue
        content = following.get('content', '')
        if isinstance(content, list):
            content = '\n'.join(block.get('text', '') for block in content
                                if isinstance(block, dict) and block.get('type') == 'text')
        if isinstance(content, str):
            paths = []
            for item in following.get('_rsiagent_images', []) if image_root else []:
                data = base64.b64decode(item['data'], validate=True)
                sha = hashlib.sha256(data).hexdigest()
                if item.get('sha256') and sha != item['sha256']:
                    raise ValueError('Historical image digest mismatch')
                extension = '.png' if data.startswith(b'\x89PNG\r\n\x1a\n') else '.jpg'
                path = image_root / (sha + extension)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(data)
                paths.append(str(path.resolve()))
            result.setdefault(message['content'], []).append((content, paths))
    return result


def artifact_events(run, image_root=None):
    """Do not read scores, grading artifacts, evaluator traces, or nested Verifier actions."""
    events = []
    for segment, offset in segments(run):
        observations = look_observations(segment, image_root)
        for directory in sorted(segment.glob('iter_*'), key=lambda p: int(p.name[5:])):
            step = offset + int(directory.name[5:])
            common = dict(iters=step, remaining=max(0, 500-step),
                          source_artifact=str(directory.resolve()))
            programs = list(directory.glob('program.*'))
            if programs and (directory / 'trace.txt').exists():
                meta = read(directory / 'trace_meta.json')
                trace = (directory / 'trace.txt').read_text()
                events.append(dict(common, kind='program', code=programs[0].read_text(),
                                   stdout=trace, exit_code=meta.get('exit_code'),
                                   infra_fail=bool(meta.get('infra_fail'))))
            look = read(directory / 'look.json')
            if look:
                turn = (directory / 'turn.txt').read_text()
                matches = observations.get(turn, [])
                observation, images = matches.pop(0) if matches else ('', [])
                events.append(dict(common, kind='look', path=look.get('path'),
                    question=look.get('question'), observation=observation,
                    image_paths=images,
                    observation_missing=not bool(observation)))
            for report_path in sorted(directory.glob('verify2*.json'),
                                      key=lambda p: (p.name != 'verify2.json', p.name)):
                report = read(report_path)
                if report.get('verdict') not in {'pass', 'wrong', 'unverified'}:
                    continue
                items = report.get('items', [])
                events.append(dict(common, kind='verification', verdict=report['verdict'],
                    findings=report.get('findings', ''), doubts=report.get('doubts', ''),
                    items=[[v['req'], v['status'], v['evidence']] if isinstance(v, dict) else v
                           for v in items],
                    **({'requirement_evidence': report['requirement_evidence']}
                       if isinstance(report.get('requirement_evidence'), dict) else {}),
                    **({'investigation_observations': report['investigation_observations']}
                       if isinstance(report.get('investigation_observations'), list) else {}),
                    source_artifact=str(report_path.resolve())))
    return events


def prepare(results, scope, tasks, output):
    inventory = score_inventory(results, scope)
    selection = {row['task']: row for row in inventory}
    cases = []
    chosen = []
    for task in tasks:
        row = selection.get(task)
        if not row or not row['eligible']:
            raise ValueError(task + ' is not a scored task with historical maximum below 0.8')
        # Prefer completed traces with multiple verification boundaries, not the best score.
        runs = [(len(list(Path(run['result']).parent.glob('**/verify2*.json'))),
                 run['result'], run) for run in row['attempts'] if run['status'] == 'done']
        if not runs:
            raise ValueError(task + ' has no completed scored attempt suitable for this pilot')
        _, _, attempt = max(runs)
        run = Path(attempt['result']).parent
        instruction = instruction_from_run(run)
        native = run / 'mam/events.jsonl'
        work = output / 'inputs' / task
        work.mkdir(parents=True, exist_ok=True)
        if native.exists():
            rows = [json.loads(line) for line in native.read_text().splitlines()]
            events = [row['event'] for row in rows if row.get('event', {}).get('kind')]
            adapter = 'saved_native_mam_events'
        else:
            events = artifact_events(run, work / 'images')
            adapter = 'readonly_actor_artifact_adapter'
        event_path = work / 'events.jsonl'
        event_path.write_text(''.join(json.dumps(dict(event=event), ensure_ascii=False)+'\n'
                                      for event in events))
        cases.append(dict(name=task, instruction=instruction, events=str(event_path.resolve()),
                          cutoff_iters=500))
        chosen.append(dict(task=task, highest_official_score=row['highest_official_score'],
                           chosen_result=attempt['result'], chosen_score=attempt['score'],
                           adapter=adapter, events=len(events),
                           verifications=[dict(iters=e['iters'],verdict=e['verdict'])
                                          for e in events if e['kind']=='verification'],
                           input_sha256=hashlib.sha256(event_path.read_bytes()).hexdigest()))
    atomic_json(output / 'selection.json', dict(scope_count=len(scope), threshold=.8,
        eligible=[row['task'] for row in inventory if row['eligible']],
        unscored=[row['task'] for row in inventory if row['unscored']],
        chosen=chosen, inventory=inventory,
        selection_only='Official scores are excluded from policy input and candidate metadata'))
    atomic_json(output / 'manifest.json', dict(cases=cases, scores_in_policy_input=False,
        selection='Predeclared low-score diagnostic tasks; completed traces with multiple checks'))
    return chosen


def restore_frozen_inputs(source, output):
    """Restore only attachments to the SAME selected historical event prefixes."""
    manifest = read(source / 'manifest.json')
    selection = read(source / 'selection.json')
    selected = {row['task']: row for row in selection['chosen']}
    cases, audit = [], []
    for case in manifest['cases']:
        task = case['name']
        old = [json.loads(line)['event'] for line in Path(case['events']).read_text().splitlines()]
        work = output / 'inputs' / task
        events = artifact_events(Path(selected[task]['chosen_result']).parent, work / 'images')
        # Abort if adaptation changes anything besides restored image paths.
        strip_images = lambda rows: [{k:v for k,v in row.items() if k != 'image_paths'} for row in rows]
        if strip_images(old) != strip_images(events):
            raise ValueError('Historical event content changed for ' + task)
        work.mkdir(parents=True, exist_ok=True)
        path = work / 'events.jsonl'
        path.write_text(''.join(json.dumps(dict(event=e), ensure_ascii=False)+'\n' for e in events))
        cases.append({**case, 'events': str(path.resolve())})
        audit.append(dict(task=task, events=len(events),
            restored_look_events=sum(bool(e.get('image_paths')) for e in events),
            restored_images=sum(len(e.get('image_paths', [])) for e in events),
            chronological_text_identical=True,
            iteration_limit='Artifact turn numbering retained; not exact Actor iteration accounting'))
    atomic_json(output / 'selection.json', selection)
    atomic_json(output / 'manifest.json', {**manifest, 'cases': cases})
    atomic_json(output / 'image_restore_audit.json', audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--scope', type=Path, default=Path(
        'results/mam_design_20261011/evolution_sample_snapshot.json'))
    parser.add_argument('--tasks', nargs='+', default=['task_005', 'task_025', 'task_051', 'task_058', 'task_067'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--restore-frozen', type=Path)
    args = parser.parse_args()
    if (args.output / 'manifest.json').exists():
        raise ValueError('Use a new output directory; do not overwrite a frozen selection')
    if args.restore_frozen:
        print(json.dumps(restore_frozen_inputs(args.restore_frozen, args.output), indent=2))
    else:
        print(json.dumps(prepare(args.results, read(args.scope)['scope'], args.tasks, args.output), indent=2))


if __name__ == '__main__':
    main()
