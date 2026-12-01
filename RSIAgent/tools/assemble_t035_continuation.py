#!/usr/bin/env python3
"""Assemble existing T035 records into the standard numbered results layout.

Only copies and indexes recorded data. Does not invoke an Agent or evaluator.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/task_035/seed0_t035_five_experts_online_20261021_205956'
FINAL = OUT / 'reconstruction_20261021_232021'
SCORE = FINAL / 'offline_scoring_20261021_232341'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def number(path):
    return int(path.name.split('_')[-1])


def main():
    assert not (OUT/'result.json').exists(), 'Do not overwrite an assembled run'
    original = read(OUT/'original_result.json')
    final_score = read(SCORE/'result.json')
    assert original['score'] == 0 and final_score['score'] == 1
    assert digest(FINAL/'purchase_order_form.xlsx') == final_score['artifact_sha256']
    original_turns = sorted(OUT.glob('iter_*'), key=number)
    assert len(original_turns) == original['iters'] == 21
    summary = read(OUT/'mam/summary.json')
    archive_transcript = read(OUT/'transcript.json')
    transcript = deepcopy(archive_transcript)
    transcript['segments'] = [{'phase':'original_actor', 'messages_start':0,
        'messages_end':len(transcript['messages']), 'source':'original_transcript.json'}]
    index, manifests, evaluations, partials = [], [], [], []
    actor_count = len(original_turns)
    next_step = actor_count + 1
    for folder in original_turns:
        index.append({'iter':number(folder), 'phase':'original_actor',
                      'source':str(folder), 'actor_turn':True})
    staging = Path(tempfile.mkdtemp(prefix='.assemble_t035_', dir=ROOT/'runtime_runs'))
    new_steps = []

    def append_folder(source=None, *, phase, files=()):
        nonlocal next_step
        destination = staging / f'iter_{next_step:02d}'
        if source is not None:
            shutil.copytree(source, destination)
            for src in sorted(source.rglob('*')):
                if src.is_file():
                    target = destination / src.relative_to(source)
                    assert digest(src) == digest(target)
                    manifests.append({'source':str(src),
                        'copy':str((OUT/destination.name/src.relative_to(source))), 'sha256':digest(src)})
        else:
            destination.mkdir()
        for src, name in files:
            shutil.copy2(src, destination/name)
            manifests.append({'source':str(src), 'copy':str(OUT/destination.name/name), 'sha256':digest(src)})
        entry = {'iter':next_step, 'phase':phase, 'source':str(source) if source else None,
                 'actor_turn':phase in ('continuation_actor', 'partial_actor')}
        write(destination/'continuation_origin.json', entry)
        index.append(entry)
        new_steps.append(destination)
        next_step += 1
        return destination

    roots = [OUT/'candidate_batches', OUT/'transport_resume_001/candidate_batches']
    try:
        for root in roots:
            for batch in sorted(root.glob('batch_*'), key=number):
                resumed = root != roots[0]
                analysis = batch/'analysis.json'
                if analysis.exists():
                    folder = append_folder(phase='queue_resume' if resumed else 'attribution',
                        files=[(analysis, 'analysis.json')])
                    index[-1]['source'] = str(analysis)
                    write(folder/'trace_meta.json', {'phase': index[-1]['phase']})
                for trial in sorted(batch.glob('trial_*'), key=number):
                    methods = [trial] + sorted([p for p in trial.glob('method_*') if p.is_dir()], key=number)
                    for method in methods:
                        groups = ([method/'clarification'] + sorted(method.glob('post_score/repair_*'))
                                  + sorted(p for p in method.glob('inspection_actor*') if p.is_dir()))
                        for group in groups:
                            turns = sorted(group.glob('iter_*'), key=number)
                            if not turns: continue
                            record = group/'transcript.json'
                            complete = record.exists()
                            group_start = next_step
                            for turn in turns:
                                append_folder(turn, phase='continuation_actor' if complete else 'partial_actor')
                            if complete:
                                messages = read(record)['messages'][-2*len(turns):]
                                assert len(messages) == 2*len(turns)
                                assert [m['role'] for m in messages] == ['user','assistant']*len(turns)
                                offset = len(transcript['messages'])
                                transcript['messages'].extend(messages)
                                transcript['segments'].append({'phase':'continuation_actor',
                                    'messages_start':offset, 'messages_end':len(transcript['messages']),
                                    'source':str(record), 'first_iter':group_start, 'last_iter':next_step-1})
                                actor_count += len(turns)
                            else:
                                partials.append({'source':str(group), 'first_iter':group_start,
                                                 'last_iter':next_step-1, 'transcript_available':False})
                        for evaluation in sorted(method.glob('post_score/evaluation_*.json')):
                            if evaluation.name == 'evaluation_000.json': continue  # baseline reference only
                            row = read(evaluation)
                            skipped = isinstance(row.get('report'),dict) and row['report'].get('evaluation_skipped') is True
                            evaluations.append({'source':str(evaluation),
                                'status':'skipped' if skipped else 'scored',
                                'score':None if skipped else row['score'],
                                'retained_score_before': read(method/'post_score/evaluation_000.json')['score'],
                                'actor_iters':row.get('agent_result',{}).get('iters')})
        assert actor_count == summary['actor_iters'] == 136
        transcript['partial_segments'] = partials
        host_step = append_folder(phase='artifact_operations', files=[
            (FINAL/'replay_recorded_edit.py','program.py'),
            (FINAL/'replay.log','trace.txt'),
            (FINAL/'readback.log','readback.txt'),
            (FINAL/'reconstruction.json','artifact_record.json')])
        index[-1]['source'] = str(FINAL)
        write(host_step/'trace_meta.json', {'phase':'artifact_operations'})
        score_step = append_folder(phase='evaluation', files=[(SCORE/'result.json','score.json')])
        index[-1]['source'] = str(SCORE/'result.json')
        write(score_step/'trace_meta.json', {'phase':'evaluation'})
        evaluations.insert(0, {'source':str(OUT/'restored_baseline.json'),
                              'status':'scored', 'score':read(OUT/'restored_baseline.json')['score'],
                              'actor_iters':original['iters']})
        evaluations.append({'source':str(SCORE/'result.json'), 'status':'scored', 'score':1.0})
        successful = [e for e in evaluations if e['status']=='scored']
        history = [{'step':21, 'score':original['score'], 'source':str(OUT/'original_result.json')}]
        history += deepcopy(evaluations)
        repair = {'enabled':True, 'threshold':1.0, 'initial_score':original['score'], 'final_score':1.0,
            'successful_evaluations':len(successful),
            'skipped_evaluations':sum(e['status']=='skipped' for e in evaluations),
            'completed_diagnoses_in_run':summary['diagnoses_completed'],
            'candidate_batches':[str(r/'batch_001') for r in roots],
            'score_history':'score_history.json'}
        result = {'task':'task_035', 'seed':0, 'tag':OUT.name.removeprefix('seed0_'),
            'model':final_score['model'], 'score':1.0, 'status':'done',
            'iters':len(index), 'actor_iters':actor_count, 'original_actor_iters':original['iters'],
            'continuation_actor_iters':actor_count-original['iters'],
            'partial_actor_records':sum(p['last_iter']-p['first_iter']+1 for p in partials),
            'attribution_iters':sum(e['phase']=='attribution' for e in index),
            'actual_actor_continuation':True, 'mam':summary, 'post_score_repair':repair,
            'final_artifact':'purchase_order_form.xlsx', 'final_artifact_sha256':final_score['artifact_sha256'],
            'final_evaluation':str(SCORE/'result.json'), 'trajectory_index':'trajectory_index.json'}
        write(staging/'result.json', result)
        write(staging/'grading.json', {'status':'complete', 'score':1.0,
            'restored_baseline_score':original['score'], 'source':str(SCORE/'result.json')})
        write(staging/'trajectory_index.json', index)
        write(staging/'score_history.json', history)
        write(staging/'transcript.json', transcript)
        write(staging/'assembly_manifest.json', {'files':manifests,
            'source_transcript_sha256':digest(OUT/'transcript.json'), 'model_calls':0,
            'source_final_artifact':str(FINAL/'purchase_order_form.xlsx')})
        shutil.copy2(FINAL/'purchase_order_form.xlsx', staging/'purchase_order_form.xlsx')
        # Publish once everything validates. All nested source records remain untouched.
        for folder in new_steps:
            assert not (OUT/folder.name).exists()
        shutil.copy2(OUT/'transcript.json', OUT/'original_transcript.json')
        for folder in new_steps:
            folder.replace(OUT/folder.name)
        for name in ['grading.json','trajectory_index.json','score_history.json','transcript.json',
                     'assembly_manifest.json','purchase_order_form.xlsx','result.json']:
            (staging/name).replace(OUT/name)
        for entry in manifests:
            assert digest(Path(entry['source'])) == digest(Path(entry['copy'])) == entry['sha256']
        assert len(list(OUT.glob('iter_*'))) == len(index)
        assert digest(OUT/'purchase_order_form.xlsx') == final_score['artifact_sha256']
        assert digest(OUT/'original_transcript.json') == read(OUT/'assembly_manifest.json')['source_transcript_sha256']
        print(json.dumps({'output':str(OUT), 'score':1.0, 'numbered_records':len(index),
            'completed_actor_turns':actor_count, 'partial_actor_records':result['partial_actor_records'],
            'copied_files_verified':len(manifests), 'successful_evaluations':len(successful)},ensure_ascii=False))
    finally:
        shutil.rmtree(staging)


if __name__ == '__main__':
    main()
