#!/usr/bin/env python3
"""Copy existing T008 records into a consecutive continuation archive.

No Actor, task program, website request, model, or evaluator is run here.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/task_008/seed0_t007_t008_relay_2each_20261012_123240_task_008_repeat1_retry_20261012_123455'
REPAIR = ROOT / 'runtime_runs/t008_actor_category_repair_20261031'
ANALYSIS = ROOT / 'runtime_runs/t008_five_expense_family_scores_20261031'
OUTPUT = ROOT / 'results/task_008/seed0_t008_actor_category_continuation_20261031'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def turns(path):
    return sorted((p for p in path.glob('iter_*') if p.is_dir()),
                  key=lambda p: int(p.name.split('_')[-1]))


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Archive already exists: {OUTPUT}')
    original = read(SOURCE / 'result.json')
    final = read(REPAIR / 'FINAL_RESULT.json')
    old_steps, retry_steps, failed_steps = turns(SOURCE), turns(REPAIR / 'actor_retry'), turns(REPAIR / 'actor')
    assert len(old_steps) == original['iters'] == 33
    assert len(retry_steps) == final['actor_iters'] == 12
    assert len(failed_steps) == 1
    assert original['score'] == final['baseline'] == read(REPAIR / 'restored_baseline_score.json')['score']

    staging = Path(tempfile.mkdtemp(prefix='.' + OUTPUT.name + '.', dir=OUTPUT.parent))
    copies, index = [], []

    def copy_file(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        h = digest(src)
        assert digest(dst) == h
        copies.append({'source': str(src), 'copy': str(dst.relative_to(staging)), 'sha256': h})

    def copy_tree(src, dst):
        for p in sorted(src.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                copy_file(p, dst / p.relative_to(src))

    def append_step(src, phase, actor_record=False, partial=False):
        n = len(index) + 1
        dst = staging / f'iter_{n:02d}'
        dst.mkdir()
        copy_tree(src, dst)
        entry = {'iter': n, 'phase': phase, 'source': str(src),
                 'source_iter': src.name, 'actor_record': actor_record,
                 'partial_record': partial, 'reexecuted_during_assembly': False}
        write(dst / 'continuation_origin.json', entry)
        index.append(entry)
        return dst

    try:
        # Preserve every original step byte-for-byte; add provenance beside it.
        for folder in old_steps:
            append_step(folder, 'original_archived_step', actor_record=True)
        for p in sorted(SOURCE.iterdir()):
            if p.is_file():
                name = 'original_' + p.name if p.name in {
                    'result.json', 'grading.json', 'grading_checkpoint.json', 'transcript.json'} else p.name
                copy_file(p, staging / name)
            elif not p.name.startswith('iter_'):
                copy_tree(p, staging / p.name)

        attr = append_step(ANALYSIS, 'offline_attribution')
        copy_file(REPAIR / 'frozen_plan.json', attr / 'frozen_repair_plan.json')
        copy_file(REPAIR / 'actor_handoff.json', attr / 'actor_handoff.json')
        write(attr / 'trace_meta.json', {'phase': 'offline_attribution',
            'packaged_existing_analysis': True, 'actor_turn': False,
            'note': 'One archive entry for existing offline analysis, not one new model call.'})
        (attr / 'trace.txt').write_text(
            '归档说明：已有离线证据分析给出两处类别修改候选；完整输入、模型输出、证明图、支持分和冻结修改目标均在本目录。'
            '此条为归因材料汇总，不是新增Actor轮次，也未重新调用模型。\n')
        attribution_iter = index[-1]['iter']

        for folder in failed_steps:
            append_step(folder, 'continuation_actor_failed_attempt', actor_record=True, partial=True)
        retry_first = len(index) + 1
        for folder in retry_steps:
            append_step(folder, 'continuation_actor', actor_record=True)

        # Keep full restoration, failed attempts, submission readback and grading evidence.
        copy_tree(REPAIR, staging / 'continuation_evidence')
        copy_file(Path(read(REPAIR / 'frozen_plan.json')['source_final_state']),
                  staging / 'original_final_submission.json')
        copy_file(REPAIR / 'restored_workspace_before_actor.json', staging / 'restored_baseline_state.json')
        copy_file(REPAIR / 'final_submission_readback.json', staging / 'final_submission.json')
        copy_tree(REPAIR / 'original_attachments', staging / 'final_attachments')
        copy_file(REPAIR / 'restored_baseline_score.json', staging / 'evaluations/baseline.json')
        copy_file(REPAIR / 'FINAL_RESULT.json', staging / 'evaluations/after.json')
        copy_file(REPAIR / 'finish_regrade.log', staging / 'evaluations/after.log')

        history = [
            {'phase': 'original_evaluation', 'iter': 33, 'score': original['score'], 'source': 'original_grading.json'},
            {'phase': 'restored_baseline', 'score': final['baseline'], 'source': 'evaluations/baseline.json'},
            {'phase': 'after_actor_repair', 'iter': len(index), 'score': final['after'],
             'source': 'evaluations/after.json', 'entrypoint': final['evaluation_entrypoint'],
             'safety_checks_rerun': final['safety_checks_rerun']},
        ]
        original_transcript = read(SOURCE / 'transcript.json')
        retry_transcript = read(REPAIR / 'actor_retry/transcript.json')
        transcript = deepcopy(original_transcript)
        split = len(transcript['messages'])
        transcript['messages'].extend(retry_transcript['messages'])
        transcript['segments'] = [
            {'phase': 'original_archived_step', 'first_iter': 1, 'last_iter': 33,
             'messages_start': 0, 'messages_end': split, 'source': 'original_transcript.json'},
            {'phase': 'continuation_actor', 'first_iter': retry_first, 'last_iter': len(index),
             'messages_start': split, 'messages_end': len(transcript['messages']),
             'source': 'continuation_evidence/actor_retry/transcript.json',
             'system': retry_transcript['system']},
        ]
        transcript['partial_segments'] = [e for e in index if e['partial_record']]
        transcript['non_actor_records'] = [{'iter': attribution_iter, 'phase': 'offline_attribution'}]
        transcript['note'] = 'Original and continuation conversations remain separate segments; attribution and failed partial calls are not fabricated messages.'
        write(staging / 'transcript.json', transcript)
        write(staging / 'trajectory_index.json', index)
        write(staging / 'score_history.json', history)
        write(staging / 'grading.json', {'status': 'complete', 'score': final['after'],
            'restored_baseline_score': final['baseline'], 'delta': final['delta'],
            'method': final['evaluation_entrypoint'], 'safety_checks_rerun': final['safety_checks_rerun'],
            'source': 'evaluations/after.json'})
        write(staging / 'result.json', {'task': 'task_008', 'seed': 0,
            'tag': OUTPUT.name.removeprefix('seed0_'), 'status': 'continuation_evaluated',
            'score': final['after'], 'baseline_score': final['baseline'], 'delta': final['delta'],
            'iters': len(index), 'original_actor_iters': len(old_steps),
            'original_programs_run': original['programs_run'],
            'attribution_iters': 1, 'continuation_actor_iters': len(retry_steps),
            'partial_actor_records': len(failed_steps), 'actual_actor_continuation': True,
            'actor_status': final['actor_status'], 'actor_done_handshake': False,
            'submission_independently_confirmed': True,
            'evaluation_entrypoint': final['evaluation_entrypoint'],
            'safety_checks_rerun': final['safety_checks_rerun'],
            'trajectory_index': 'trajectory_index.json', 'final_artifact': 'final_submission.json',
            'final_artifact_sha256': digest(staging / 'final_submission.json'),
            'original_steps_reexecuted': False})
        (staging / 'README.txt').write_text(
            'T008 连续归档（仅复制已有记录，无新执行）\n\n'
            'iter_01–33：原始33轮，保留原始程序、输出和Verifier记录，不重新执行。\n'
            'iter_34：已有离线归因、原始分析输入输出、证据图、支持分及冻结修改目标。\n'
            'iter_35：首次Actor失败尝试1轮，因观察过长中止；作为不完整记录单独标注。\n'
            'iter_36–47：重试Actor12轮；对应重试第11轮的iter_46完成重新提交，iter_47检查元数据差异。\n'
            '合计47条编号记录＝原33＋归因1＋失败尝试1＋重试12。评分单独保存，不算Actor轮次。\n\n'
            '原分0.9636；恢复后基线0.9636；实际修改并提交后官方主评分1.0000。\n'
            '此次复评为Task008._evaluate_main，未重跑无扣分的信息性安全检查。\n'
            '只改返程机票和Menlo Park津贴的类别。附件字节未变，系统重新生成3个MIME标签。\n'
            'Actor达到12轮上限，无主动完成握手；以独立读取的真实提交状态确认结果。\n'
            'continuation_evidence保留恢复过程、失败尝试和评分的全部原始记录；其中旧failure.json记录历史阻断，最终以evaluations/after.json为准。\n'
            'transcript.json按会话分段组织，原转录完整保存在original_transcript.json。\n'
            'assembly_manifest.json记录每份复制文件的来源、目标及SHA-256。\n')
        copy_file(Path(__file__).resolve(), staging / 'assembly_script.py')
        write(staging / 'assembly_manifest.json', {'files': copies,
            'model_calls': 0, 'actor_calls': 0, 'evaluator_calls': 0,
            'original_steps_reexecuted': False, 'numbered_records': len(index)})
        assert len(turns(staging)) == len(index) == 47
        for row in copies:
            assert digest(Path(row['source'])) == digest(staging / row['copy']) == row['sha256']
        os.replace(staging, OUTPUT)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({'output': str(OUTPUT), 'records': len(index),
        'copied_files_verified': len(copies), 'baseline': final['baseline'],
        'after': final['after'], 'model_calls': 0, 'old_steps_reexecuted': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
