#!/usr/bin/env python3
"""Frozen-attribution -> native component generation -> offline Actor variants.

Four independent file experiments, with no VM or live attribution trigger.
Component classification is a conditional offline method-learning probe, not
proof that an unresolved anatomical hypothesis is a confirmed root cause.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

from run_offline_t106_anatomy_candidates import (
    SEG, REPORT, SOURCE, VISIBLE, actor_prompt, load_scorer,
    official_score, run_actor, sha256, stage_workspace, write_json,
)
from run_parallel_t106_generic_actor_trials import ATTRIBUTIONS, fingerprint, target_label
from mam.evidence_handoff import actor_evidence_packet, ACTOR_EVIDENCE_HANDOFF_GUIDANCE


def read_review(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except ValueError:
        return {'unparsed_review': path.read_text()}


def prepare_component(scorer, candidate, stage):
    """Use native MAM adapters and evidence gate without promoting a premise."""
    from config.settings import load
    from mam.controller import Controller
    from mam.types import Diagnosis, MAMConfig
    from llm.usage import observe_requests, observe_turns

    os.environ['RSIAGENT_LLM_BACKEND'] = 'codex_relay'
    os.environ['RSIAGENT_CODEX_MODEL'] = os.environ.get('RSIAGENT_OFFLINE_MODEL', 'gpt-6-sol')
    os.environ['RSIAGENT_CODEX_TIMEOUT'] = '600'
    os.environ['CODEX_RELAY_DISABLE_HOST_TOOLS'] = '1'
    os.environ['CODEX_RELAY_DISABLE_APPS'] = '1'
    os.environ['RSIAGENT_CODEX_RELAY_WORKSPACE'] = str(stage / 'relay')
    os.environ['CODEX_RELAY_CWD'] = str(stage / 'relay')
    os.environ['RSIAGENT_RUN_ID'] = stage.parent.name + '_component'
    actor_cfg = load(str(ROOT / 'config/osworld/mam_codex_relay_online.yaml'))
    cfg = MAMConfig(model=os.environ['RSIAGENT_CODEX_MODEL'],
                    evidence_window=20, max_evolutions=3, seed_roots=[])
    c = Controller(scorer.DEFAULT_INSTRUCTION, None, actor_cfg, stage / 'mam', cfg,
                   offline_validation_only=True)
    event_path = ROOT / 'runtime_runs/t106_lowest_offline_attribution_20261019/input_events.json'
    events = json.loads(event_path.read_text())
    write_json(stage / 'actor_evidence_packet.json',
               actor_evidence_packet(scorer.DEFAULT_INSTRUCTION, events))
    c.post_score_events = events
    c.last_iters = max(row['iters'] for row in events)
    payload = {'instruction': scorer.DEFAULT_INSTRUCTION,
               'selected_hypothesis': candidate,
               'events': c._model_diagnosis_events()}
    write_json(stage / 'classification_input.json', payload)
    prompt = (
        'Continue the supplied frozen attribution at the knowledge/procedure classification '
        'stage. Do not rerun root attribution or alter the selected hypothesis. Its '
        'UNRESOLVED status and unknowns remain intact. Classify an evidence-grounded '
        'conditional learning opportunity: skill for an investigation/comparison/editing '
        'method, memory only for a source-supported causal knowledge distinction, none '
        'when neither is justified. An unobserved anatomical fact cannot become memory. '
        'A possible method gap is a hypothesis, not a proven cause of the failed task. '
        'Quote actual supplied event substrings as evidence. Any proposed procedure must '
        'locate current and alternative values from supplied inputs, preserve the original '
        'task constraints, and permit a bounded reversible source-grounded edit after '
        'inspection; no hidden references, fixed coordinates, task answers, or desired '
        'scores. Do not select a predetermined replacement or require certainty of '
        'score gain. Independent hypotheses remain deferred. '
        'Return JSON: layer (skill, memory, none), confidence:number, reason:string, '
        'evidence:list[string], prediction:string, actor_feedback:string, '
        'classified_attributions:list[object with statement, layer, reason].'
    )
    files, record = {}, None
    with observe_requests(c.budget.record), observe_turns(c.budget.record_turn):
        raw = c.model.json(prompt, payload, 'mam_router')
        write_json(stage / 'classification.json', raw)
        raw.update(selected_hypothesis=candidate, hypothesis_queue=[candidate],
                   attribution_result=candidate['statement'],
                   attribution={'attribution_status': 'UNRESOLVED',
                                'candidate_hypotheses': [candidate]},
                   candidate_trial=False, trial_route='inspect_existing')
        diagnosis = Diagnosis(**{k: v for k, v in raw.items()
                                 if k in Diagnosis.__dataclass_fields__})
        if diagnosis.layer not in {'skill', 'memory', 'none'}:
            raise ValueError('Invalid offline component classification')
        source_events = [{'kind': 'program', 'iters': 0,
                          'stdout': scorer.DEFAULT_INSTRUCTION}, *events]
        anchors = c.evidence.anchor(candidate.get('evidence', []), source_events)
        rejected_quotes = list(getattr(c.evidence, 'last_rejected_quotes', []))
        # Continue from exact source quotes already present in the frozen
        # attribution. Classification may add interpretation, never new evidence.
        diagnosis.evidence = [row['quote'] for row in anchors]
        raw['evidence'] = list(diagnosis.evidence)
        write_json(stage / 'evidence_anchors.json', {
            'anchors': anchors, 'rejected_quotes': rejected_quotes})
        if diagnosis.layer != 'none' and anchors:
            # Native generation and its independent local content gate. No
            # task-specific component is written or silently supplied by the host.
            record = c._generate_gated_candidate(
                diagnosis, raw, anchors, None, None, 'create_new', 400,
                isolated_trial=False, reversible_inspection=True)
            if record:
                files = c.store.content(record)
        c.save()
    result = {'classification_layer': diagnosis.layer,
              'component_gate_accepted': record is not None,
              'component_record': record,
              'component_files': list(files),
              'source_event_path': str(event_path),
              'source_event_sha256': sha256(event_path),
              'reversible_execution_gate_required': True,
              'actor_evidence_packet': str(stage / 'actor_evidence_packet.json'),
              'native_generator_and_gate': True,
              'unresolved_hypothesis_preserved': True,
              'installed_in_vm': False, 'behavior_improvement_proven': False}
    write_json(stage / 'result.json', result)
    return files, result


def run_case(case, run_root, workspaces, baseline, max_variants):
    case_id, analysis_path, candidate_id = case
    stage = run_root / case_id
    stage.mkdir()
    try:
        scorer = load_scorer()
        analysis = json.loads(analysis_path.read_text())
        candidate = next(row for row in analysis['hypothesis_queue']
                         if row['id'] == candidate_id)
        write_json(stage / 'candidate.json', candidate)
        write_json(stage / 'attribution_source.json', {
            'path': str(analysis_path), 'sha256': sha256(analysis_path),
            'candidate_id': candidate_id})
        component_stage = stage / 'component'
        component_stage.mkdir()
        print(f'COMPONENT_START {case_id}', flush=True)
        try:
            files, component = prepare_component(scorer, candidate, component_stage)
        except Exception as error:
            # A generation fault is explicit and never presented as a skill.
            files = {}
            component = {'status': 'error', 'error': str(error),
                         'component_gate_accepted': False,
                         'traceback': traceback.format_exc()}
            write_json(component_stage / 'result.json', component)
        print(f'COMPONENT_RESULT {case_id} accepted={component["component_gate_accepted"]}',
              flush=True)
        if not component['component_gate_accepted']:
            result = {'status': 'component_rejected', 'case_id': case_id,
                      'baseline_score': .3451, 'final_score': .3451,
                      'actor_started': False, 'component': component,
                      'reason': 'No component passed the required execution/evidence gate'}
            write_json(stage / 'result.json', result)
            return result
        workspace = workspaces / case_id
        stage_workspace(workspace, baseline)
        shutil.copy2(component['actor_evidence_packet'],
                     workspace / 'historical_evidence.json')
        for name, content in files.items():
            path = workspace / 'components' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        write_json(workspace / 'selected_attribution.json', candidate)
        label = target_label(candidate)
        baseline_hashes = {name: sha256(baseline / name) for name in (SEG, REPORT)}
        before = fingerprint(scorer, baseline, label)
        rows, best_score = [], .3451
        retained = stage / 'retained_outputs'
        retained.mkdir()
        for name in (SEG, REPORT):
            shutil.copy2(baseline / name, retained / name)
        for index in range(1, max_variants + 1):
            variant = stage / f'variant_{index:02d}'
            variant.mkdir()
            for name in (SEG, REPORT):
                shutil.copy2(baseline / name, workspace / 'outputs' / name)
            if {name: sha256(workspace / 'outputs' / name) for name in (SEG, REPORT)} != baseline_hashes:
                raise RuntimeError('Variant does not start from exact baseline files')
            review_path = workspace / 'candidate_review.json'
            if review_path.exists():
                review_path.unlink()
            brief = actor_prompt(scorer, candidate)
            brief += '\n\n' + ACTOR_EVIDENCE_HANDOFF_GUIDANCE
            if files:
                brief += ('\n\nA component generated by the native MAM generator passed '
                          'a local evidence gate and is available under components/. Read '
                          'and apply its relevant procedure. This gate is not evidence that '
                          'the attribution or an edit is correct. Component files:\n' +
                          '\n'.join(str(Path('components') / name) for name in files))
            if rows:
                feedback = [{'variant': row['variant'],
                             'selected_target_changed': row['selected_target_changed'],
                             'aggregate_score': row.get('score'),
                             'actor_status': row['actor']['status'],
                             'review': row['candidate_review']}
                            for row in rows]
                write_json(workspace / 'prior_variant_feedback.json', feedback)
                brief += (
                    '\n\nThis is another bounded variant for the SAME attribution. The '
                    'two submission files have been reset to the original common baseline; '
                    'earlier scripts and images may describe rolled-back outputs. Read '
                    'prior_variant_feedback.json. It contains aggregate scores and your '
                    'own prior observations, with no grading breakdown. If evidence supports '
                    'another materially different scoped edit, test it. Do not repeat an '
                    'unchanged edit, invent source facts, or search unrelated content. '
                    'If no supported alternative exists, document the evidence limit.')
            print(f'ACTOR_START {case_id} variant={index}', flush=True)
            actor = run_actor(workspace, brief, variant)
            output = workspace / 'outputs'
            submitted = variant / 'submitted_outputs'
            submitted.mkdir()
            for name in (SEG, REPORT):
                if (output / name).exists():
                    shutil.copy2(output / name, submitted / name)
            review = read_review(review_path)
            if review is not None:
                write_json(variant / 'candidate_review.json', review)
            try:
                after = fingerprint(scorer, output, label)
                changed = after != before
                score_report = official_score(scorer, output)
                score = float(score_report['score'])
                write_json(variant / 'host_score.json', score_report)
                score_error = None
            except Exception as error:
                changed, score = None, None
                score_error = str(error)
            keep = (actor['status'] == 'complete' and changed is True
                    and score is not None and score > best_score)
            if keep:
                best_score = score
                for name in (SEG, REPORT):
                    shutil.copy2(output / name, retained / name)
            row = {'variant': index, 'actor': actor,
                   'score_before': .3451, 'score': score, 'score_error': score_error,
                   'selected_target_changed': changed, 'retained_when_scored': keep,
                   'alternative_execution_status': (
                       'edited_and_scored' if changed is True and score is not None else
                       'inspection_only' if changed is False else 'unverified'),
                   'best_score': best_score, 'candidate_review': review}
            rows.append(row)
            write_json(variant / 'result.json', row)
            write_json(stage / 'progress.json', {'best_score': best_score, 'variants': rows})
            print(f'ACTOR_RESULT {case_id} variant={index} score={score} '
                  f'changed={changed} retained={keep}', flush=True)
            if best_score >= 1.0:
                break
        final_score = official_score(scorer, retained)
        write_json(stage / 'retained_score.json', final_score)
        if float(final_score['score']) != best_score:
            raise RuntimeError('Retained outputs did not reproduce their score')
        result = {'status': 'complete', 'case_id': case_id,
                  'baseline_score': .3451, 'final_score': best_score,
                  'component': component, 'variants': rows}
        write_json(stage / 'result.json', result)
        return result
    except Exception as error:
        result = {'status': 'error', 'case_id': case_id,
                  'error': str(error), 'traceback': traceback.format_exc()}
        write_json(stage / 'result.json', result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='t106_offline_component_continuation_20261020')
    parser.add_argument('--max-variants', type=int, default=3)
    parser.add_argument('--case', choices=[case[0] for case in ATTRIBUTIONS],
                        help='Run only this frozen attribution; otherwise run all cases.')
    args = parser.parse_args()
    cases = [case for case in ATTRIBUTIONS if args.case is None or case[0] == args.case]
    if not 1 <= args.max_variants <= 3:
        parser.error('max-variants must be between 1 and 3')
    run_root = ROOT / 'runtime_runs' / args.tag
    workspaces = DATA / args.tag / 'actor_workspaces'
    if run_root.exists() or workspaces.exists():
        raise FileExistsError('Experiment already exists; do not overwrite prior results')
    run_root.mkdir(parents=True)
    workspaces.mkdir(parents=True)
    baseline = run_root / 'baseline'
    baseline.mkdir()
    for name in (SEG, REPORT):
        shutil.copy2(SOURCE / ('task_106_' + name), baseline / name)
    scorer = load_scorer()
    score = official_score(scorer, baseline)
    write_json(run_root / 'baseline_score.json', score)
    if float(score['score']) != .3451:
        raise RuntimeError('Expected original official score .3451')
    write_json(run_root / 'manifest.json', {
        'mode': 'frozen_attribution_native_component_offline_actor_continuation',
        'baseline_score': .3451, 'all_cases_and_variants_start_from_original': True,
        'max_variants_per_candidate': args.max_variants,
        'uses_vm': False, 'uses_live_mam_trigger': False,
        'native_mam_generators_and_evidence_gate': True,
        'component_classification_is_offline_conditional_method_probe': True,
        'manual_task_specific_skill_supplied': False,
        'hidden_references_or_grading_breakdown_supplied_to_actor': False,
        'theoretical_scores_supplied_to_actor': False,
        'official_scorer_runs_on_host_only': True,
        'public_inputs': {path.name: sha256(path) for path in sorted(VISIBLE.iterdir())
                          if path.is_file()},
        'actor_source_scope_enforced_by_prompt': True,
        'actor_model': 'gpt-6-sol',
        'cases': [{'case_id': case[0], 'source': str(case[1]), 'candidate_id': case[2]}
                  for case in cases],
    })
    print(f'BASELINE score={score["score"]} public_inputs={len(list(VISIBLE.iterdir()))}', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=min(4, len(cases))) as pool:
        futures = {pool.submit(run_case, case, run_root, workspaces, baseline,
                               args.max_variants): case[0] for case in cases}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            write_json(run_root / 'progress.json', {
                'completed': results,
                'pending': sorted(set(futures.values()) - {row['case_id'] for row in results})})
    write_json(run_root / 'result.json', {
        'status': 'complete' if all(row['status'] == 'complete' for row in results) else 'partial_error',
        'baseline_score': .3451, 'independent_trials': results,
        'best_score': max([.3451] + [row.get('final_score', .3451) for row in results]),
    })


if __name__ == '__main__':
    main()
