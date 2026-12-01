#!/usr/bin/env python3
"""Run the existing three-level generator on I/A only; no history or scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.hierarchical_check_review import run_hierarchy
from mam.store import atomic_json
from tools.run_parallel_field_review import execute
from tools.run_summary_check_pipeline import (
    build_inputs, material_lane, render_tree, validate_candidates,
)


def run(manifest_path: Path, output: Path, parallel_models: int = 4):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('final_artifacts'):
        raise ValueError('This entrypoint accepts initial assets only')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'empty_model_workspace').mkdir()
    os.environ.update(
        RSIAGENT_LLM_BACKEND='codex_relay',
        CODEX_RELAY_CWD=str((output / 'empty_model_workspace').resolve()),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str((output / 'model_transport').resolve()),
    )
    started = time.monotonic()
    status = dict(
        status='SUMMARIZING_INITIAL_ASSETS', task_id=manifest['task_id'],
        model_inputs=['task_instruction', 'initial_asset'],
        history_supplied=False, final_artifacts_supplied=False,
        old_checklists_supplied=False, omission_hints_supplied=False,
        scoring_performed=False, final_comparison_performed=False,
        actor_executed=False, repair_executed=False, grader_read=False,
    )
    atomic_json(output / 'execution.json', status)
    atomic_json(output / 'input_manifest.json', manifest)
    # build_inputs uses this record only to locate the original instruction.
    # No trajectory is summarized or supplied to any model in this experiment.
    run_path = Path(manifest['run_path']).resolve(strict=True)
    ledger = dict(run_path=str(run_path), run_id=run_path.name, files={}, steps=[])
    rows, summaries = material_lane(manifest, output / 'material_summaries', parallel_models)
    errors = json.loads((output / 'material_summaries/execution.json').read_text())['errors']
    if errors:
        raise RuntimeError('Initial asset summaries failed: ' + json.dumps(errors))
    bundle, packet = build_inputs(manifest, ledger, rows, summaries, [])
    atomic_json(output / 'evidence_bundle.json', bundle)
    atomic_json(output / 'generation_input.json', packet)
    status.update(status='GENERATING_THREE_LEVEL_CHECK_TREE', materials=len(rows))
    atomic_json(output / 'execution.json', status)
    raw, metrics = run_hierarchy(
        packet, output / 'check_generation', execute, bundle, generation_only=True,
    )
    result = validate_candidates(bundle, raw)
    atomic_json(output / 'CHECK_TREE.json', result)
    (output / 'CHECK_TREE.txt').write_text(render_tree(result), encoding='utf-8')
    # Preserve proposed target conditions in a compact, inspectable index too.
    index = [dict(group=g['label'], subgroup=s['label'], **item)
             for g in result['groups'] for s in g['subgroups'] for item in s['items']]
    atomic_json(output / 'CHECK_ITEMS.json', index)
    status.update(
        status='COMPLETE_WITH_GENERATION_ERRORS' if metrics['generation_errors'] else 'COMPLETE',
        seconds=time.monotonic()-started, groups=len(result['groups']),
        subgroups=sum(len(g['subgroups']) for g in result['groups']),
        checks=len(index), hierarchy=metrics,
        citation_errors=len(result['validation_errors']),
        summary_citation_errors=len(packet['source_citation_errors']),
        semantic_coverage_guaranteed=False,
    )
    atomic_json(output / 'execution.json', status)
    print(json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--parallel-models', type=int, default=4)
    args = parser.parse_args()
    run(args.manifest.resolve(strict=True), args.output.resolve(), args.parallel_models)
