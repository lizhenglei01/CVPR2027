"""Investigate each atomic counter-hypothesis with independent Judge–Probe roles."""
from __future__ import annotations

import json
from pathlib import Path

from mam.atomic_premise_probe import _verifier_text
from mam.decision_premise_probe import discover_decision_sources
from mam.judge_probe_loop import ReadOnlyObservationSession, run_judge_probe
from mam.offline import instruction_from_run
from mam.store import atomic_json


def investigate_atomic_hypotheses(*, atomic_result: dict, manifest: dict,
                                  verifier_record: Path, output: Path,
                                  judge_model, probe_model,
                                  max_probes_per_hypothesis: int = 3) -> dict:
    """Use model-selected observations; never convert old text matches to proof."""
    run = Path(manifest['run']).resolve(strict=True)
    record = Path(verifier_record).resolve(strict=True)
    if run.name != manifest.get('run_id') or not record.is_relative_to(run):
        raise ValueError('Manifest and Verifier record must refer to one run')
    if atomic_result.get('mode') != 'atomic_premises':
        raise ValueError('Expected premise-constrained counter-hypotheses')
    iteration = record.parent.name
    if not iteration.startswith('iter_') or not iteration[5:].isdigit():
        raise ValueError('Verifier record needs a decision iteration')
    cutoff = int(iteration[5:])
    task = instruction_from_run(run)
    verifier_text = _verifier_text(record)
    discovered = discover_decision_sources(
        run, manifest, [], task, cutoff_iteration=cutoff, read_originals=False)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for challenge in atomic_result.get('challenges', []):
        premise_id = challenge['premise_id']
        if not isinstance(premise_id, str) or not premise_id.isidentifier():
            raise ValueError('Invalid premise identifier')
        session = ReadOnlyObservationSession(
            run=run, discovered=discovered, output=output / premise_id,
            cutoff_iteration=cutoff, verifier_text=verifier_text)
        # The counter-hypothesis is frozen. Judge decides what evidence is
        # missing; Probe chooses an action. Neither may rewrite the target.
        criterion = [{'id': premise_id, 'text': challenge['counter_hypothesis']}]
        stated_basis = challenge.get('basis', {}).get('verifier_basis_quotes', [])
        basis_gaps = challenge.get('basis', {}).get('basis_gaps', [])
        investigated = run_judge_probe(
            claim=challenge['counter_hypothesis'], original_task=task,
            verifier_record=verifier_text, session=session,
            judge_model=judge_model, probe_model=probe_model,
            max_probes=max_probes_per_hypothesis, fixed_criteria=criterion,
            stated_basis=stated_basis, basis_gaps=basis_gaps)
        result = {'premise_id': premise_id,
                  'counter_hypothesis': challenge['counter_hypothesis'],
                  'historical_string_search_status': challenge.get('status'),
                  'active_status': investigated['status'],
                  'investigation': investigated}
        atomic_json(output / premise_id / 'result.json', result)
        results.append(result)
    summary = {'run_id': run.name, 'verifier_record': str(record),
               'mode': 'atomic_judge_probe', 'results': results,
               'actor_dispatched': False, 'hidden_grading_used': False}
    atomic_json(output / 'result.json', summary)
    return summary
