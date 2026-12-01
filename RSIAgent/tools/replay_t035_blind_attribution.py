#!/usr/bin/env python3
"""One current MAM attribution replay on untouched archived T035 evidence.

No manual Skill, repaired workbook, grader payload, or item-level score enters
the request. Snapshot observations enumerate every cell without highlighting
any proposed defect. This tool does not run an Actor, generate a component,
write a workbook, or evaluate the task.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
sys.path[:0] = [str(ROOT), str(BASE / 'OSWorld-V2')]
SOURCE = ROOT / 'results/task_035/seed0_rsi_scope82_relay_20261011_restart_task_035_retry_20261011_200456_192689'
ARCHIVE = BASE / 'OSWorld-V1/runtime_runs/rsi_scope82_relay_20261011_restart/task_035_retry_20261011_200456_192689/cache/035'
TAG = os.environ.get('RSIAGENT_T035_ATTRIBUTION_TAG', 't035_blind_archived_attribution_' + time.strftime('%Y%m%d_%H%M%S'))
WORK = ROOT / 'runtime_runs' / TAG


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(stage, **values):
    dump(WORK / 'status.json', dict(stage=stage, timestamp=time.time(), **values))
    print(stage, values, flush=True)


def read_book(path, label):
    import openpyxl
    book = openpyxl.load_workbook(path, data_only=False)
    result = {'artifact': label, 'sheets': []}
    for sheet in book:
        result['sheets'].append({'name': sheet.title,
            'dimensions': sheet.calculate_dimension(),
            'merged_ranges': [str(r) for r in sheet.merged_cells.ranges],
            'rows': [[{'cell': c.coordinate, 'value': c.value, 'type': c.data_type}
                      for c in row] for row in sheet.iter_rows()]})
    return json.dumps(result, ensure_ascii=False, default=str)


def main():
    if WORK.exists():
        raise FileExistsError(WORK)
    WORK.mkdir(parents=True)
    (WORK / 'empty_inference').mkdir()
    from config.cc_switch import configure_runtime
    from config.settings import load
    from llm.codex_relay import close
    from llm.usage import observe_requests
    from mam.adapters import ModelAdapter
    from mam.budget import BudgetController
    from mam.debug_comparison import current_router_prompt
    from mam.offline import artifact_events, instruction_from_run
    from mam.types import MAMConfig
    cfg, route = configure_runtime(load(str(ROOT / 'config/osworld/mam_codex_relay_online.yaml')))
    if cfg.model != 'gpt-6.1-sol' or route['kind'] not in ('official_chatgpt', 'official_api'):
        raise ValueError('This replay requires the selected official gpt-6.1-sol route')
    os.environ.update(RSIAGENT_CODEX_RELAY_WORKSPACE=str(WORK / 'relay'),
        RSIAGENT_RUN_ID=TAG, CODEX_RELAY_CWD=str(WORK / 'empty_inference'),
        CODEX_RELAY_APP_SERVER_BINARY=str(ROOT / 'runtime_runs/t024_official_smoke_20261014/current_app_server.sh'))
    template = ARCHIVE / 'ad5425bc-c57b-5d5c-9223-1ab6c2be1485_purchase_order_form.xlsx'
    original = ARCHIVE / 'purchase_order_form.xlsx'
    protected = {str(p): sha(p) for p in (template, original)}
    chosen_iters = (8, 12, 14, 16, 18, 20)
    events = [dict(kind='program', iters=0,
        code='Read the original downloaded spreadsheet template without editing.',
        stdout=read_book(template, '/home/user/Desktop/purchase_order_form.xlsx (original downloaded template)'),
        exit_code=0, infra_fail=False)]
    events.extend(e for e in artifact_events(SOURCE)
                  if e.get('kind') == 'program' and e.get('iters') in chosen_iters)
    events.append(dict(kind='program', iters=21,
        code='Read the saved spreadsheet deliverable without editing.',
        stdout=read_book(original, '/home/user/Desktop/purchase_order_form.xlsx (archived final deliverable)'),
        exit_code=0, infra_fail=False))
    for index, event in enumerate(events, 1):
        event['event_id'] = f'E{index:04d}'
    packet = dict(instruction=instruction_from_run(SOURCE), events=events,
        trigger='post_score_below_threshold', remaining=479,
        previous_diagnoses=[], candidate_validation_history=[], isolated_execution_trial=True,
        external_aggregate_feedback='The completed historical attempt received an aggregate score of 0.0. '
            'No item-level feedback, expected answer, grader implementation, or confirmed root cause '
            'is supplied. A low score alone does not establish a particular error or capability defect.',
        evidence_boundary='Historical key-position replay. The template and final deliverable '
            'are unmodified historical files. Recorded tool outputs may contain the previous '
            'Actor\'s own interpretations, which are not independent requirements. '
            'No current website, new messages, later repair, or later scoring details are supplied.')
    dump(WORK / 'input.json', packet)
    dump(WORK / 'manifest.json', dict(source_run=str(SOURCE), route=route,
        original_artifact=str(original), template=str(template), selected_historical_iters=chosen_iters,
        event_count=len(events), input_chars=len(json.dumps(packet, ensure_ascii=False)),
        protected_sha256=protected, manual_skill_supplied=False, repaired_artifact_supplied=False,
        item_feedback_supplied=False, grader_supplied=False, production_prompts_unchanged=True,
        actor_execution=False, component_generation=False, official_scoring=False))
    budget = BudgetController(MAMConfig())
    class RecordedModel(ModelAdapter):
        def json(self, system, data, role):
            count = len(list((WORK / 'calls').glob('request_*.json'))) + 1
            dump(WORK / 'calls' / f'request_{count:03d}.json', dict(system=system, data=data, role=role))
            status('model_call', role=role, request=count)
            reply = super().json(system, data, role)
            dump(WORK / 'calls' / f'response_{count:03d}.json', reply)
            return reply
    model = RecordedModel(cfg.model, cfg, budget)
    started = time.monotonic()
    try:
        with observe_requests(budget.record):
            routed, attribution = model.route_attribution(current_router_prompt(), packet)
        dump(WORK / 'attribution.json', attribution)
        dump(WORK / 'classification.json', routed)
        queue = routed.get('hypothesis_queue', [])
        dump(WORK / 'candidate_queue.json', queue)
        result = dict(status='completed', layer=routed.get('layer'), route=routed.get('trial_route', routed.get('route')),
            reason=routed.get('reason'), selected_hypothesis=routed.get('selected_hypothesis'),
            attribution_status=attribution.get('attribution_status'),
            attribution_result=attribution.get('attribution_result'), candidate_queue=queue,
            raw_candidate_hypotheses=attribution.get('candidate_hypotheses', []),
            elapsed_seconds=round(time.monotonic()-started,2), usage=budget.summary(),
            source_files_unchanged=all(sha(Path(p)) == value for p,value in protected.items()),
            actor_executed=False, component_generated=False, task_scored=False)
        dump(WORK / 'result.json', result)
        status('completed', layer=result['layer'], candidate_count=len(queue))
    finally:
        close()


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        dump(WORK / 'failure.json', dict(error=str(error), traceback=traceback.format_exc()))
        status('failed', error=str(error))
        raise
