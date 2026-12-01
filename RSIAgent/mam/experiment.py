"""Three fixed arms with the same counters and recovery budget."""
from dataclasses import replace
import json
from pathlib import Path
import time

from llm.usage import observe_requests, observe_turns
from mam.budget import BudgetController
from mam.monitor import OnlineMonitor
from mam.store import atomic_json
from mam.types import MAMConfig


class Recorder(BudgetController):
    def __init__(self, root, arm):
        super().__init__(MAMConfig())
        self.root, self.arm = Path(root), arm
        self.root.mkdir(parents=True, exist_ok=True)
        self.monitor = OnlineMonitor(self.config)
        self.triggers = {}

    def event(self, event):
        if event['kind'] == 'actor_request':
            return dict(action='CONTINUE', feedback='')
        trigger = self.monitor.observe(event)
        if trigger:
            self.triggers[trigger] = self.triggers.get(trigger, 0) + 1
        row = {key: value for key, value in event.items() if key not in {'images', 'user'}}
        with (self.root / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event=row, trigger=trigger)) + '\n')
        if self.arm == 'monitor_retry' and trigger:
            feedback = (f"Progress monitor: {trigger}. Reconsider the current method using "
                        "visible evidence and the existing Verifier feedback. Resolve the "
                        "specific evidence gap or change the unsuccessful operation while "
                        "preserving task constraints. No component was evolved.")
            return dict(action='RETRY', feedback=feedback, reason=trigger)
        return dict(action='CONTINUE', feedback='')

    def record(self, value):
        super().record(value)
        with (self.root / 'requests.jsonl').open('a') as stream:
            stream.write(json.dumps(value) + '\n')
        atomic_json(self.root / 'progress.json', dict(
            arm=self.arm, updated_at=time.time(), **self.summary()))

    def record_turn(self, role):
        super().record_turn(role)
        atomic_json(self.root / 'progress.json', dict(
            arm=self.arm, updated_at=time.time(), **self.summary()))

    def finish(self, result, mam_summary=None):
        summary = dict(arm=self.arm, actor_iters=result.iters, actor_turns=result.turns,
                       verifier_turns=self.turns_by_role.get('verifier', 0),
                       programs_run=result.programs_run, looks=result.looks,
                       wall_secs=result.wall_secs, status=result.status, resumes=result.resumes,
                       triggers=self.triggers, **self.summary())
        summary['mam'] = mam_summary
        summary['environment_rollback_performed_by_mam'] = False
        summary['gate_scope'] = 'local_static_and_evidence' if self.arm == 'mam' else 'disabled'
        atomic_json(self.root / 'summary.json', summary)
        return summary


def run_comparison_arm(instruction, vm, cfg, sink, arm, config_path=None,
                       opening_extra='', ask_user=None):
    if arm not in {'original', 'monitor_retry', 'mam'}:
        raise ValueError('Unknown experimental arm')
    cfg = replace(cfg, inspect_extension=0, max_inspect_extensions=0)
    recorder = Recorder(Path(sink.root) / 'experiment', arm)
    if arm == 'mam':
        from mam.runtime import run_online
        result, history, mam_summary = run_online(
            instruction, vm, cfg, sink, config_path, opening_extra, ask_user, recorder)
    else:
        from core.loop import run_with_resume
        with observe_requests(recorder.record), observe_turns(recorder.record_turn):
            result, history = run_with_resume(
                instruction, vm, cfg, sink, opening_extra=opening_extra,
                ask_user=ask_user, event_handler=recorder.event)
        mam_summary = None
    return result, history, recorder.finish(result, mam_summary)
