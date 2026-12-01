"""Deterministic loop smoke: no API, Docker, task answers or official scoring."""
import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from config.settings import Config
from core.loop import run_with_resume
from core.run_budget import AgentBudget
from core.trace import ArtifactSink
from env.vm import Trace
from mam.controller import Controller
from mam.types import MAMConfig


MEMORY = {"name": "Confirm application readiness", "applicability": "An expected dialog stays closed",
          "lesson": "Repeated identical clicks are not evidence of progress",
          "causal_model": "An unchanged dialog after clicking indicates the click did not open it; the mistaken premise is that repeating it will change the application state.",
          "source_basis": ["dialog still closed"],
          "boundary": "Apply only while the observed dialog state remains unchanged.",
          "predicted_change": "The next attempt checks application state before choosing another action.",
          "procedure": ["Inspect application focus", "Open the dialog through its menu"],
          "checks": ["Confirm the dialog title and required fields"],
          "avoid": ["Do not repeatedly click unchanged coordinates"]}
SKILL = ("# open-application-dialog\n> Open a dialog after repeated clicks fail\n\n"
         "## Preconditions\nThe application is visible and the dialog remains closed.\n"
         "## Procedure\n1. Inspect application focus.\n2. Open the dialog through its menu.\n"
         "## Validation\nConfirm the dialog title and required fields before entering data.\n")
ROOT_CAUSE = ("<root_cause><trajectory_summary>Repeated clicks leave dialog closed.</trajectory_summary>"
              "<issues><issue><where>Last program</where><evidence>dialog still closed</evidence>"
              "<cause>Missing menu navigation procedure</cause></issue></issues>"
              "<outcome_assessment>likely_failure</outcome_assessment></root_cause>")


class ScriptedModel:
    def __init__(self, budget, layer='memory', accepted=True):
        self.budget, self.layer, self.accepted = budget, layer, accepted
        self.chat_calls = 0

    def json(self, system, data, role):
        self.budget.charge_call()
        if role == 'mam_router':
            return {"layer": self.layer, "confidence": .95, "reason": "Navigation procedure failed",
                    "evidence": ["dialog still closed"], "prediction": "Dialog becomes visible"}
        if role == 'mam_memory':
            source = next((text for event in data.get('events', [])
                           for text in (event.get('stdout'), event.get('observation'))
                           if isinstance(text, str) and len(text) >= 8),
                          MEMORY['source_basis'][0])
            return dict(MEMORY, source_basis=[source])
        if role == 'mam_gate':
            return dict(accepted=self.accepted, grounded=True, reusable=True,
                        constraints_preserved=True, reason="Grounded menu navigation remedy")
        raise AssertionError(role)

    def chat(self, messages, **kwargs):
        self.budget.charge_call()
        self.chat_calls += 1
        return ROOT_CAUSE if self.chat_calls % 2 else SKILL


class FakeVM:
    def __init__(self):
        self.programs = []
        self.components = {}

    def run_command(self, command, timeout=30, **kwargs):
        from core.loop import _FIND
        return '' if command == _FIND else 'PASS'

    def run_script(self, lang, code, timeout=600, **kwargs):
        self.programs.append(code)
        return Trace(stdout='dialog still closed' if code == 'click dialog' else 'dialog visible',
                     exit_code=0, secs=.01)

    def fetch_file(self, path, **kwargs):
        return None, 'missing'


class FakeInstaller:
    def __init__(self, vm, store):
        self.vm, self.store = vm, store

    def install(self, record):
        self.vm.components[record['version']] = self.store.content(record)
        return {"guest_path": '/home/user/.mam/versions/' + record['version'],
                "verified": True, "transport": "smoke_fake"}


def run_smoke(output, layer='memory', verbose=True):
    output = Path(output)
    cfg = Config(model='smoke', max_iters=30, wall_clock_secs=3600,
                 history_keep_pairs=0, independent_verify=True,
                 inspect_extension=0, max_inspect_extensions=0,
                 max_resumes=0, strict_one_action=False)
    vm = FakeVM()
    controller = Controller('Open the application dialog', vm, cfg, output / 'mam', MAMConfig())
    controller.model = ScriptedModel(controller.budget, layer)
    controller.memory.model = controller.model
    controller.skill.model = controller.model
    controller.installer = FakeInstaller(vm, controller.store)
    seen = []
    replies = [json.dumps({'program': {'lang': 'bash', 'code': 'click dialog'}})] * 3
    replies += [json.dumps({'program': {'lang': 'bash', 'code': 'use application menu'}}),
                json.dumps({'done': {'checks': [{'desc': 'Dialog visible',
                                               'probe': 'test -e /tmp/dialog && echo PASS'}]}})]

    def actor(*args, **kwargs):
        seen.append(args[2])
        if len(seen) == 4:
            assert 'MAM active ' + layer in args[2], 'New component was not loaded immediately'
        return replies[len(seen) - 1]

    with patch('core.loop.chat', actor), patch('core.loop.verify_independent',
            return_value=('pass', 'Dialog independently visible')):
        with AgentBudget(None, rounds=30) as budget:
            result, _ = run_with_resume('Open the application dialog', vm, cfg,
                ArtifactSink(str(output)), event_handler=controller)
            shared_calls = budget.turns
    summary = controller.finish(result)
    assert result.status == 'done', summary
    assert result.iters == 5, 'Cumulative Actor count changed'
    assert len(vm.programs) == 4 and len(vm.components) == 1, summary
    assert summary['active'][layer] and not summary['pending_behavior_validation'], summary
    summary['shared_rounds_consumed'] = shared_calls
    summary['smoke'] = 'deterministic_fake_vm_and_fake_llm'
    if verbose:
        print(json.dumps({key: summary[key] for key in (
            'smoke', 'status', 'actor_iters', 'mam_llm_calls', 'shared_rounds_consumed',
            'pending_behavior_validation', 'online_evaluator_calls')} | {
                'artifact_root': str(controller.store.root)}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output')
    parser.add_argument('--layer', choices=['memory', 'skill'], default='memory')
    args = parser.parse_args()
    run_smoke(args.output or tempfile.mkdtemp(prefix='mam_smoke_'), args.layer)


if __name__ == '__main__':
    main()
