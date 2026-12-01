"""Resources must be portable, actually checked, and refined from real failures."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from mam.adapters import SkillAdapter, SkillRecordingModel
from mam.skill_bundle import SkillBuildSandbox, skill_context
from mam.store import VersionStore
from mam.types import MAMConfig


def bundle(code, check=None):
    return json.dumps({'skills': [{
        'skill_name': 'inspect-records', 'applicability': 'Inspect supplied structured records.',
        'preconditions': ['Use the supplied records in the authorized workspace.'],
        'procedure': ['Run python3 scripts/inspect.py on a temporary sample, then on the supplied records.'],
        'validation': ['Read the helper output and independently check the saved result.'],
        'resources': {'scripts/inspect.py': code},
        'checks': [{'argv': check or ['python3', 'scripts/inspect.py'], 'timeout': 5}],
    }]})


@pytest.mark.skipif(not shutil.which('bwrap'), reason='bubblewrap is required for isolation')
def test_native_refiner_runs_bad_helper_then_repairs_it_from_actual_error(tmp_path):
    fixture = Path(__file__).parent / 'fixtures/mam/task058_refiner_failure.json'
    analyzer = json.loads(fixture.read_text())['analyzer']
    bad = bundle('raise RuntimeError("actual-helper-error")\n')
    good = bundle('print("helper-ran")\n')
    replies = iter([analyzer, bad, good])
    calls = []

    def chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return next(replies)

    files = SkillAdapter(MAMConfig(), SimpleNamespace(chat=chat)).revise(
        'Inspect the supplied records.', [{'kind': 'program', 'iters': 1,
                                          'stdout': 'The prior helper raised an exception.'}],
        None, tmp_path / 'generation')
    assert files['inspect-records/scripts/inspect.py'] == 'print("helper-ran")\n'
    assert len(calls) == 3
    assert 'actual-helper-error' in str(calls[-1][0][-1])
    first = json.loads((tmp_path / 'generation/resource_build/1/report.json').read_text())
    second = json.loads((tmp_path / 'generation/resource_build/2/report.json').read_text())
    assert not first['passed'] and second['passed']
    assert second['executed'] and not second['task_correctness_verified']
    assert second['checks'][0]['output'] == 'helper-ran\n'
    store = VersionStore(tmp_path / 'store')
    record = store.candidate('skill', files, {})
    store.activate(record)
    assert store.content(record) == files
    assert 'helper-ran' not in json.dumps(skill_context(files))


@pytest.mark.skipif(not shutil.which('bwrap'), reason='bubblewrap is required for isolation')
def test_helper_cannot_read_host_files_or_see_host_secrets(tmp_path, monkeypatch):
    secret = tmp_path / 'secret.txt'
    secret.write_text('do-not-expose')
    monkeypatch.setenv('SKILL_TEST_SECRET', 'do-not-expose')
    script = ('from pathlib import Path\nimport os\n'
              f'assert not Path({str(secret)!r}).exists()\n'
              'assert "SKILL_TEST_SECRET" not in os.environ\n'
              'assert not Path("/home/lzl").exists()\nprint("isolated")\n')
    sandbox = SkillBuildSandbox()
    files, checks = sandbox.unpack(bundle(script))
    report = sandbox.check(files, checks, tmp_path / 'build')
    assert report['passed'] and report['checks'][0]['output'] == 'isolated\n'


@pytest.mark.skipif(not shutil.which('bwrap'), reason='bubblewrap is required for isolation')
def test_tool_resource_is_discovered_copied_and_runs_without_its_host_path(tmp_path):
    tool = tmp_path / 'tool'
    tool.mkdir()
    (tool / 'helper.py').write_text('print("portable-tool")\n')
    (tool / 'tool.json').write_text(json.dumps({
        'id': 'record-helper', 'description': 'Inspect a supplied record.', 'files': ['helper.py']}))
    sandbox = SkillBuildSandbox([tool])
    raw = json.loads(bundle('placeholder'))
    raw['skills'][0]['resources']['scripts/inspect.py'] = {'tool': 'record-helper/helper.py'}
    files, checks = sandbox.unpack(json.dumps(raw))
    assert sandbox.describe()['tools'][0]['path'] == '/tools/record-helper'
    assert sandbox.check(files, checks, tmp_path / 'build')['passed']
    assert str(tool) not in files['inspect-records/scripts/inspect.py']


@pytest.mark.parametrize('path', ['../escape.py', 'scripts/../../escape.py', '/tmp/escape.py'])
def test_resources_cannot_escape_the_package(path):
    raw = json.loads(bundle('print(1)'))
    raw['skills'][0]['resources'] = {path: 'print(1)'}
    with pytest.raises(ValueError):
        SkillBuildSandbox().unpack(json.dumps(raw))


def test_unchecked_executable_cannot_enter_a_bundle():
    raw = json.loads(bundle('print(1)'))
    raw['skills'][0]['checks'] = []
    with pytest.raises(ValueError, match='runnable check'):
        SkillBuildSandbox().unpack(json.dumps(raw))


def test_skill_resource_budget_does_not_expand_memory_budget(tmp_path):
    store = VersionStore(tmp_path)
    files = {'method/SKILL.md': 'A reusable method.',
             'method/scripts/helper.py': '# a larger reusable helper\n' + 'x' * 25000}
    assert store.content(store.candidate('skill', files, {})) == files
    with pytest.raises(ValueError, match='oversized'):
        store.candidate('memory', files, {})


def test_actor_failure_refines_same_skill_then_reexecutes_from_restored_baseline(tmp_path):
    from config.settings import Config
    from core.loop import LoopResult
    from core.run_budget import AgentBudget
    from core.trace import ArtifactSink
    from mam.controller import Controller
    from mam.post_score_batch import run_candidate_batches
    from mam.smoke import FakeInstaller
    from mam.types import Diagnosis
    from test_mam_native_candidate_batch import BatchVM, Checkpoint
    from test_mam_candidate_direct_score import DIRECT_PROBE, DONE, program

    vm = BatchVM()
    cfg = Config(model='scripted', max_iters=80, independent_verify=True,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Update the supplied record.', vm, cfg, tmp_path / 'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    c.installer = FakeInstaller(vm, c.store)
    selected = {'id': 'method-gap', 'statement': 'The earlier method omitted a required transformation.',
                'hypothesis_status': 'UNRESOLVED'}
    diagnosis = Diagnosis(layer='skill', confidence=.9, reason=selected['statement'],
        attribution_result=selected['statement'], candidate_trial=True,
        selected_hypothesis=selected)
    c._gate = Mock(return_value=(True, {'accepted': True, 'effect_probe': DIRECT_PROBE}))
    c.skill = Mock()
    c.skill.revise.return_value = {'method/SKILL.md': 'A revised method based on the observed execution.'}
    c.evidence = SimpleNamespace(anchor=Mock(return_value=[{'verified': True}]), last_rejected_quotes=[])

    def initial_prepare(*args, **kwargs):
        c.budget.charge_evolution(candidate_id=selected['id'])
        record = c.store.candidate('skill', {'method/SKILL.md': 'Original method.'},
                                   {'diagnosis': asdict(diagnosis), 'anchors': []})
        record['receipt'] = c.installer.install(record)
        (Path(record['path']) / 'gate.json').write_text(json.dumps({'effect_probe': DIRECT_PROBE}))
        c._activate(record, None)
        return {'action': 'EVOLVE_SKILL', 'feedback': c.feedback()}

    c.review_score = Mock(side_effect=initial_prepare)
    session = {'controller': c, 'config': cfg,
               'runtime_state': {'active_cfg': cfg, 'active_history': []},
               'verifier_sessions': {}, 'candidate_batch_max_batches': 1,
               'candidate_batch_analysis': {'hypothesis_queue': [selected], 'attribution': {}}}
    checkpoint = Checkpoint(vm, c, session)
    observed = []

    def evaluate():
        observed.append(vm.field)
        return {'score': 1.0 if vm.field == 'new' else .2,
                'private': 'HIDDEN_REFERENCE_MUST_NOT_BE_FORWARDED'}

    with patch('core.loop.chat', side_effect=[program('select:partial'), DONE,
                                             program('select:new'), DONE]):
        result, _, _, report, summary = run_candidate_batches(
            'Update the supplied record.', vm, cfg, ArtifactSink(str(tmp_path / 'run')),
            LoopResult(status='done', iters=2, turns=2), [], {'score': .2}, session,
            AgentBudget(None, 150), evaluate, checkpoint)
    assert observed == ['partial', 'new'] and vm.field == 'new'
    assert report['score'] == summary['final_score'] == 1.0
    assert c.review_score.call_count == 1  # no repeated attribution/classification
    assert c.skill.revise.call_count == 1
    request = c.skill.revise.call_args
    feedback = request.kwargs['diagnosis']['skill_execution_feedback']
    assert feedback['aggregate_score_after'] == .2 and not feedback['task_success_confirmed']
    assert 'HIDDEN_REFERENCE' not in str(request)
    assert 'partial' in str(request.args[1])  # real Actor operations reach refinement
    assert c.budget.candidate_evolutions == {'method-gap': 2}
    assert result.iters == 6  # failed work remains charged after restore
    attempts = json.loads((tmp_path / 'run/candidate_batches/batch_001/trial_1/method_attempts.json').read_text())
    assert [row['improved'] for row in attempts] == [False, True]
