"""The no-argument MAM launcher must resolve shared profiles before VM boot."""

from datetime import datetime
from pathlib import Path

from tools.run_mam_online import build_run


def test_default_online_run_uses_existing_shared_verifier_config():
    run = build_run('task_010', now=datetime(2026, 10, 18, 13, 0), environment={})
    command = run['command']
    assert Path(run['verifier_config']).is_file()
    assert 'runtime_runs' not in run['verifier_config']
    assert command[command.index('--config') + 1].endswith(
        '/config/osworld/mam_codex_relay_online.yaml')
    assert command[command.index('--mam-config') + 1].endswith(
        '/config/osworld/mam.direct_edit_online.json')
    assert run['environment']['OSWORLD_FILE_BASE_URL'] == run['asset_root']
    assert run['environment']['RSIAGENT_CODEX_MODEL'] == 'gpt-6-sol'
    assert run['environment']['OSWORLD_USER_SIM_PROVIDER'] == 'codex_relay'
    assert run['environment']['OSWORLD_USER_SIM_MODEL'] == 'gpt-6-sol'
    assert '--time-limit' not in command
    assert '--max-iters' not in command
    assert '--total-round-limit' not in command


def test_guest_local_candidate_run_uses_native_batch_and_snapshot_disk():
    run = build_run('task_034', now=datetime(2026, 10, 19, 15, 0),
                    environment={}, candidate_checkpoint_scope='guest_local')
    command = run['command']
    assert command[1:3] == ['-u', str(Path(__file__).resolve().parents[1]
                                   / 'benchmarks/osworld/task.py')]
    assert command[-2:] == ['--candidate-checkpoint-scope', 'guest_local']
    assert run['environment']['OSWORLD_DOCKER_VM_STATE_DIR'] == str(
        Path(run['work']) / 'vm_state')
    assert run['candidate_checkpoint_scope'] == 'guest_local'
