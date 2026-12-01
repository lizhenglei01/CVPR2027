from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments.longhorizon_osworld.vm_checkpoint import (
    prepare_resume_branch,
    save_round_checkpoint,
)


class _FakeProvider:
    def __init__(self) -> None:
        self.saved: list[str] = []

    def save_state(self, _path: str, name: str) -> dict[str, str]:
        self.saved.append(name)
        return {"snapshot_name": name}


def _create_qcow2(path: Path) -> None:
    subprocess.run(
        ["qemu-img", "create", "-f", "qcow2", str(path), "2M"],
        check=True,
        capture_output=True,
        text=True,
    )


class VMRoundCheckpointTests(unittest.TestCase):
    def test_round_save_publishes_manifest_only_after_vm_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            workspace = run_dir / "workspace"
            vm_state = run_dir / "vm_state"
            workspace.mkdir(parents=True)
            vm_state.mkdir()
            _create_qcow2(vm_state / "boot.qcow2")
            (vm_state / "runtime").mkdir()
            (vm_state / "runtime" / "install.sh").write_text("patched")
            (vm_state / "runtime" / "proc.sh").write_text("patched")
            (vm_state / "runtime" / "boot.sh").write_text("patched")
            (workspace / "semantic_progress.json").write_text('{"active_step_id":"S0002"}\n')
            (workspace / "task_facts.json").write_text('{"confirmed_facts":[{"fact_id":"F001"}]}\n')
            (workspace / "events.jsonl").write_text('{"round":1}\n')
            provider = _FakeProvider()

            manifest = save_round_checkpoint(
                run_dir=run_dir,
                workspace=workspace,
                round_index=1,
                task_id="027",
                run_id="source",
                provider=provider,
                path_to_vm="base.qcow2",
                round_record={"round_index": 1, "task_state": "target ready"},
                screenshot_capture=lambda: b"\x89PNG\r\n\x1a\nsmoke",
            )

            self.assertEqual(provider.saved, ["lh_round_001"])
            self.assertEqual(manifest["resume_after_round"], 2)
            checkpoint_dir = run_dir / "round_checkpoints" / "round_001"
            self.assertTrue((checkpoint_dir / "checkpoint.json").is_file())
            self.assertTrue((checkpoint_dir / "desktop.png").is_file())
            saved_round_state = json.loads((checkpoint_dir / "round_state.json").read_text())
            self.assertEqual(saved_round_state["screenshot"]["status"], "saved")
            self.assertEqual(
                json.loads((checkpoint_dir / "framework_state" / "semantic_progress.json").read_text()),
                {"active_step_id": "S0002"},
            )
            self.assertEqual(
                json.loads((checkpoint_dir / "framework_state" / "task_facts.json").read_text()),
                {"confirmed_facts": [{"fact_id": "F001"}]},
            )

    def test_resume_branch_restores_round_scoped_harness_state_and_keeps_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "runs" / "source"
            vm_state = source / "vm_state"
            workspace = source / "workspace"
            checkpoint_dir = source / "round_checkpoints" / "round_002"
            role_dir = source / "lh_harness" / "role_orchestration"
            vm_state.mkdir(parents=True)
            workspace.mkdir(parents=True)
            checkpoint_dir.mkdir(parents=True)
            (role_dir / "rounds" / "round_001").mkdir(parents=True)
            (role_dir / "rounds" / "round_002").mkdir(parents=True)
            (role_dir / "rounds" / "round_003").mkdir(parents=True)
            _create_qcow2(vm_state / "boot.qcow2")
            (vm_state / "runtime").mkdir()
            (vm_state / "runtime" / "install.sh").write_text("patched")
            (vm_state / "runtime" / "proc.sh").write_text("patched")
            (vm_state / "runtime" / "boot.sh").write_text("patched")
            (vm_state / "disk.qcow2").write_bytes(b"sparse-state")
            (workspace / "semantic_progress.json").write_text('{"active_step_id":"future"}\n')
            (workspace / "task_facts.json").write_text('{"confirmed_facts":[{"fact_id":"future"}]}\n')
            (workspace / "events.jsonl").write_text('{"round":1}\n{"round":2}\n{"round":3}\n')
            (workspace / "future.json").write_text('{"should_not_survive":true}\n')
            (role_dir / "rounds.jsonl").write_text(
                '{"round_index":1}\n{"round_index":2}\n{"round_index":3}\n'
            )
            (role_dir / "events.jsonl").write_text(
                '{"event":"round","round":1}\n{"event":"round","round":3}\n'
            )
            (role_dir / "orchestration_transcript.txt").write_text("future content")
            (source / "score_expectation.json").write_text('{"parts":[]}\n')
            (source / "supervision").mkdir(parents=True)
            (source / "supervision" / "events.jsonl").write_text(
                '{"event":"supervisor_decision","payload":{"round":1}}\n'
                '{"event":"supervisor_decision","payload":{"round":2}}\n'
                '{"event":"supervisor_decision","payload":{"round":3}}\n'
            )
            (source / "supervision" / "round_001.json").write_text('{"round":1}\n')
            (source / "supervision" / "round_002.json").write_text('{"round":2}\n')
            (source / "supervision" / "round_003.json").write_text('{"round":3}\n')

            framework_state = checkpoint_dir / "framework_state"
            (framework_state / "semantic_progress.json").parent.mkdir(parents=True)
            (framework_state / "semantic_progress.json").write_text('{"active_step_id":"S0002"}\n')
            (framework_state / "task_facts.json").write_text('{"confirmed_facts":[{"fact_id":"F001","object":"Siri"}]}\n')
            manifest = {
                "schema_version": 1,
                "status": "complete",
                "task_id": "027",
                "round_index": 2,
                "vm": {"state_dir": "vm_state", "qemu_snapshot": "lh_round_002"},
                "framework": {
                    "json_files": ["semantic_progress.json", "task_facts.json"],
                    "jsonl_byte_offsets": {"events.jsonl": len('{"round":1}\n{"round":2}\n')},
                },
            }
            (checkpoint_dir / "checkpoint.json").write_text(json.dumps(manifest))

            restored = prepare_resume_branch(
                root=root,
                source_run_id="source",
                round_index=2,
                branch_run_id="branch",
                task_id="027",
            )

            branch = root / "runs" / "branch"
            self.assertEqual(restored["vm"]["qemu_snapshot"], "lh_round_002")
            self.assertEqual(
                json.loads((branch / "workspace" / "semantic_progress.json").read_text()),
                {"active_step_id": "S0002"},
            )
            self.assertEqual(
                json.loads((branch / "workspace" / "task_facts.json").read_text()),
                {"confirmed_facts": [{"fact_id": "F001", "object": "Siri"}]},
            )
            self.assertFalse((branch / "workspace" / "future.json").exists())
            self.assertEqual(
                len((branch / "workspace" / "events.jsonl").read_bytes()),
                len('{"round":1}\n{"round":2}\n'),
            )
            self.assertFalse((branch / "lh_harness" / "role_orchestration" / "rounds" / "round_003").exists())
            self.assertFalse((branch / "lh_harness" / "role_orchestration" / "orchestration_transcript.txt").exists())
            self.assertTrue((source / "lh_harness" / "role_orchestration" / "rounds" / "round_003").exists())
            self.assertTrue((branch / "parent_run.json").is_file())
            retained_supervision = [
                json.loads(line)
                for line in (branch / "supervision" / "events.jsonl").read_text().splitlines()
            ]
            self.assertEqual([row["payload"]["round"] for row in retained_supervision], [1, 2])
            self.assertFalse((branch / "supervision" / "round_003.json").exists())
            self.assertTrue((source / "supervision" / "round_003.json").exists())


if __name__ == "__main__":
    unittest.main()
