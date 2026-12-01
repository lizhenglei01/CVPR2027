"""Round-boundary VM and Harness checkpoint helpers for Docker/QEMU runs.

QEMU's qcow2 overlay contains named ``savevm`` snapshots (RAM + device state).
The base OSWorld image stays read-only; each run owns a sparse writable overlay.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.longhorizon_osworld.score_expectation import parse_plan_expectation_mapping


CHECKPOINT_SCHEMA = 1


def snapshot_name(round_index: int) -> str:
    return f"lh_round_{int(round_index):03d}"


def round_checkpoint_reasons(
    *,
    round_index: int,
    max_rounds: int,
    interval: int,
    round_record: Any,
    supervision: dict[str, Any] | None,
    score_expectation_profile: dict[str, Any] | None = None,
) -> list[str]:
    """Choose periodic and event-triggered round checkpoints."""
    record = round_record if isinstance(round_record, dict) else getattr(round_record, "__dict__", {})
    supervision = supervision if isinstance(supervision, dict) else {}
    evidence = supervision.get("evidence") if isinstance(supervision.get("evidence"), dict) else {}
    reasons: list[str] = []
    interval = max(1, int(interval))
    if (int(round_index) - 1) % interval == 0:
        reasons.append("periodic")
    if int(round_index) >= int(max_rounds):
        reasons.append("last_configured_round")

    route = record.get("next_step")
    next_step = str(getattr(route, "value", route or "")).lower()
    if next_step in {"done", "blocked", "ask"}:
        reasons.append(f"manager_{next_step}")
    if str(supervision.get("decision") or "").lower() == "stop":
        reasons.append("supervisor_stop")

    score = record.get("subtask_score") if isinstance(record.get("subtask_score"), dict) else {}
    status = str(score.get("status") or "").upper()
    target_status = str(score.get("target_status") or "").upper()
    preserved_constraints = str(score.get("preserved_constraints") or "").upper()
    if (
        status == "PASS"
        and target_status == "PASS"
        and preserved_constraints == "PASS"
    ):
        # A fully verified subtask is a generic recovery point. It does not
        # depend on task IDs, forecast part IDs, or task-specific wording.
        reasons.append("verified_subtask_complete")
    if status in {"FAIL", "PARTIAL"} or target_status == "FAIL":
        reasons.append("explicit_subtask_failure")
    for role_key in ("manager_status", "executor_status", "auditor_status"):
        role_status = record.get(role_key) if isinstance(record.get(role_key), dict) else {}
        if str(role_status.get("status") or "").lower() in {"failed", "error", "timeout", "cancelled"}:
            reasons.append(f"runtime_failure_{role_key.removesuffix('_status')}")
    if evidence.get("score_changed_observed") is True or evidence.get("score_progress_observed") is True:
        reasons.append("score_changed")

    mapping = parse_plan_expectation_mapping(
        str(record.get("plan_text") or ""), score_expectation_profile
    )
    if (
        mapping.get("expected_part_ids")
        and mapping.get("expected_part_progress") == "complete"
        and status == "PASS"
        and target_status == "PASS"
    ):
        reasons.append("predicted_part_completed")
    return list(dict.fromkeys(reasons))


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _workspace_checkpoint(workspace: Path, checkpoint_dir: Path) -> dict[str, Any]:
    """Save small mutable ledgers and offsets for append-only evidence logs."""
    state_dir = checkpoint_dir / "framework_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    copied_json: list[str] = []
    jsonl_offsets: dict[str, int] = {}
    excluded_parts = {"codex_relay", "manual_relay"}
    for source in workspace.rglob("*"):
        if not source.is_file() or excluded_parts.intersection(source.parts):
            continue
        relative = source.relative_to(workspace)
        if source.suffix == ".json":
            target = state_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied_json.append(relative.as_posix())
        elif source.suffix == ".jsonl":
            jsonl_offsets[relative.as_posix()] = source.stat().st_size
    return {"json_files": copied_json, "jsonl_byte_offsets": jsonl_offsets}


def save_round_checkpoint(
    *,
    run_dir: str | Path,
    workspace: str | Path,
    round_index: int,
    task_id: str,
    run_id: str,
    provider: Any,
    path_to_vm: str,
    round_record: Any,
    desktop_state: dict[str, Any] | None = None,
    screenshot_capture: Any | None = None,
    checkpoint_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Ask QEMU to snapshot the live guest, then atomically publish its manifest."""
    root = Path(run_dir).resolve()
    workspace_path = Path(workspace).resolve()
    checkpoint_dir = root / "round_checkpoints" / f"round_{int(round_index):03d}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    name = snapshot_name(round_index)
    vm_state_dir = root / "vm_state"
    overlay = vm_state_dir / "boot.qcow2"
    if not overlay.is_file():
        raise FileNotFoundError(f"per-run QEMU overlay is missing: {overlay}")

    # Do not publish a usable manifest unless QEMU confirms the named snapshot.
    monitor_result = provider.save_state(path_to_vm, name)
    screenshot_info: dict[str, Any] = {"status": "unavailable"}
    if screenshot_capture is not None:
        try:
            screenshot = screenshot_capture()
            if isinstance(screenshot, bytes) and screenshot:
                extension = "png" if screenshot.startswith(b"\x89PNG\r\n\x1a\n") else "jpg"
                screenshot_path = checkpoint_dir / f"desktop.{extension}"
                _atomic_bytes(screenshot_path, screenshot)
                screenshot_info = {
                    "status": "saved",
                    "path": screenshot_path.name,
                    "byte_length": len(screenshot),
                }
            else:
                screenshot_info = {"status": "unavailable", "reason": "controller returned no image bytes"}
        except Exception as exc:
            screenshot_info = {"status": "capture_error", "reason": f"{type(exc).__name__}: {exc}"}
    round_payload = round_record
    if hasattr(round_record, "__dataclass_fields__"):
        from dataclasses import asdict

        round_payload = asdict(round_record)
    elif not isinstance(round_record, dict):
        round_payload = {"summary": str(round_record)}
    workspace_state = _workspace_checkpoint(workspace_path, checkpoint_dir)
    manifest = {
        "schema_version": CHECKPOINT_SCHEMA,
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": str(run_id),
        "task_id": str(task_id),
        "round_index": int(round_index),
        "resume_after_round": int(round_index) + 1,
        "checkpoint_reasons": list(checkpoint_reasons or []),
        "vm": {
            "provider": "docker-qemu",
            "qemu_snapshot": name,
            "overlay": "vm_state/boot.qcow2",
            "overlay_size_bytes": overlay.stat().st_size,
            "overlay_allocated_bytes": overlay.stat().st_blocks * 512,
            "state_dir": "vm_state",
            "monitor_confirmation": bool(monitor_result),
        },
        "framework": {
            **workspace_state,
            "round_record": round_payload,
        },
        "desktop_env_state": desktop_state or {},
        "screenshot": screenshot_info,
    }
    _atomic_json(
        checkpoint_dir / "round_state.json",
        {
            "task_id": str(task_id),
            "run_id": str(run_id),
            "round_index": int(round_index),
            "resume_after_round": int(round_index) + 1,
            "checkpoint_reasons": list(checkpoint_reasons or []),
            "round_record": round_payload,
            "desktop_env_state": desktop_state or {},
            "screenshot": screenshot_info,
        },
    )
    _atomic_json(checkpoint_dir / "checkpoint.json", manifest)
    return manifest


def _copy_tree_cow(source: Path, destination: Path) -> None:
    """Copy a VM state directory with reflink where supported, sparse otherwise."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["cp", "-a", "--reflink=auto", "--sparse=always", str(source), str(destination)],
        check=True,
        capture_output=True,
        text=True,
    )


def _prune_harness_to_round(harness_dir: Path, round_index: int) -> None:
    role_dir = harness_dir / "role_orchestration"
    rounds_dir = role_dir / "rounds"
    if rounds_dir.exists():
        for path in rounds_dir.glob("round_*"):
            suffix = path.name.removeprefix("round_")
            if suffix.isdigit() and int(suffix) > round_index:
                shutil.rmtree(path)
    ledger = role_dir / "rounds.jsonl"
    if ledger.exists():
        retained = []
        for line in ledger.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and int(item.get("round_index") or 0) <= round_index:
                retained.append(json.dumps(item, ensure_ascii=False))
        ledger.write_text("\n".join(retained) + ("\n" if retained else ""), encoding="utf-8")
    events = role_dir / "events.jsonl"
    if events.exists():
        retained_events = []
        for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_round = item.get("round") if isinstance(item, dict) else None
            if event_round is None or int(event_round or 0) <= round_index:
                retained_events.append(json.dumps(item, ensure_ascii=False))
        events.write_text("\n".join(retained_events) + ("\n" if retained_events else ""), encoding="utf-8")
    transcript = role_dir / "orchestration_transcript.txt"
    if transcript.exists():
        transcript.unlink()
    for stale in (harness_dir / "report.json", role_dir / "report.json", role_dir / "final_response.txt"):
        stale.unlink(missing_ok=True)


def prepare_resume_branch(
    *,
    root: str | Path,
    source_root: str | Path | None = None,
    source_run_id: str,
    round_index: int,
    branch_run_id: str,
    task_id: str,
    share_vm_state: bool = False,
) -> dict[str, Any]:
    """Create a run directory seeded from a verified round checkpoint.

    By default the VM state is copied with reflink where supported. When
    ``share_vm_state`` is true, the branch points at the source VM state
    directory instead. QEMU then loads the named snapshot in the shared qcow2
    overlay, avoiding a large disk copy; the source run's overlay will continue
    to change as the resumed VM runs.
    """
    root_path = Path(root).resolve()
    source_root_path = Path(source_root).resolve() if source_root is not None else root_path
    source = source_root_path / "runs" / source_run_id
    target = root_path / "runs" / branch_run_id
    source_runs_root = (source_root_path / "runs").resolve()
    runs_root = (root_path / "runs").resolve()
    for run_id, label in ((source_run_id, "source_run_id"), (branch_run_id, "branch_run_id")):
        if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError(f"{label} must be a simple run directory name")
    try:
        source.resolve().relative_to(source_runs_root)
        target.resolve().relative_to(runs_root)
    except ValueError as exc:
        raise ValueError("source and branch must stay inside their respective runs directories") from exc
    if source.resolve() == target.resolve():
        raise ValueError("resume branch must use a new run_id; the source run is immutable")
    if target.exists():
        raise FileExistsError(f"branch run directory already exists: {target}")
    checkpoint_dir = source / "round_checkpoints" / f"round_{int(round_index):03d}"
    manifest_path = checkpoint_dir / "checkpoint.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no checkpoint exists for round {round_index}: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or int(manifest.get("round_index") or 0) != int(round_index):
        raise ValueError("checkpoint manifest is incomplete or has a mismatched round")
    if str(manifest.get("task_id") or "") != str(task_id):
        raise ValueError(
            f"checkpoint belongs to task {manifest.get('task_id')!r}, not requested task {task_id!r}"
        )
    # Never copy a disk image while QEMU may still be writing to it.
    try:
        import docker

        container = docker.from_env().containers.get(f"osworld-{source_run_id}")
        container.reload()
        if container.status == "running":
            raise RuntimeError("source run still has a running QEMU container; wait for it to stop before branching")
    except docker.errors.NotFound:
        pass
    source_vm_state = source / str(manifest.get("vm", {}).get("state_dir") or "vm_state")
    overlay = source_vm_state / "boot.qcow2"
    if not overlay.is_file() or overlay.stat().st_size == 0:
        raise FileNotFoundError(f"checkpoint VM overlay is missing or empty: {overlay}")
    if not all((source_vm_state / "runtime" / name).is_file() for name in ("install.sh", "proc.sh", "boot.sh")):
        raise FileNotFoundError("checkpoint is missing the pinned persistent-disk/CPU/firmware helpers")

    target.mkdir(parents=True)
    try:
        if share_vm_state:
            os.symlink(source_vm_state.resolve(), target / "vm_state", target_is_directory=True)
        else:
            _copy_tree_cow(source_vm_state, target / "vm_state")
        source_workspace = source / "workspace"
        if source_workspace.is_dir():
            shutil.copytree(
                source_workspace,
                target / "workspace",
                ignore=shutil.ignore_patterns("codex_relay", "manual_relay"),
            )
        framework = manifest.get("framework") if isinstance(manifest.get("framework"), dict) else {}
        state_root = checkpoint_dir / "framework_state"
        expected_json = {str(item) for item in framework.get("json_files", [])}
        workspace_target = target / "workspace"
        if workspace_target.is_dir():
            for existing in workspace_target.rglob("*.json"):
                if not {"codex_relay", "manual_relay"}.intersection(existing.parts):
                    existing.unlink()
            expected_jsonl = set((framework.get("jsonl_byte_offsets") or {}).keys())
            for existing in workspace_target.rglob("*.jsonl"):
                if (
                    not {"codex_relay", "manual_relay"}.intersection(existing.parts)
                    and existing.relative_to(workspace_target).as_posix() not in expected_jsonl
                ):
                    existing.unlink()
        for relative in expected_json:
            source_state = state_root / str(relative)
            destination = target / "workspace" / str(relative)
            if source_state.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_state, destination)
        for relative, byte_count in (framework.get("jsonl_byte_offsets") or {}).items():
            destination = target / "workspace" / str(relative)
            if destination.is_file():
                with destination.open("r+b") as stream:
                    stream.truncate(max(0, int(byte_count)))

        source_harness = source / "lh_harness"
        if source_harness.is_dir():
            shutil.copytree(source_harness, target / "lh_harness")
            _prune_harness_to_round(target / "lh_harness", int(round_index))
        source_supervision = source / "supervision"
        if source_supervision.is_dir():
            shutil.copytree(source_supervision, target / "supervision")
            for path in (target / "supervision").rglob("round_*.json"):
                number = path.stem.removeprefix("round_")
                if number.isdigit() and int(number) > int(round_index):
                    path.unlink()
            supervisor_events = target / "supervision" / "events.jsonl"
            if supervisor_events.is_file():
                retained = []
                for line in supervisor_events.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
                    event_round = payload.get("round") if isinstance(payload, dict) else None
                    if event_round is None or int(event_round or 0) <= int(round_index):
                        retained.append(json.dumps(item, ensure_ascii=False))
                supervisor_events.write_text("\n".join(retained) + ("\n" if retained else ""), encoding="utf-8")
        score_profile = source / "score_expectation.json"
        if score_profile.is_file():
            shutil.copy2(score_profile, target / score_profile.name)
        (target / "parent_run.json").write_text(
            json.dumps(
                {
                    "source_run_id": source_run_id,
                    "source_root": str(source_root_path),
                    "source_round": int(round_index),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "resume_after_round": int(round_index) + 1,
                    "qemu_snapshot": manifest["vm"]["qemu_snapshot"],
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    except Exception:
        vm_state_target = target / "vm_state"
        if vm_state_target.is_symlink():
            vm_state_target.unlink(missing_ok=True)
        shutil.rmtree(target, ignore_errors=True)
        raise
    return manifest
