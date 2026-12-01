#!/usr/bin/env python3
"""Run the official AgentDebugX diagnosis at saved OSWorld checkpoints.

This is an orchestration/evidence wrapper.  AgentDebugX remains responsible
for ingest, heuristic diagnosis, or GUI RCA; this script only slices an
already-recorded trajectory, preserves its screenshots, invokes the official
CLI, and records the command/result metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AGENTDEBUG = REPO_ROOT / ".venv-agentdebugx" / "bin" / "agentdebug"


def _load_records(source_dir: Path) -> list[dict[str, Any]]:
    path = source_dir / "traj.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"OSWorld trajectory not found: {path}")
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record, dict) and isinstance(record.get("step_num"), int):
            records.append(record)
    records.sort(key=lambda record: record["step_num"])
    if not records:
        raise ValueError(f"trajectory has no numbered records: {path}")
    return records


def _copy_checkpoint_input(
    source_dir: Path,
    records: list[dict[str, Any]],
    checkpoint: int,
    destination: Path,
) -> int:
    selected = [record for record in records if record["step_num"] <= checkpoint]
    if not selected:
        raise ValueError(f"no trajectory records at or before checkpoint {checkpoint}")
    missing: list[str] = []
    for record in selected:
        screenshot_file = record.get("screenshot_file")
        if not isinstance(screenshot_file, str) or not screenshot_file:
            missing.append(f"step {record['step_num']}: no screenshot_file")
            continue
        source = source_dir / screenshot_file
        if not source.is_file():
            missing.append(f"step {record['step_num']}: {source}")
    if missing:
        shown = "; ".join(missing[:10])
        suffix = " ..." if len(missing) > 10 else ""
        raise ValueError(
            f"checkpoint {checkpoint} has {len(missing)} missing screenshots; "
            f"refusing to run RCA: {shown}{suffix}"
        )

    destination.mkdir(parents=True, exist_ok=True)
    for record in selected:
        screenshot_file = record["screenshot_file"]
        source = source_dir / screenshot_file
        target = destination / screenshot_file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    initial = source_dir / "step_0_initial.png"
    if initial.is_file():
        shutil.copy2(initial, destination / initial.name)
    (destination / "traj.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in selected),
        encoding="utf-8",
    )
    for name in ("result.txt", "result.json", "task_info.json"):
        optional = source_dir / name
        if optional.is_file():
            shutil.copy2(optional, destination / name)
    return len(selected)


def _run(command: list[str], output_path: Path, env: dict[str, str]) -> int:
    completed = subprocess.run(command, capture_output=True, text=True, env=env)
    output_path.write_text(
        json.dumps(
            {
                "command": command,
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return completed.returncode


def run_checkpoints(
    source_dir: Path,
    output_dir: Path,
    checkpoints: list[int],
    *,
    agentdebug_bin: Path,
    mode: str,
) -> int:
    records = _load_records(source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    summary: dict[str, Any] = {
        "source_dir": str(source_dir.resolve()),
        "mode": mode,
        "checkpoints": checkpoints,
        "agentdebug_bin": str(agentdebug_bin.resolve()),
        "agentdebugx_official": True,
        "results": [],
    }
    any_failure = False
    for checkpoint in checkpoints:
        if checkpoint <= 0:
            raise ValueError(f"checkpoint must be positive: {checkpoint}")
        checkpoint_dir = output_dir / f"checkpoint_{checkpoint:03d}"
        input_dir = checkpoint_dir / "osworld_input"
        normalized = checkpoint_dir / "normalized_trace.json"
        report = checkpoint_dir / "agentdebug_report.json"
        try:
            selected_count = _copy_checkpoint_input(
                source_dir, records, checkpoint, input_dir
            )
            ingest_cmd = [
                str(agentdebug_bin),
                "ingest",
                str(input_dir),
                "--format",
                "osworld",
                "--out",
                str(normalized),
            ]
            ingest_rc = _run(ingest_cmd, checkpoint_dir / "ingest_command.json", env)
            if ingest_rc:
                raise RuntimeError(f"official ingest returned {ingest_rc}")
            diagnose_cmd = [
                str(agentdebug_bin),
                "diagnose",
                str(normalized),
                "--mode",
                mode,
                "--attributor",
                "none",
                "--recovery",
                "none",
                "--out",
                str(report),
            ]
            diagnose_rc = _run(
                diagnose_cmd, checkpoint_dir / "diagnose_command.json", env
            )
            if diagnose_rc:
                raise RuntimeError(f"official diagnose returned {diagnose_rc}")
            report_data = json.loads(report.read_text(encoding="utf-8"))
            result = {
                "checkpoint": checkpoint,
                "records": selected_count,
                "status": "ok",
                "report_id": report_data.get("report_id"),
                "summary": report_data.get("summary"),
                "root_cause_step_index": report_data.get("root_cause_step_index"),
                "findings": len(report_data.get("findings") or []),
            }
        except Exception as exc:
            any_failure = True
            result = {
                "checkpoint": checkpoint,
                "status": "error",
                "error": str(exc),
            }
        summary["results"].append(result)
        (checkpoint_dir / "checkpoint_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if any_failure else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="OSWorld trace directory")
    parser.add_argument("--out", type=Path, required=True, help="checkpoint evidence directory")
    parser.add_argument(
        "--checkpoints",
        default="50,100,150,200,250,300,350,400,450,500",
        help="comma-separated logical step cutoffs",
    )
    parser.add_argument(
        "--mode", choices=("heuristic", "gui-rca"), default="heuristic"
    )
    parser.add_argument(
        "--agentdebug-bin",
        type=Path,
        default=Path(os.environ.get("AGENTDEBUGX_BIN", str(DEFAULT_AGENTDEBUG))),
    )
    args = parser.parse_args()
    try:
        checkpoints = [int(item.strip()) for item in args.checkpoints.split(",") if item.strip()]
        return run_checkpoints(
            args.source,
            args.out,
            checkpoints,
            agentdebug_bin=args.agentdebug_bin,
            mode=args.mode,
        )
    except Exception as exc:
        print(f"checkpoint runner failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
