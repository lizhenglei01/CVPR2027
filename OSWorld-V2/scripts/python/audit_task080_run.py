#!/usr/bin/env python3
"""Audit one saved Task080 arm without opening or modifying the VM."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable


WRITE_RE = re.compile(r"\b(type|hotkey|keypress|key|press|drag|write|paste)\b", re.I)


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if path.suffix == ".zstd":
        try:
            import zstandard as zstd
        except ModuleNotFoundError:
            process = subprocess.Popen(["zstdcat", str(path)], stdout=subprocess.PIPE)
            assert process.stdout is not None
            for line in process.stdout:
                if line.strip():
                    yield json.loads(line)
            if process.wait() != 0:
                raise RuntimeError(f"zstdcat failed for {path}")
        else:
            with path.open("rb") as raw, zstd.ZstdDecompressor().stream_reader(raw) as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def is_write_like(action: str) -> bool:
    return bool(WRITE_RE.search(action))


def session_steps(path: Path) -> tuple[int | None, int | None]:
    starts: list[int] = []
    ends: list[int] = []
    for event in jsonl(path):
        kind = event.get("type")
        step = event.get("data", {}).get("step")
        if not isinstance(step, int):
            continue
        if kind == "step/start":
            starts.append(step)
        elif kind == "step/end":
            ends.append(step)
    return (max(starts) if starts else None, max(ends) if ends else None)


def recovery_count(output: Path) -> int:
    candidates = (
        output / "checkpoints/recovery_injections.jsonl",
        output / "recovery_injections.jsonl",
        output / "ours_v2_evidence/ours_v2_gates.jsonl",
    )
    for path in candidates:
        if path.is_file():
            return sum(1 for _ in jsonl(path))
    return 0


def audit(output: Path) -> dict[str, Any]:
    trace = output / "input_osworld/traj.jsonl"
    session = output / "session.jsonl.zstd"
    if not session.is_file():
        metadata = output / "run_metadata.json"
        if metadata.is_file():
            expected = load_json(metadata).get("session_path_expected")
            if expected:
                session = Path(expected)

    actions: list[dict[str, Any]] = []
    if trace.is_file():
        actions = [item for item in jsonl(trace) if isinstance(item.get("action"), str)]
    write_actions = [item for item in actions if is_write_like(item["action"])]
    first_write = write_actions[0].get("step_num") if write_actions else None

    result_path = output / "evaluator_result.json"
    result = load_json(result_path) if result_path.is_file() else {}
    session_start, session_end = session_steps(session) if session.is_file() else (None, None)
    return {
        "output": str(output),
        "session_start_step": session_start,
        "session_end_step": session_end,
        "trace_records": len(actions),
        "first_write_like_gui_action": first_write,
        "write_like_gui_actions": len(write_actions),
        "recovery_records": recovery_count(output),
        "evaluator_status": result.get("status"),
        "partial_score": result.get("partial_score"),
        "binary_score": result.get("binary_score"),
        "session_copy_exists": (output / "session.jsonl.zstd").is_file(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.output.resolve()), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
