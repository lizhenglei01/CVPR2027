#!/usr/bin/env python3
"""Thin DeepSeek Harness -> official AgentDebugX trajectory adapter.

This module deliberately delegates the schema conversion to the first-party
bridge shipped inside ``third_party/AgentDebugX``.  It does not implement a
diagnoser, recovery policy, or CUADebug-style replacement.

The output is an AgentDebugX ``AgentTrajectory`` JSON file.  GUI RCA still
needs a source OSWorld trajectory directory with one preserved screenshot per
step; this adapter refuses to pretend that a single overwritten Harness
``osworld_screen.png`` is historical evidence.
"""

from __future__ import annotations

import argparse
import io
import importlib.metadata
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
BRIDGE_PATH = (
    REPO_ROOT
    / "third_party"
    / "AgentDebugX"
    / "integrations"
    / "dsh-agentdebugx"
    / "bridge"
    / "agentdebug_bridge.py"
)


def _maybe_decompress(raw: bytes, path: Path) -> bytes:
    """Read both sized and streaming zstd frames emitted by Harness."""

    if not path.name.endswith((".zst", ".zstd")):
        return raw
    try:
        import zstandard as zstd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "reading .zstd requires zstandard in the AgentDebugX environment"
        ) from exc
    # Harness writes streaming frames without a content-size header.  The
    # stream reader handles those frames as well as ordinary sized frames.
    with zstd.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as reader:
        return reader.read()


def _load_official_bridge() -> Any:
    """Load the first-party bridge without copying or shadowing its code."""

    if not BRIDGE_PATH.is_file():
        raise FileNotFoundError(f"official AgentDebugX bridge not found: {BRIDGE_PATH}")
    spec = importlib.util.spec_from_file_location(
        "agentdebugx_first_party_dsh_bridge", BRIDGE_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load official bridge: {BRIDGE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_json_or_jsonl(path: Path) -> dict[str, Any]:
    """Read a public Harness snapshot or the JSONL export used by our runs."""

    raw = _maybe_decompress(path.read_bytes(), path)

    text = raw.decode("utf-8")
    payload = json.loads(text)
    if isinstance(payload, dict) and isinstance(payload.get("events"), list):
        return payload
    if isinstance(payload, dict) and payload.get("type") == "session":
        # A single JSON object is accepted as a header only for explicit
        # snapshots; a normal JSONL session is handled below.
        raise ValueError(
            "session JSON object is missing its events list; use the complete JSONL export"
        )

    raise ValueError("expected a Harness snapshot object with an events list")


def _read_harness_jsonl(path: Path) -> dict[str, Any]:
    """Reconstruct the public snapshot shape from a Harness JSONL session."""

    raw = _maybe_decompress(path.read_bytes(), path)

    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows or not isinstance(rows[0], dict) or rows[0].get("type") != "session":
        raise ValueError("Harness JSONL must start with a type=session header")
    header = rows[0]
    return {
        "id": header.get("id", path.stem),
        "header": {
            key: header[key]
            for key in ("cwd", "version", "createdAt", "delegationDepth")
            if key in header
        },
        "events": rows[1:],
    }


def convert_session(input_path: Path, output_path: Path) -> dict[str, Any]:
    """Convert with the first-party AgentDebugX DSH bridge and write JSON."""

    # JSONL is the format emitted by the OSWorld DeepSeek runs in this repo.
    # A snapshot object is also supported for bridge/API interoperability.
    try:
        snapshot = _read_harness_jsonl(input_path)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        snapshot = _read_json_or_jsonl(input_path)

    bridge = _load_official_bridge()
    trajectory = bridge.session_to_trajectory(snapshot)
    result = bridge.model_to_dict(trajectory)
    metadata = result.setdefault("metadata", {})
    metadata.update(
        {
            "adapter": "third_party/AgentDebugX/integrations/dsh-agentdebugx/bridge/agentdebug_bridge.py",
            "adapter_entrypoint": "session_to_trajectory",
            "adapter_source_session": str(input_path.resolve()),
            "agentdebugx_version": importlib.metadata.version("agentdebugx"),
            "screenshot_evidence": "not embedded by Harness session conversion; use preserved OSWorld screenshots for gui-rca",
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def _assistant_text_by_step(snapshot: dict[str, Any]) -> dict[int, str]:
    """Collect assembled Harness assistant text without interpreting RCA."""

    out: dict[int, list[str]] = {}
    for raw in snapshot.get("events", []):
        if not isinstance(raw, dict) or raw.get("type") != "assistant/message":
            continue
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        step = data.get("step")
        if not isinstance(step, int):
            continue
        message = data.get("message") if isinstance(data.get("message"), dict) else {}
        content = message.get("content", [])
        chunks: list[str] = []
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") in {"text", "reasoning"} and block.get("text"):
                    chunks.append(str(block["text"]))
        if chunks:
            out.setdefault(step, []).extend(chunks)
    return {step: "\n".join(parts) for step, parts in out.items()}


def _action_text(name: str, arguments: Any) -> str:
    """Render a Harness tool call as an inspectable OSWorld action string."""

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return f"{name}({arguments})"
    if isinstance(arguments, dict):
        args = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
        return f"{name}({args})"
    return f"{name}({arguments!r})"


def build_osworld_gui_input(
    input_path: Path,
    screenshot_dir: Path,
    output_dir: Path,
    *,
    max_step: int | None = None,
) -> dict[str, Any]:
    """Create an OSWorld GUI-RCA directory from a Harness session.

    This is an evidence-preserving format adapter only. It requires one
    screenshot named ``step_<n>.png`` (or ``step_<n>_*.png``) for every logical
    Harness step containing a tool call. Missing images are a hard error.
    """

    try:
        snapshot = _read_harness_jsonl(input_path)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        snapshot = _read_json_or_jsonl(input_path)

    tool_steps: dict[int, dict[str, Any]] = {}
    for raw in snapshot.get("events", []):
        if not isinstance(raw, dict) or raw.get("type") != "tool/call":
            continue
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        step = data.get("step")
        if not isinstance(step, int):
            continue
        if max_step is not None and step > max_step:
            continue
        if step in tool_steps:
            raise ValueError(f"Harness step {step} contains multiple tool calls")
        tool_steps[step] = data

    if not tool_steps:
        raise ValueError("Harness session contains no tool/call events")

    assistant_text = _assistant_text_by_step(snapshot)
    resolved_screens: dict[int, Path] = {}
    missing: list[int] = []
    for step in sorted(tool_steps):
        candidates = [screenshot_dir / f"step_{step}.png"]
        candidates.extend(sorted(screenshot_dir.glob(f"step_{step}_*.png")))
        source = next((candidate for candidate in candidates if candidate.is_file()), None)
        if source is None:
            missing.append(step)
            continue
        resolved_screens[step] = source

    if missing:
        shown = ", ".join(map(str, missing[:12]))
        suffix = "..." if len(missing) > 12 else ""
        raise ValueError(
            f"missing historical screenshots for {len(missing)} Harness steps: {shown}{suffix}; "
            "refusing to create invalid GUI-RCA evidence"
        )

    output_screens = output_dir / "screenshots"
    output_screens.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for step in sorted(tool_steps):
        destination = output_screens / f"step_{step:04d}.png"
        shutil.copy2(resolved_screens[step], destination)
        arguments = tool_steps[step].get("arguments", {})
        records.append(
            {
                "step_num": step,
                "action": _action_text(str(tool_steps[step].get("name", "tool")), arguments),
                "response": assistant_text.get(step, ""),
                "reward": 0,
                "done": False,
                "info": {},
                "screenshot_file": f"screenshots/{destination.name}",
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "traj.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    (output_dir / "adapter_metadata.json").write_text(
        json.dumps(
            {
                "source_session": str(input_path.resolve()),
                "source_screenshot_dir": str(screenshot_dir.resolve()),
                "logical_steps": len(records),
                "adapter": "agentdebugx_official_adapter.build_osworld_gui_input",
                "evidence_policy": "one preserved screenshot per Harness tool step",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"output_dir": str(output_dir.resolve()), "logical_steps": len(records)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Harness session JSONL/JSON snapshot")
    parser.add_argument("--out", required=True, type=Path, help="AgentDebugX trajectory JSON")
    parser.add_argument(
        "--gui-osworld-out",
        type=Path,
        help="Optional OSWorld GUI-RCA input directory; requires --screenshot-dir",
    )
    parser.add_argument(
        "--screenshot-dir",
        type=Path,
        help="Directory containing preserved step_<n>.png screenshots for GUI RCA",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        help="Optional logical Harness step cutoff for a checkpoint trace",
    )
    args = parser.parse_args()

    try:
        result = convert_session(args.input, args.out)
        gui_result = None
        if args.gui_osworld_out is not None:
            if args.screenshot_dir is None:
                raise ValueError("--gui-osworld-out requires --screenshot-dir")
            gui_result = build_osworld_gui_input(
                args.input,
                args.screenshot_dir,
                args.gui_osworld_out,
                max_step=args.max_step,
            )
    except Exception as exc:  # concise CLI error; preserve traceback for callers
        print(f"agentdebugx adapter failed: {exc}", file=sys.stderr)
        return 2

    events = result.get("events", [])
    print("official_adapter=AgentDebugX dsh-agentdebugx session_to_trajectory")
    print(f"trace_id={result.get('trace_id')}")
    print(f"framework={result.get('framework')}")
    print(f"events={len(events)}")
    print(f"output={args.out.resolve()}")
    if gui_result is not None:
        print(f"gui_osworld_steps={gui_result['logical_steps']}")
        print(f"gui_osworld_out={gui_result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
