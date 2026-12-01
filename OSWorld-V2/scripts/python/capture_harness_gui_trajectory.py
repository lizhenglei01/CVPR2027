#!/usr/bin/env python3
"""Capture a live DeepSeek Harness GUI trace for official AgentDebugX RCA.

Harness stores the screenshot returned by ``computer(action="screenshot")`` at
one mutable path. This recorder watches the live JSONL session and, when given
an OSWorld VM URL, fetches a fresh read-only screenshot after each completed
state-changing ``computer`` action. Without a VM URL it falls back to the
mutable path and binds an explicit screenshot result to the preceding action.
Both modes produce the per-action screenshots required by AgentDebugX's
OSWorld input convention only when the source image is actually available.

Run this before starting a Harness session.  It is intentionally a recorder
only: it never sends a Harness request, changes the desktop, or makes a
diagnosis/recovery decision.  It must not be run retrospectively against an
old session whose screenshot path has already been overwritten.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import time
from urllib.request import urlopen
from pathlib import Path
from typing import Any


def _read_zstd_snapshot(path: Path) -> bytes:
    """Decompress all complete data currently visible in a growing DSH log."""

    try:
        import zstandard as zstd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "reading a live .zstd Harness session requires the zstandard package"
        ) from exc

    raw = path.read_bytes()
    output: list[bytes] = []
    try:
        with zstd.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as reader:
            while True:
                chunk = reader.read(1024 * 1024)
                if not chunk:
                    break
                output.append(chunk)
    except (zstd.ZstdError, EOFError):
        # A writer may be between append operations. Keep the complete frames
        # already decoded and let the next poll retry the trailing frame.
        pass
    return b"".join(output)


def _read_session_snapshot(path: Path) -> bytes:
    if path.name.endswith((".zst", ".zstd")):
        return _read_zstd_snapshot(path)
    return path.read_bytes()


def _action_text(name: str, arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return f"{name}({arguments})"
    if isinstance(arguments, dict):
        args = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
        return f"{name}({args})"
    return f"{name}({arguments!r})"


def _arguments(data: dict[str, Any]) -> dict[str, Any]:
    value = data.get("arguments", {})
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _assistant_text_by_step(events: list[dict[str, Any]]) -> dict[int, str]:
    out: dict[int, list[str]] = {}
    for raw in events:
        if raw.get("type") != "assistant/message":
            continue
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        step = data.get("step")
        message = data.get("message") if isinstance(data.get("message"), dict) else {}
        if not isinstance(step, int) or not isinstance(message, dict):
            continue
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        text = [
            str(block["text"])
            for block in content
            if isinstance(block, dict)
            and block.get("type") in {"text", "reasoning"}
            and block.get("text")
        ]
        if text:
            out.setdefault(step, []).extend(text)
    return {step: "\n".join(parts) for step, parts in out.items()}


class LiveCapture:
    def __init__(
        self,
        screenshot_path: Path,
        output_dir: Path,
        vm_url: str | None = None,
    ) -> None:
        self.screenshot_path = screenshot_path
        self.output_dir = output_dir
        self.vm_url = vm_url.rstrip("/") if vm_url else None
        self.screenshot_dir = output_dir / "screenshots"
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self.tool_calls: dict[str, dict[str, Any]] = {}
        self.pending_actions: list[dict[str, Any]] = []
        self.assistant_text: dict[int, str] = {}
        self.records = 0
        self.initial_saved = False

    def _copy_current_screenshot(self, destination: Path) -> str:
        if self.vm_url:
            with urlopen(f"{self.vm_url}/screenshot", timeout=30) as response:
                destination.write_bytes(response.read())
            return "fresh_vm_after_computer_action"
        if not self.screenshot_path.is_file():
            raise FileNotFoundError(f"Harness screenshot not found: {self.screenshot_path}")
        shutil.copy2(self.screenshot_path, destination)
        return "mutable_harness_screenshot_path"

    def _record_action(self, action: dict[str, Any]) -> None:
        step = int(action["step"])
        destination = self.screenshot_dir / f"step_{step:04d}.png"
        screenshot_source = self._copy_current_screenshot(destination)
        record = {
            "step_num": step,
            "action": _action_text(str(action["name"]), action["arguments"]),
            "response": self.assistant_text.get(step, ""),
            "reward": 0,
            "done": False,
            "info": {},
            "screenshot_file": f"screenshots/{destination.name}",
            "screenshot_source": screenshot_source,
        }
        with (self.output_dir / "traj.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records += 1

    def observe(self, raw: dict[str, Any]) -> None:
        event_type = raw.get("type")
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        if event_type == "assistant/message":
            step = data.get("step")
            message = data.get("message") if isinstance(data.get("message"), dict) else {}
            content = message.get("content", [])
            text = [
                str(block["text"])
                for block in content
                if isinstance(block, dict)
                and block.get("type") in {"text", "reasoning"}
                and block.get("text")
            ] if isinstance(content, list) else []
            if isinstance(step, int) and text:
                self.assistant_text[step] = "\n".join(text)
            return

        if event_type == "tool/call":
            call_id = str(data.get("callId") or raw.get("seq") or "")
            name = str(data.get("name") or "")
            call = {"step": data.get("step"), "name": name, "arguments": data.get("arguments", {})}
            self.tool_calls[call_id] = call
            arguments = _arguments(data)
            if (
                name == "computer"
                and arguments.get("action") != "screenshot"
                and not self.vm_url
            ):
                if isinstance(call["step"], int):
                    self.pending_actions.append(call)
            return

        if event_type != "tool/result":
            return
        message = data.get("message") if isinstance(data.get("message"), dict) else {}
        source = message.get("source") if isinstance(message.get("source"), dict) else {}
        call_id = str(source.get("callId") or "")
        call = self.tool_calls.get(call_id)
        if not call:
            return
        arguments = _arguments(call)
        if call.get("name") != "computer":
            return

        # With a VM URL, fetch a fresh screenshot immediately after every
        # state-changing computer result. This does not add a Harness step or
        # mutate the desktop; it only reads the VM's current screen.
        if arguments.get("action") != "screenshot" and self.vm_url:
            self._record_action(call)
            return

        if arguments.get("action") != "screenshot":
            return

        # Without a VM URL, the screenshot result is the completed observation
        # after the oldest pending state-changing computer action. For the
        # first screenshot it is the initial state instead.
        if self.pending_actions:
            action = self.pending_actions.pop(0)
            self._record_action(action)
        elif not self.initial_saved:
            self._copy_current_screenshot(self.output_dir / "step_0_initial.png")
            self.initial_saved = True

    def finish(self, source_session: Path) -> None:
        metadata = {
            "source_session": str(source_session.resolve()),
            "source_screenshot": str(self.screenshot_path.resolve()),
            "vm_url": self.vm_url,
            "logical_action_records": self.records,
            "initial_screenshot": "step_0_initial.png" if self.initial_saved else None,
            "adapter": "capture_harness_gui_trajectory.py",
            "evidence_policy": "copy screenshot result after each state-changing computer action",
        }
        (self.output_dir / "adapter_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def capture(
    session_path: Path,
    screenshot_path: Path,
    output_dir: Path,
    *,
    vm_url: str | None,
    stop_file: Path | None,
    poll_interval: float,
    once: bool,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_dir / "traj.jsonl"
    if trajectory_path.exists() and trajectory_path.stat().st_size:
        raise FileExistsError(
            f"refusing to append to existing trajectory: {trajectory_path}; use a new output directory"
        )

    capture_state = LiveCapture(screenshot_path, output_dir, vm_url)
    offset = 0
    pending = b""
    last_source_size = -1
    seen_header = False
    while True:
        if session_path.is_file():
            source_size = session_path.stat().st_size
            if source_size != last_source_size:
                snapshot = _read_session_snapshot(session_path)
                new_data = snapshot[offset:]
                offset = len(snapshot)
                last_source_size = source_size
                pending += new_data
                complete, separator, pending = pending.rpartition(b"\n")
                if separator:
                    for line in complete.splitlines():
                        if not line.strip():
                            continue
                        raw = json.loads(line.decode("utf-8"))
                        if not seen_header and raw.get("type") == "session":
                            seen_header = True
                        capture_state.observe(raw)
            if once:
                break
        if stop_file is not None and stop_file.exists():
            break
        if not once:
            time.sleep(poll_interval)
        else:
            break

    capture_state.finish(session_path)
    print(f"captured_records={capture_state.records}")
    print(f"output={output_dir.resolve()}")
    if not seen_header:
        print("warning=session header was not observed", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True, help="live Harness session JSONL")
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=Path("/home/lzl/dsh_task080_workspace/osworld_screen.png"),
        help="mutable screenshot path written by Harness",
    )
    parser.add_argument("--out", type=Path, required=True, help="new OSWorld trajectory directory")
    parser.add_argument("--poll-interval", type=float, default=0.2)
    parser.add_argument(
        "--vm-url",
        default=None,
        help=(
            "optional OSWorld VM base URL; when set, fetch /screenshot after "
            "every state-changing computer action for historical evidence"
        ),
    )
    parser.add_argument(
        "--stop-file",
        type=Path,
        help="optional file whose creation requests a clean recorder shutdown",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="process the current file and exit; use only while the session is live",
    )
    args = parser.parse_args()
    try:
        return capture(
            args.session,
            args.screenshot,
            args.out,
            vm_url=args.vm_url,
            stop_file=args.stop_file,
            poll_interval=args.poll_interval,
            once=args.once,
        )
    except Exception as exc:
        print(f"harness GUI capture failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
