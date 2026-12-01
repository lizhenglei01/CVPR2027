#!/usr/bin/env python3
"""为官方 LongHorizon CLI 适配 DeepSeek Harness 的薄桥接器。

只负责安全传递提示词、补丁和环境变量，并把官方 CLI 的结果包装成
LongHorizon 已支持的 dsh.result JSONL；不实现 Manager、Executor 或 Auditor。
"""

from __future__ import annotations

import argparse
import json
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path


def emit(*, text: str = "", exit_code: int, error: str = "") -> None:
    record: dict[str, object] = {
        "type": "dsh.result",
        "text": text,
        "is_error": exit_code != 0,
        "exit_code": exit_code,
    }
    if error:
        record["error"] = error
    print(json.dumps(record, ensure_ascii=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--gui-patch", required=True)
    parser.add_argument("--model-patch", required=True)
    args = parser.parse_args()

    try:
        prompt = Path(args.prompt).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        message = f"无法读取 LongHorizon 提示词：{exc}"
        emit(exit_code=2, error=message)
        return 2

    command = [
        args.binary,
        "--profile",
        "headless",
        "--patch",
        args.gui_patch,
        "--patch",
        args.model_patch,
        prompt,
    ]
    try:
        # Stream both channels while the official DSH is running.  The outer
        # LongHorizon supervisor may terminate a slow episode; subprocess.run
        # would discard all output accumulated before that timeout, leaving an
        # apparently empty trajectory and no useful failure evidence.
        process = subprocess.Popen(
            command,
            cwd=os.environ.get("OSWORLD_WORKSPACE") or None,
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        selector = selectors.DefaultSelector()
        assert process.stdout is not None
        assert process.stderr is not None
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        stdout_parts: list[bytes] = []
        stderr_parts: list[bytes] = []
        soft_timeout = max(
            0,
            int(os.environ.get("OSWORLD_EPISODE_TIMEOUT_SECONDS", "0") or 0) - 10,
        )
        soft_stopped = False
        started_at = time.monotonic()
        while selector.get_map():
            for key, _ in selector.select(timeout=0.2):
                chunk = key.fileobj.read(64 * 1024)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                if key.data == "stdout":
                    stdout_parts.append(chunk)
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                else:
                    stderr_parts.append(chunk)
                    # The official LongHorizon command adapter consumes the
                    # child transcript from stdout.  Forwarding DSH stderr to
                    # the parent stderr would make all partial reasoning
                    # disappear when the outer episode times out.
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
            if soft_timeout and not soft_stopped and time.monotonic() - started_at >= soft_timeout and process.poll() is None:
                # Give the child a short chance to flush its current response.
                # The official bridge treats this as an expected step boundary;
                # the parent harness then records the action evidence and
                # writes a checkpoint for the next Manager round.
                soft_stopped = True
                process.terminate()
            if process.poll() is not None and not selector.get_map():
                break
        exit_code = process.wait()
        stdout_text = b"".join(stdout_parts).decode("utf-8", errors="replace")
        stderr_text = b"".join(stderr_parts).decode("utf-8", errors="replace")
    except OSError as exc:
        message = f"无法启动官方 DeepSeek Harness：{exc}"
        emit(exit_code=127, error=message)
        return 127

    # DSH 的不同运行模式可能把可见回答写到 stdout 或 stderr；桥接器
    # 保留两者，LongHorizon 只接收一个官方兼容的 dsh.result 记录。
    parts = [part.strip() for part in (stdout_text, stderr_text) if part.strip()]
    output = "\n\n".join(parts)
    if soft_stopped:
        # The parent adapter converts this marker into a recoverable timeout
        # so the Manager writes the progress checkpoint instead of treating a
        # deliberately flushed episode as a successful completion.
        output = "__OSWORLD_SOFT_CHECKPOINT__\n" + output
    expected_boundary = os.environ.get("OSWORLD_EXPECT_STEP_BOUNDARY") == "1"
    normalized_exit_code = 0 if (expected_boundary and (exit_code != 0 or soft_stopped)) else exit_code
    emit(
        text=output,
        exit_code=normalized_exit_code,
        error=(output[-4000:] if normalized_exit_code else ""),
    )
    return normalized_exit_code


if __name__ == "__main__":
    raise SystemExit(main())
