#!/usr/bin/env python3
"""Run independent LongHorizon OSWorld tasks concurrently.

Each task gets its own runner process, run ID, workspace, Codex app-server,
Docker container, and suite log. The underlying single-task runner remains
unchanged and can still be used on its own.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("run_goal_task_gui_only.py")
DEFAULT_PYTHON = REPO_ROOT / ".venv/bin/python"
DEFAULT_ROOT = Path(
    os.environ.get(
        "LONGHORIZON_OSWORLD_ROOT",
        "/mnt/docker_disk/tmp/data",
    )
)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="并行运行多个相互隔离的 LongHorizon OSWorld GUI 任务。"
    )
    parser.add_argument("--task-ids", nargs="+", required=True, help="例如 027 063")
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument(
        "--suite-id",
        default=f"parallel_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--python",
        default=str(DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable)),
        help="运行单任务脚本的 Python；默认优先使用仓库 .venv/bin/python",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不启动任务")
    args, passthrough = parser.parse_known_args()
    if args.max_parallel < 1:
        parser.error("--max-parallel 必须至少为 1")
    if len(set(args.task_ids)) != len(args.task_ids):
        parser.error("--task-ids 中不能重复")
    if any(not re.fullmatch(r"\d{3}", task_id) for task_id in args.task_ids):
        parser.error("任务 ID 必须是三位数字，例如 027")
    reserved = {"--task-id", "--run-id", "--root"}
    if any(token.split("=", 1)[0] in reserved for token in passthrough):
        parser.error("--task-id、--run-id、--root 由并行调度器分别设置")
    return args, passthrough


async def run_suite(args: argparse.Namespace, passthrough: list[str]) -> int:
    root = args.root.expanduser().resolve()
    suite_dir = root / "parallel_suites" / args.suite_id
    suite_dir.mkdir(parents=True, exist_ok=False)
    log_dir = suite_dir / "logs"
    log_dir.mkdir()
    started = time.time()
    results: dict[str, dict[str, object]] = {
        task_id: {
            "task_id": task_id,
            "run_id": f"{args.suite_id}_task{task_id}",
            "status": "queued",
            "return_code": None,
            "log": str(log_dir / f"task_{task_id}.log"),
        }
        for task_id in args.task_ids
    }
    summary_path = suite_dir / "summary.json"
    write_lock = asyncio.Lock()

    async def write_summary() -> None:
        payload = {
            "suite_id": args.suite_id,
            "status": "running" if any(r["status"] in {"queued", "running"} for r in results.values()) else "finished",
            "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "max_parallel": args.max_parallel,
            "tasks": list(results.values()),
        }
        async with write_lock:
            summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    await write_summary()
    print(f"并行套件：{args.suite_id}\n结果目录：{suite_dir}\n并发数：{args.max_parallel}", flush=True)

    semaphore = asyncio.Semaphore(args.max_parallel)

    async def run_one(task_id: str) -> int:
        run_id = f"{args.suite_id}_task{task_id}"
        log_path = log_dir / f"task_{task_id}.log"
        command = [
            args.python,
            str(RUNNER),
            "--task-id",
            task_id,
            "--run-id",
            run_id,
            "--root",
            str(root),
            *passthrough,
        ]
        if args.dry_run:
            print(json.dumps({"task_id": task_id, "command": command}, ensure_ascii=False), flush=True)
            results[task_id]["status"] = "dry_run"
            return 0

        async with semaphore:
            results[task_id]["status"] = "running"
            await write_summary()
            print(f"\n[task {task_id}] 启动；日志：{log_path}", flush=True)
            child_env = os.environ.copy()
            child_env["PYTHONUNBUFFERED"] = "1"
            # Docker uses this only for container naming; task environments
            # and all Harness/Relay state remain process-local.
            child_env["OSWORLD_DOCKER_RUN_ID"] = f"{args.suite_id}-t{task_id}"
            process = None
            try:
                with log_path.open("w", encoding="utf-8") as log_file:
                    process = await asyncio.create_subprocess_exec(
                        *command,
                        cwd=REPO_ROOT,
                        env=child_env,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                    )
                    results[task_id]["pid"] = process.pid
                    await write_summary()
                    assert process.stdout is not None
                    while line := await process.stdout.readline():
                        decoded = line.decode("utf-8", errors="replace")
                        log_file.write(decoded)
                        log_file.flush()
                        print(f"[task {task_id}] {decoded}", end="", flush=True)
                    return_code = await process.wait()
            except asyncio.CancelledError:
                if process is not None and process.returncode is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=10)
                    except asyncio.TimeoutError:
                        process.kill()
                        await process.wait()
                results[task_id]["status"] = "interrupted"
                await write_summary()
                raise
            results[task_id]["return_code"] = return_code
            results[task_id]["status"] = "completed" if return_code == 0 else "failed"
            await write_summary()
            print(f"\n[task {task_id}] 结束，退出码={return_code}", flush=True)
            return return_code

    try:
        codes = await asyncio.gather(*(run_one(task_id) for task_id in args.task_ids))
    except asyncio.CancelledError:
        for item in results.values():
            if item["status"] == "running":
                item["status"] = "interrupted"
        await write_summary()
        raise
    await write_summary()
    return 0 if all(code == 0 for code in codes) else 1


def main() -> int:
    args, passthrough = parse_args()
    return asyncio.run(run_suite(args, passthrough))


if __name__ == "__main__":
    raise SystemExit(main())
