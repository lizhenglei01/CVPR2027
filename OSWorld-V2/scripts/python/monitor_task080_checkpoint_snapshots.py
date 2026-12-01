#!/usr/bin/env python3
"""Read-only checkpoint snapshots for a live Task080 Docker VM.

The /file endpoint only downloads the workbook; it does not invoke the task
evaluator or alter the VM.  Snapshots are intentionally scored after the run,
so the live agent is never interrupted by evaluator save/recalculation logic.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import requests


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--session", type=Path, help="live zstd Harness session; preferred over trace")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vm-url", required=True)
    p.add_argument(
        "--checkpoints",
        default="50,100,150,200,250,300,350,400,450,500",
        help="comma-separated checkpoints; defaults to every 50 steps",
    )
    p.add_argument("--save-before-snapshot", action="store_true",
                   help="Ask WPS to save before downloading each checkpoint workbook.")
    p.add_argument("--poll", type=float, default=2.0)
    args = p.parse_args()
    checkpoints = [int(x) for x in args.checkpoints.split(",") if x]
    done: set[int] = set()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "snapshot_manifest.jsonl"
    while len(done) < len(checkpoints):
        max_step = -1
        if args.session and args.session.is_file():
            try:
                raw = subprocess.check_output(["zstdcat", str(args.session)], text=True)
                for line in raw.splitlines():
                    try:
                        event = json.loads(line)
                        step = event.get("data", {}).get("step", -1)
                        if isinstance(step, int):
                            max_step = max(max_step, step)
                    except (ValueError, TypeError, json.JSONDecodeError):
                        pass
            except (OSError, subprocess.CalledProcessError):
                pass
        elif args.trace.is_file():
            with args.trace.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        max_step = max(max_step, int(json.loads(line).get("step_num", -1)))
                    except (ValueError, TypeError, json.JSONDecodeError):
                        pass
        for checkpoint in checkpoints:
            if checkpoint in done or max_step < checkpoint:
                continue
            target = args.out / f"workbook_step_{checkpoint:03d}.xlsx"
            try:
                save_result = None
                if args.save_before_snapshot:
                    save_script = (
                        "import pyautogui, time; pyautogui.FAILSAFE=False; "
                        "pyautogui.hotkey('ctrl','s'); time.sleep(3)"
                    )
                    saved = requests.post(
                        args.vm_url.rstrip("/") + "/run_python",
                        json={"code": save_script}, timeout=15,
                    )
                    save_result = saved.status_code
                    saved.raise_for_status()
                response = requests.post(
                    args.vm_url.rstrip("/") + "/file",
                    data={"file_path": "/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"},
                    timeout=60,
                )
                response.raise_for_status()
                target.write_bytes(response.content)
                with manifest.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"checkpoint": checkpoint, "max_trace_step": max_step,
                                        "path": str(target), "bytes": len(response.content),
                                        "save_before_snapshot": args.save_before_snapshot,
                                        "save_status": save_result},
                                       ensure_ascii=False) + "\n")
                done.add(checkpoint)
                print(f"snapshot step={checkpoint} trace_max={max_step} bytes={len(response.content)}", flush=True)
            except Exception as exc:
                print(f"snapshot step={checkpoint} failed: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(args.poll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
