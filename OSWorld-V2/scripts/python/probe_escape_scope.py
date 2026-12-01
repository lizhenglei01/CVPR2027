#!/usr/bin/env python3
"""Controlled diagnostic: compare one Esc against the current top window."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run_vm(env, command):
    import requests
    response = requests.post(
        f"http://{env.vm_ip}:{env.server_port}/execute",
        json={"command": ["bash", "-lc", command], "shell": False, "timeout": 3},
        timeout=8,
    )
    return response.json()


def read_state(env):
    command = (
        "echo ACTIVE; xdotool getactivewindow 2>/dev/null || true; "
        "echo TITLE; active=$(xdotool getactivewindow 2>/dev/null || true); "
        "xdotool getwindowname $active 2>/dev/null || true; "
        "echo STACK; xprop -root _NET_CLIENT_LIST_STACKING 2>/dev/null || true; "
        "echo WINDOWS; wmctrl -lGx 2>/dev/null || true"
    )
    return run_vm(env, command)


def activate_window(env, pattern):
    return run_vm(env, f"id=$(xdotool search --name '{pattern}' 2>/dev/null | head -1); test -n \"$id\" && xdotool windowactivate --sync \"$id\" || true")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", default="080")
    parser.add_argument("--assets-dir", default=str(REPO / "agent_test_assets"))
    parser.add_argument("--vm-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import os
    os.environ["OSWORLD_FILE_BASE_URL"] = args.assets_dir

    import sys
    sys.path.insert(0, str(REPO))
    from task_loader import load_task_config
    from desktop_env.desktop_env import DesktopEnv

    task = load_task_config(None, task_id=args.task_id, base_dir=str(REPO / "evaluation_examples"), eval_version="v2", prefer_class=True)
    env = DesktopEnv(
        provider_name="docker", action_space="pyautogui", cache_dir=str(REPO / "cache"),
        screen_size=(1920, 1080), headless=True, require_a11y_tree=False,
        require_terminal=False, os_type="Ubuntu", path_to_vm=args.vm_dir,
    )
    records = []
    try:
        env.reset(task)
        time.sleep(8)
        for index, pattern in enumerate(("System Check", "^WPS Office$", "GTM_Operating_Model_Change_Memo.pdf"), start=1):
            activate_window(env, pattern)
            time.sleep(0.5)
            before = read_state(env)
            env.controller.execute_action({"action_type": "PRESS", "parameters": {"key": "esc"}})
            time.sleep(0.8)
            after = read_state(env)
            records.append({"attempt": index, "target_pattern": pattern, "before": before, "after": after})
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(records, ensure_ascii=False, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
