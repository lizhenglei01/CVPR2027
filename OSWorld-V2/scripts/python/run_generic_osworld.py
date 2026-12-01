#!/usr/bin/env python3
"""Canonical task-agnostic DeepSeek OSWorld evaluation entry point.

This wrapper deliberately accepts the normal DeepSeek runner arguments and
adds the shared generic controller to every run.  The task is selected only
through ``--test_all_meta_path``; no task ID, application name, spreadsheet
schema, or expected answer is embedded here.  Therefore the same command
shape is used for Task080, Task049, Task101, and future OSWorld tasks.

The implementation remains in ``run_multienv_deepseek.py`` and
``lib_run_single.py``.  This file only enforces the experiment policy so a
formal run cannot accidentally omit the generic ledger/controller flags.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts/python/run_multienv_deepseek.py"


def _has_option(argv: list[str], option: str) -> bool:
    return option in argv or any(item.startswith(option + "=") for item in argv)


def main(argv: list[str] | None = None) -> int:
    forwarded = list(sys.argv[1:] if argv is None else argv)
    if not _has_option(forwarded, "--enable_generic_controller"):
        forwarded.append("--enable_generic_controller")
    if not _has_option(forwarded, "--generic_controller_judge"):
        forwarded.append("--generic_controller_judge")
    if not _has_option(forwarded, "--generic_goal_auditor"):
        forwarded.append("--generic_goal_auditor")
    if not _has_option(forwarded, "--generic_gui_only"):
        forwarded.append("--generic_gui_only")

    # Keep all temporary files on the caller-selected filesystem.  Do not
    # invent a Task080 path here; the caller may set TMPDIR explicitly.
    env = os.environ.copy()
    env.setdefault("OSWORLD_ENABLE_GENERIC_CONTROLLER", "1")
    env.setdefault("OSWORLD_GENERIC_CONTROLLER_JUDGE", "1")
    env.setdefault("OSWORLD_GENERIC_GOAL_AUDITOR", "1")
    env.setdefault("OSWORLD_GENERIC_GUI_ONLY", "1")
    completed = subprocess.run(
        [sys.executable, str(RUNNER), *forwarded],
        cwd=str(REPO_ROOT),
        env=env,
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
