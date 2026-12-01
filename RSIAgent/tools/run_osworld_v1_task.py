#!/usr/bin/env python3
"""Run one OSWorld-V1 task with the RSIAgent Actor loop and sealed V1 grader.

This adapter is intentionally separate from the V2 release-bound entrypoint.
It loads the supplied V1 task JSON directly and evaluates only after the Actor
loop has returned.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_json", type=Path)
    parser.add_argument("--osworld-root", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config/roles/actor.yaml")
    parser.add_argument("--memory-dir", type=Path)
    parser.add_argument(
        "--operator-feedback", default="",
        help="Concrete feedback from a prior attempt, exposed to the Actor on retry.",
    )
    args = parser.parse_args()

    osworld_root = args.osworld_root.expanduser().resolve(strict=True)
    task_path = args.task_json.expanduser().resolve(strict=True)
    task = json.loads(task_path.read_text(encoding="utf-8"))
    if not isinstance(task, dict) or not task.get("id") or not task.get("instruction"):
        raise ValueError("task JSON must contain id and instruction")

    sys.path.insert(0, str(osworld_root))
    os.chdir(osworld_root)
    try:
        from dotenv import load_dotenv
        load_dotenv(osworld_root / ".env", override=False)
    except ImportError:
        pass

    from config.settings import load
    from config.runtime_paths import normalize_verifier_config_paths
    from core.actor import build_system
    from core.loop import run_with_resume
    from core.trace import ArtifactSink
    from env.vm import VM
    from explore.commit import push_memory
    from explore.charter import memory_preamble
    from llm.client import provider_counts, reset_provider_counts
    from desktop_env.desktop_env import DesktopEnv

    cfg = load(str(args.config.expanduser().resolve()))
    normalize_verifier_config_paths(cfg, ROOT)
    # The V1 comparison asks whether RSIAgent's persistent Actor memory helps.
    # Keep the first pass to the Actor loop; the V1 benchmark evaluator is the
    # independent outcome check after the loop terminates.
    cfg.independent_verify = False
    cfg.agentic_verifier_config = ""
    cfg.escalation_agentic_verifier_config = ""
    cfg.max_iters = min(int(cfg.max_iters), 100)
    if args.memory_dir:
        cfg.env_memory_dir = str(args.memory_dir.expanduser().resolve(strict=True))

    output = ROOT / "results" / "osworld_v1" / str(task["id"]) / args.tag
    output.mkdir(parents=True, exist_ok=True)
    if (output / "v1_result.json").exists() or (output / "agent").exists():
        raise FileExistsError(f"run output already contains an attempt: {output}")
    os.environ["RSIAGENT_RUN_ID"] = f"v1_{task['id']}_{args.tag}"
    os.environ["RSIAGENT_CODEX_RELAY_WORKSPACE"] = str(output / "codex_relay")

    env = DesktopEnv(
        provider_name="docker", action_space="pyautogui", os_type="Ubuntu",
        screen_size=(1920, 1080), headless=True, require_a11y_tree=False,
        cache_dir=str(output / "cache"),
    )
    sink = ArtifactSink(str(output / "agent"))
    preserve = False
    try:
        started = time.monotonic()
        print(f"Loading V1 task {task['id']}: {task['instruction']}", flush=True)
        env.reset(task_config=task)
        boot_seconds = time.monotonic() - started
        vm = VM(env)
        reset_provider_counts()
        opening_extra = (
            "Use the provided task instruction as the goal. "
            "Keep an exact progress ledger of completed document edits."
        )
        if args.operator_feedback.strip():
            opening_extra += "\n\nPrior attempt feedback (verify and address it):\n" + args.operator_feedback.strip()
        if args.memory_dir:
            memory_root = args.memory_dir.expanduser().resolve(strict=True)
            if push_memory(vm, str(memory_root)):
                files = sorted(
                    path.relative_to(memory_root).as_posix()
                    for path in memory_root.rglob("*") if path.is_file())
                inventory = "\n".join(
                    f"  { (memory_root / rel).stat().st_size:>7}  {rel}"
                    for rel in files)
                opening_extra += "\n\n" + memory_preamble(inventory)
            else:
                raise RuntimeError("could not copy frozen experience memory into V1 VM")
        result, history = run_with_resume(
            str(task["instruction"]), vm, cfg, sink, opening_extra=opening_extra,
        )
        sink.save_transcript(build_system(cfg), history)
        # The benchmark evaluator is not exposed to the Actor loop.
        preserve = True
        grade_started = time.monotonic()
        score_result = env.evaluate()
        grade_seconds = time.monotonic() - grade_started
        score = score_result.get("score", score_result) if isinstance(score_result, dict) else score_result
        payload = {
            "task_id": task["id"], "benchmark": "OSWorld-V1",
            "tag": args.tag, "score": float(score), "agent_status": result.status,
            "iters": result.iters, "turns": result.turns,
            "programs_run": result.programs_run,
            "agent_wall_seconds": round(result.wall_secs, 2),
            "boot_seconds": round(boot_seconds, 2),
            "grader_seconds": round(grade_seconds, 2),
            "llm_providers": provider_counts(),
            "memory_dir": str(args.memory_dir.resolve()) if args.memory_dir else "",
        }
        sink.save_result(payload)
        (output / "v1_result.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("V1_RESULT " + json.dumps(payload, ensure_ascii=False), flush=True)
        preserve = False
        return 0
    finally:
        if not preserve:
            try:
                env.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
