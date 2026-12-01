#!/usr/bin/env python3
"""Run one OSWorld task with sealed post-Agent evaluation.

The Agent receives the public instruction and a VM handle. Official evaluation
runs only after the action/verification loop returns. Evaluator transport retries
retain the completed VM and never re-enter an Agent.
MAM may explicitly use a low aggregate score for a subsequent repair phase;
each evaluation still runs with both Agents stopped, with details kept private.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import logging
import os
from pathlib import Path
import signal
import sys
import time

from config.runtime_paths import (
    normalize_verifier_config_paths,
    resolve_path,
    resolve_root,
    resolve_osworld_root,
)
from config.benchmark_runtime import configure_associated_benchmark_lock

# AgentBudget overrides TERM during Agent work to finish through sealed grading.
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

RSIAGENT_ROOT = resolve_root()
OSWORLD_ROOT = resolve_osworld_root(repo_root=RSIAGENT_ROOT)
from config.settings import load as load_config          # noqa: E402
from core.loop import run_with_resume                    # noqa: E402
from core.actor import build_system                  # noqa: E402
from core.trace import ArtifactSink                  # noqa: E402
from core.grading import GradingBlocked, run_until_success  # noqa: E402
from core.run_budget import AgentBudget                   # noqa: E402
from core.verifier_runtime import (AgenticVerifierInfrastructureError,
                                   AgenticVerifierNoProgressError)  # noqa: E402
from env.vm import VM                               # noqa: E402
from llm.client import provider_counts, reset_provider_counts  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(levelname)s %(name)s] %(message)s")
log = logging.getLogger("rsiagent.run")


def smoke(vm) -> bool:
    """Infra check: command roundtrip, program roundtrip, timeout-recovery path."""
    ok = True
    out = vm.run_command("echo rsiagent_smoke_ok && whoami")
    print("run_command:", out)
    ok &= "rsiagent_smoke_ok" in out
    tr = vm.run_script("python", "print('py_roundtrip_ok')")
    print("run_script:", tr.stdout.strip()[:200], "| exit", tr.exit_code)
    ok &= tr.exit_code == 0 and "py_roundtrip_ok" in tr.stdout
    tr = vm.run_script("bash", "echo partial_before_sleep; sleep 99", timeout=45)
    print("timeout path:", tr.stdout.strip()[:200], "| exit", tr.exit_code,
          "| timed_out", tr.timed_out)
    ok &= tr.timed_out and "partial_before_sleep" in tr.stdout
    return bool(ok)


def smoke_candidate_checkpoint(vm) -> bool:
    """Verify a VM snapshot restores both a guest file and live browser RAM."""
    from uuid import uuid4
    from playwright.sync_api import sync_playwright

    provider = vm.env.provider
    name = 'mam_smoke_' + uuid4().hex
    probe = '/tmp/mam-checkpoint-smoke'
    browser_url = f'http://{vm.env.vm_ip}:{vm.env.chromium_port}'
    value = uuid4().hex

    def browser_probe(write=None):
        with sync_playwright() as playwright:
            browser = playwright.chromium.connect_over_cdp(browser_url)
            try:
                pages = [page for context in browser.contexts for page in context.pages
                         if page.url.startswith('file://')]
                if not pages:
                    raise RuntimeError('No task browser page is available for checkpoint smoke')
                page = pages[0]
                if write is not None:
                    page.evaluate('(value) => { window.__mamCheckpointProbe = value; }', write)
                return page.evaluate('window.__mamCheckpointProbe ?? null')
            finally:
                browser.close()

    try:
        vm.run_script('python', f'from pathlib import Path\nPath({probe!r}).write_text({value!r})')
        if browser_probe(value) != value:
            raise RuntimeError('Browser checkpoint baseline could not be written')
        provider.save_state(vm.env.path_to_vm, name)
        vm.run_script('python', f'from pathlib import Path\nPath({probe!r}).write_text("changed")')
        if browser_probe('changed') != 'changed':
            raise RuntimeError('Browser checkpoint mutation failed')
        provider.revert_to_snapshot(vm.env.path_to_vm, name)
        provider._wait_for_vm_api()
        restored_file = vm.run_command(f'cat {probe}').strip()
        restored_browser = browser_probe()
        return restored_file == value and restored_browser == value
    finally:
        provider._monitor_command('delvm ' + name, timeout=180)


def main():
    launched_at = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id", help="e.g. task_012")
    ap.add_argument("--arm", choices=["baseline", "mam"], default="baseline")
    ap.add_argument("--mam-config", default=None, help="MAM-only JSON configuration")
    ap.add_argument("--candidate-checkpoint-scope", choices=["guest_local"],
                    help="Enable restorable MAM candidate batches only when all task changes live inside the VM")
    ap.add_argument("--experiment-arm", choices=['original', 'monitor_retry', 'mam'])
    ap.add_argument("--seed", type=int, default=0,
                    help="run label only (independent draw; the API has no seed)")
    ap.add_argument("--config", default="config/osworld/baseline.yaml", help="Actor configuration")
    ap.add_argument("--tag", default=None,
                    help="output-dir suffix -> results/<task>/seed<S>_<tag> (for A/B arms)")
    ap.add_argument("--backend", choices=["openrouter", "codex_relay", "cc_switch", "api", "direct_api"],
                    default=None, help="LLM transport for this task run")
    ap.add_argument("--api-model", default=None,
                    help="model slug for --backend api or direct_api")
    ap.add_argument("--api-reasoning-effort", default=None,
                    help="reasoning effort for the API backend")
    ap.add_argument("--api-base-url", default=None,
                    help="base URL for the API backend; does not change OpenRouter")
    ap.add_argument("--api-key-env", default=None,
                    help="environment variable holding the API key (default OPENAI_API_KEY)")
    ap.add_argument("--api-token-parameter", default=None,
                    choices=["auto", "max_tokens", "max_completion_tokens"],
                    help="completion budget parameter for the API backend")
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--time-limit", type=float, default=None,
                    help="wall seconds including setup; stop Agent work then grade")
    ap.add_argument("--total-round-limit", type=int, default=None,
                    help="combined Actor/Verifier turns before post-Agent grading")
    ap.add_argument(
        "--semantic-representation-check", action="store_true",
        help="opt in to original-file capture and semantic/representation verification")
    ap.add_argument(
        "--memory-dir", default="",
        help=("immutable host memory snapshot to copy into the Actor environment; "
              "the runner never syncs guest changes back"))
    ap.add_argument("--smoke", action="store_true", help="infra check only, no agent")
    ap.add_argument("--evaluator-correction", default="",
                    choices=["task102-missing-paragraph-style-v1"],
                    help="explicit versioned post-Agent evaluator correction")
    args = ap.parse_args()
    if args.experiment_arm == 'mam':
        args.arm = 'mam'
    if args.mam_config and args.arm != "mam":
        ap.error("--mam-config requires --arm mam")
    if args.candidate_checkpoint_scope:
        if args.arm != "mam":
            ap.error("--candidate-checkpoint-scope requires --arm mam")
        if not os.environ.get("OSWORLD_DOCKER_VM_STATE_DIR", "").strip():
            ap.error("--candidate-checkpoint-scope requires OSWORLD_DOCKER_VM_STATE_DIR")
    if args.arm == "mam":
        from mam.types import MAMConfig
        if args.mam_config:
            args.mam_config = str(resolve_path(args.mam_config, repo_root=RSIAGENT_ROOT))
        MAMConfig.load(args.mam_config)
        if args.tag is None:
            args.tag = time.strftime("mam_%Y%m%d_%H%M%S")
    if args.time_limit is not None and args.time_limit <= 0:
        ap.error("--time-limit must be positive")
    if args.total_round_limit is not None and args.total_round_limit <= 0:
        ap.error("--total-round-limit must be positive")
    if args.backend:
        os.environ["RSIAGENT_LLM_BACKEND"] = args.backend
    if args.api_model:
        os.environ["RSIAGENT_API_MODEL"] = args.api_model
    if args.api_reasoning_effort:
        os.environ["RSIAGENT_API_REASONING_EFFORT"] = args.api_reasoning_effort
    if args.api_base_url:
        os.environ["RSIAGENT_API_BASE_URL"] = args.api_base_url
    if args.api_key_env:
        os.environ["RSIAGENT_API_KEY_ENV"] = args.api_key_env
    if args.api_token_parameter:
        os.environ["RSIAGENT_API_TOKEN_PARAMETER"] = args.api_token_parameter
    from benchmarks.osworld.runtime import _install_paths
    _install_paths()
    if args.evaluator_correction and args.task_id != "task_102":
        ap.error("this evaluator correction applies only to task_102")
    config_reference = args.config or os.environ.get("RSIAGENT_CONFIG")
    config_path = (resolve_path(config_reference, repo_root=RSIAGENT_ROOT)
                   if config_reference else None)
    benchmark_lock_record = configure_associated_benchmark_lock(
        config_path, repo_root=RSIAGENT_ROOT)
    if benchmark_lock_record:
        log.info(
            "bound direct run to %s evaluator %s through associated lock %s",
            benchmark_lock_record["benchmark_release"],
            benchmark_lock_record["evaluator_model"],
            benchmark_lock_record["path"])
    cfg = load_config(str(config_path) if config_path else None)
    cc_switch_route = None
    if os.environ.get("RSIAGENT_LLM_BACKEND") == "cc_switch":
        if benchmark_lock_record:
            raise ValueError('CC Switch routing requires an unbound config; do not silently override a benchmark lock')
        from config.cc_switch import assert_active_route, configure_runtime
        assert_active_route()
        cfg, cc_switch_route = configure_runtime(cfg)
        log.info('CC Switch route: %s', json.dumps(cc_switch_route))
    # Evidence-aware reporting belongs exclusively to the MAM arm. A custom
    # actor config cannot silently alter baseline/rsi/both verification.
    if args.arm != "mam":
        cfg.verifier_requirement_evidence = False
    if args.semantic_representation_check:
        cfg.semantic_representation_check = True
        if not cfg.independent_verify:
            ap.error("--semantic-representation-check requires independent_verify")
    normalize_verifier_config_paths(cfg, RSIAGENT_ROOT)
    memory_record = {
        "mode": "off",
        "source": "",
        "files": 0,
        "bytes": 0,
        "tree_sha256": "",
        "host_writeback": False,
    }
    if args.memory_dir:
        from explore.practice_loop import _manifest, _read_memory_tree  # noqa: E402
        from explore.target_learning import _memory_tree_sha256       # noqa: E402

        raw_memory_path = Path(args.memory_dir).expanduser()
        if raw_memory_path.is_symlink():
            raise RuntimeError("--memory-dir may not be a symlink")
        memory_path = raw_memory_path.resolve(strict=True)
        if not memory_path.is_dir():
            raise RuntimeError("--memory-dir must be one real directory")
        configured = str(getattr(cfg, "env_memory_dir", "") or "").strip()
        if configured and Path(configured).expanduser().resolve() != memory_path:
            raise RuntimeError(
                "--memory-dir conflicts with env_memory_dir in the selected config")
        frozen_memory = _read_memory_tree(str(memory_path))
        manifest = _manifest(frozen_memory)
        cfg.env_memory_dir = str(memory_path)
        memory_record = {
            "mode": "frozen_host_snapshot_copy_in_only",
            "source": str(memory_path),
            "files": len(frozen_memory),
            "bytes": sum(len(data) for data in frozen_memory.values()),
            "tree_sha256": _memory_tree_sha256(frozen_memory),
            "manifest_sha256": hashlib.sha256(json.dumps(
                manifest, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")).hexdigest(),
            "host_writeback": False,
        }
    from env.qemu_rollback import (                         # noqa: E402
        normalize_verifier_execution_mode,
    )
    from benchmarks.osworld.provider import (                             # noqa: E402
        prepare_checkpointable_docker_provider,
    )
    verifier_execution_mode = normalize_verifier_execution_mode(
        cfg.verifier_execution_mode)
    if args.candidate_checkpoint_scope and verifier_execution_mode != "rollback_mirror":
        ap.error("--candidate-checkpoint-scope requires rollback_mirror VM launch")
    prepare_checkpointable_docker_provider(verifier_execution_mode)
    if getattr(cfg, "verifier_evolve_route", False):
        raise RuntimeError(
            "verifier_evolve_route belongs to the unified-loop entrypoint; "
            "benchmarks/osworld/task.py would cross the sealed grader boundary after EVOLVE")
    if args.max_iters:
        cfg.max_iters = args.max_iters

    from task_loader import load_task_config, resolve_task_json_path   # noqa: E402
    from desktop_env.desktop_env import DesktopEnv                     # noqa: E402
    cf = resolve_task_json_path(task_id=args.task_id, base_dir="evaluation_examples",
                                eval_version="v2")
    task_config = load_task_config(cf, task_id=args.task_id,
                                   base_dir="evaluation_examples", eval_version="v2")
    instruction = str(getattr(task_config, "instruction", None)
                      or task_config["instruction"])
    # GitLab-backed tasks (026/041) mint per-run credentials in user_config and their
    # own __init__ intends them INSIDE the instruction ("My GitLab account is '...'");
    # a BaseTask-level attribute shadow drops that line, so the loaded instruction says
    # "use my credentials" while naming none. Restore the task-authored credential line
    # from the SAME task_config object de.reset() provisions the account with, so the
    # agent receives exactly the input the official runner delivers. This is task input
    # (author-placed, in-instruction), never grader/gold signal — Constraint #0 intact.
    _uc = getattr(task_config, "user_config", None)
    if isinstance(_uc, dict) and _uc.get("username") and _uc.get("password") \
            and "password is" not in instruction:
        instruction = (f"{instruction} My GitLab account is '{_uc['username']}' "
                       f"and the password is '{_uc['password']}'.")

    de = DesktopEnv(provider_name="docker", action_space="pyautogui", os_type="Ubuntu",
                    screen_size=(1920, 1080), headless=True, require_a11y_tree=False,
                    cache_dir=os.environ.get("RSIAGENT_OSWORLD_CACHE_DIR", "cache"),
                    volume_size=60)   # 60G: the near-full v2 image needs the guest fs grown
    preserve_completed_vm = False
    try:
        from benchmarks.osworld.cad_environment import (
            archive_cad_candidate, ensure_freecad, uses_freecad,
        )
        cad_task = uses_freecad(task_config)
        if cad_task:
            ensure_freecad(de, install=True)
        log.info("resetting env for %s (VM boot + task setup; takes minutes) ...",
                 args.task_id)
        t0 = time.time()
        de.reset(task_config=task_config)
        if cad_task:
            ensure_freecad(de)
        boot = time.time() - t0
        log.info("env ready in %.0fs", boot)
        vm = VM(de)
        if args.candidate_checkpoint_scope:
            from mam.checkpoint import VMTaskCheckpoint
            if not VMTaskCheckpoint.available(vm):
                raise RuntimeError('Requested candidate checkpoint is unavailable on the live VM')

        quarantined_evaluators = []
        if getattr(cfg, "actor_evaluator_isolation", False):
            from benchmarks.osworld.actor_boundary import (                 # noqa: E402
                quarantine_actor_visible_evaluators,
            )
            quarantined_evaluators = quarantine_actor_visible_evaluators(vm)
            log.info(
                "quarantined %d guest-visible evaluator source file(s) before "
                "Actor work", len(quarantined_evaluators))

        if args.smoke:
            passed = smoke(vm)
            if passed and args.candidate_checkpoint_scope:
                passed = smoke_candidate_checkpoint(vm)
            print("SMOKE", "PASS" if passed else "FAIL")
            return 0 if passed else 1

        _seed_dir = f"seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
        sink = ArtifactSink(os.path.join(RSIAGENT_ROOT, "results", args.task_id, _seed_dir))
        if os.environ.get("RSIAGENT_LLM_BACKEND", "").lower() in {"api", "direct_api"}:
            os.environ.setdefault("RSIAGENT_API_WORKSPACE", sink.root)
        reset_provider_counts()
        print(f"\n=== {args.task_id} seed{args.seed} model={cfg.model} ===\n"
              f"{instruction}\n")
        opening_extra = ""
        if getattr(cfg, "env_memory_dir", ""):
            # P2 eval flag: FROZEN practice memory rides along read-only —
            # synced IN, never synced out (write-lock by construction). Only a
            # mechanical recursive file inventory is shown. Retrieval is entirely
            # the Actor Agent's decision; no body or filename (including INDEX.md)
            # receives privileged treatment.
            from explore.commit import push_memory       # noqa: E402 (our code,
            from explore.charter import memory_preamble  # no benchmark contact)
            if push_memory(vm, cfg.env_memory_dir):
                _files = sorted(
                    os.path.relpath(os.path.join(root, name), cfg.env_memory_dir)
                    for root, _dirs, names in os.walk(cfg.env_memory_dir)
                    for name in names
                    if os.path.isfile(os.path.join(root, name)))
                _ls = "\n".join(
                    f"  {os.path.getsize(os.path.join(cfg.env_memory_dir, f)):>7}  {f}"
                    for f in _files)
                opening_extra = memory_preamble(_ls)
                log.info("env memory attached (%s, files %d)", cfg.env_memory_dir, len(_files))
            else:
                log.warning("env memory push FAILED — running memory-OFF")
        ask_user = (de.user_simulator.respond
                    if de.user_simulator is not None else None)
        deadline = (None if os.environ.get("RSIAGENT_NO_TIME_LIMIT") == "1"
                    else float(os.environ.get(
                        "RSIAGENT_AGENT_DEADLINE",
                        launched_at + (args.time_limit or cfg.wall_clock_secs))))
        rounds = args.total_round_limit
        if rounds is None and os.environ.get("RSIAGENT_TOTAL_ROUND_LIMIT"):
            rounds = int(os.environ["RSIAGENT_TOTAL_ROUND_LIMIT"])
        mam_session = {} if args.arm == 'mam' and not args.experiment_arm else None
        if mam_session is not None and args.candidate_checkpoint_scope:
            mam_session['candidate_checkpoint_scope'] = args.candidate_checkpoint_scope
            mam_session['candidate_host_state'] = de.user_simulator
        agent_budget = AgentBudget(deadline, rounds)
        try:
            with agent_budget:
                if args.experiment_arm:
                    from mam.experiment import run_comparison_arm
                    res, history, experiment_summary = run_comparison_arm(
                        instruction, vm, cfg, sink, args.experiment_arm, args.mam_config,
                        opening_extra, ask_user)
                    mam_summary = experiment_summary['mam']
                elif args.arm == "mam":
                    from mam.runtime import run_online
                    res, history, mam_summary = run_online(
                        instruction, vm, cfg, sink, config_path=args.mam_config,
                        opening_extra=opening_extra, ask_user=ask_user,
                        session_state=mam_session)
                else:
                    res, history = run_with_resume(
                        instruction, vm, cfg, sink, opening_extra=opening_extra,
                        ask_user=ask_user)
        except AgenticVerifierNoProgressError as blocked:
            # The persistent Verifier may still own a rollback checkpoint and
            # private scratch on this VM. Keep that complete recovery surface;
            # an operator must restore/review the boundary before continuing.
            preserve_completed_vm = True
            container = getattr(getattr(de, "provider", None), "container", None)
            try:
                sink.save_recovery({
                    "status": "blocked", "stage": "agentic_verifier",
                    "reason": str(blocked), "vm_preserved": True,
                    "container_id": getattr(container, "id", None),
                    "controller_url": de.controller.http_server,
                    "verifier_execution_mode": verifier_execution_mode,
                    "recovery_requires_verifier_boundary_review": True,
                    "verifier_root": os.path.join(sink.root, "verifier_agent"),
                    "memory": memory_record,
                    "official_evaluator_calls": 0,
                })
            except OSError as state_error:
                log.warning("could not persist blocked verification: %s", state_error)
            log.error("%s; VM retained for Verifier recovery; scoring remains sealed",
                      blocked)
            raise SystemExit(75) from blocked
        except AgenticVerifierInfrastructureError as blocked:
            preserve_completed_vm = True
            sink.save_grading_state({
                "status": "blocked", "stage": "verifier_cleanup",
                "error_type": type(blocked).__name__, "error": str(blocked),
                "candidate_preserved": True,
                "official_evaluator_calls": 0,
            })
            log.error("Verifier boundary failed; VM retained; cannot safely grade: %s",
                      blocked)
            raise SystemExit(75) from blocked
        sink.save_transcript(
            build_system(cfg, ask_enabled=ask_user is not None), history)
        preserve_completed_vm = True
        sink.save_grading_state({
            "status": "pending", "attempt": 0, "agent_status": res.status,
            "candidate_preserved": True,
        })

        if cad_task:
            archive_cad_candidate(de, Path(sink.root) / "candidate_files")

        # Save everything needed to diagnose/regrade a completed candidate before
        # entering the sealed evaluator. This is never returned to either Agent.
        container = getattr(getattr(de, "provider", None), "container", None)
        sink._json(os.path.join(sink.root, "grading_checkpoint.json"), {
            "task": args.task_id, "seed": args.seed, "tag": args.tag,
            "model": cfg.model, "agent_result": asdict(res),
            "llm_providers": provider_counts(), "memory": memory_record,
            "benchmark_lock": benchmark_lock_record,
            "boot_secs": round(boot, 1),
            "container_id": getattr(container, "id", None),
            "controller_url": de.controller.http_server,
            "evaluator_correction_requested": args.evaluator_correction,
            "actor_visible_evaluator_files_quarantined": len(quarantined_evaluators),
            "official_evaluator_feedback_entered_agent": False,
        })

        # SEALED: grading starts only after both Agents have terminated. Evaluator
        # transport/configuration failures must never vaporize the completed VM and
        # force a stochastic Actor rerun, so the exact same state remains alive until
        # grading succeeds or an operator explicitly interrupts the process.
        try:
            grade_delay = max(0.0, float(os.environ.get(
                "OSWORLD_EVAL_OUTER_RETRY_DELAY",
                os.environ.get("OSWORLD_EVAL_MODEL_RETRY_DELAY", "30"))))
        except (TypeError, ValueError):
            grade_delay = 30.0
        grade_failures = 0

        def _grade_error(attempt, error):
            nonlocal grade_failures
            grade_failures += 1
            log.warning(
                "evaluate() attempt %d failed; completed VM preserved: %s",
                attempt, error)
            try:
                sink.save_grading_state({
                    "status": "pending",
                    "attempt": attempt,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "retry_delay_seconds": grade_delay,
                })
            except Exception as state_error:  # noqa: BLE001
                # Even a full/temporarily unavailable artifact disk must not turn a
                # recoverable grader outage into candidate destruction.
                log.warning("could not persist grading retry state: %s", state_error)

        def _sealed_evaluate():
            from desktop_env.evaluators.model_client import evaluate_with_model_guard
            report = evaluate_with_model_guard(
                de.evaluate, on_failure=lambda failure: sink._json(
                    os.path.join(sink.root, "evaluation_failure.json"), failure))
            if (isinstance(report, dict) and report.get("evaluation_error")
                    and report["evaluation_error"] != "no_submission"):
                sink._json(os.path.join(sink.root, "evaluation_failure.json"), report)
                raise GradingBlocked(1, RuntimeError(json.dumps(report)))
            return report

        evaluator_correction_record = None
        if args.evaluator_correction:
            from benchmarks.osworld.evaluator_corrections import apply_evaluator_correction
            evaluator_correction_record = apply_evaluator_correction(
                task_config, args.evaluator_correction)

        try:
            r = run_until_success(
                _sealed_evaluate, on_error=_grade_error, retry_delay=grade_delay)
            post_score_summary = None
            if (mam_session and
                    mam_session['controller'].config.post_score_diagnosis_enabled):
                from mam.runtime import run_post_score_repairs

                def _prepare_repair_actor():
                    if getattr(cfg, 'actor_evaluator_isolation', False):
                        from benchmarks.osworld.actor_boundary import quarantine_actor_visible_evaluators
                        quarantined_evaluators.extend(quarantine_actor_visible_evaluators(vm))

                res, history, mam_summary, r, post_score_summary = run_post_score_repairs(
                    instruction, vm, cfg, sink, res, history, r, mam_session,
                    agent_budget, evaluate=lambda: run_until_success(
                        _sealed_evaluate, on_error=_grade_error, retry_delay=grade_delay),
                    ask_user=ask_user, prepare_actor=_prepare_repair_actor)
        except GradingBlocked as blocked:
            preserve_completed_vm = True
            sink.save_grading_state({
                "status": "blocked", "attempt": blocked.attempt,
                "error_type": type(blocked.error).__name__,
                "error": str(blocked.error),
                "candidate_preserved": True,
                "container_id": getattr(container, "id", None),
            })
            log.error("%s; completed candidate preserved for operator recovery", blocked)
            raise SystemExit(75) from blocked
        sink.save_grading_state({
            "status": "complete", "failed_attempts": grade_failures})
        score = r.get("score", r) if isinstance(r, dict) else r
        payload = {"task": args.task_id, "seed": args.seed, "tag": args.tag,
                   "model": cfg.model,
                   "score": float(score), "status": res.status, "iters": res.iters,
                   "turns": res.turns, "programs_run": res.programs_run,
                   "asks": res.asks,
                   "checks_passed": res.checks_passed,
                   "inspections": res.inspections, "resumes": res.resumes,
                   "llm_providers": provider_counts(),
                   "wall_secs": round(res.wall_secs, 1),
                   "infra_pause_secs": round(res.infra_pause_secs, 1),
                   "infra_pauses": res.infra_pauses,
                   "boot_secs": round(boot, 1),
                   "official_evaluator_successful_calls": (
                       post_score_summary['successful_evaluations']
                       if post_score_summary else 1),
                   "official_evaluator_failed_attempts": grade_failures,
                   "official_evaluator_attempts": grade_failures + (
                       post_score_summary['successful_evaluations']
                       if post_score_summary else 1),
                   "memory": memory_record,
                   "benchmark_lock": benchmark_lock_record,
                   "evaluator_correction": evaluator_correction_record,
                   "actor_visible_evaluator_files_quarantined":
                       len(quarantined_evaluators),
                   "official_evaluator_feedback_entered_agent": bool(
                       post_score_summary and
                       post_score_summary['aggregate_feedback_entered_attribution'])}
        if post_score_summary:
            payload['post_score_repair'] = post_score_summary
        if cc_switch_route:
            payload['cc_switch_route'] = cc_switch_route
        if args.semantic_representation_check:
            payload["semantic_representation_check"] = True
        if args.arm == "mam":
            payload["arm"] = "mam"
            payload["mam"] = mam_summary
        if args.experiment_arm:
            payload['experiment'] = experiment_summary
        sink.save_result(payload)
        preserve_completed_vm = False
        print("\n=== RESULT " + json.dumps(payload))
    finally:
        if not preserve_completed_vm:
            if 'cad_task' in locals() and cad_task:
                try:
                    candidate_root = (Path(sink.root) if 'sink' in locals() else
                                      RSIAGENT_ROOT / "results" / args.task_id /
                                      (f"seed{args.seed}" + (f"_{args.tag}" if args.tag else "")))
                    archive_cad_candidate(de, candidate_root / "candidate_files")
                except Exception as archive_error:
                    log.error("Could not archive CAD candidate before closing VM: %s", archive_error)
            try:
                de.close()
            except Exception:   # noqa: BLE001
                pass


if __name__ == "__main__":
    raise SystemExit(main())
