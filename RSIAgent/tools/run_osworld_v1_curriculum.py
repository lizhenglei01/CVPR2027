#!/usr/bin/env python3
"""Run RSIAgent's Curriculum practice loop from a grounded OSWorld-V1 failure.

This adapter keeps the V1 benchmark task/evaluator separate from the V2-bound
Phase-2 CLI. The V1 score is imported as an external outcome; Curriculum,
practice Actor, practice Verifier, and memory learning use RSIAgent's existing
unified evolution implementation.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _build_v1_corpus(osworld_root: Path, output: Path) -> dict:
    from explore.commit import build_corpus

    index = json.loads((osworld_root / "evaluation_examples/test_all.json").read_text())
    task_ids = sorted({task_id for ids in index.values() for task_id in ids})
    instructions = []
    missing = []
    for task_id in task_ids:
        candidates = list((osworld_root / "evaluation_examples/examples").glob(f"*/{task_id}.json"))
        if not candidates:
            missing.append(task_id)
            continue
        record = json.loads(candidates[0].read_text(encoding="utf-8"))
        instruction = record.get("instruction")
        if isinstance(instruction, str) and instruction.strip():
            instructions.append(instruction)
        else:
            missing.append(task_id)
    if not instructions:
        raise RuntimeError("no OSWorld-V1 task instructions found for the leakage corpus")
    output.parent.mkdir(parents=True, exist_ok=True)
    build_corpus(str(output), instructions)
    raw = output.read_bytes()
    record = {
        "schema_version": 1,
        "benchmark": "OSWorld-V1",
        "task_count": len(task_ids),
        "instruction_count": len(instructions),
        "missing_task_ids": missing,
        "shingle_count": len(json.loads(raw)),
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
    }
    output.with_suffix(output.suffix + ".MANIFEST.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return record


def _validate_v1_corpus(path: str) -> dict:
    corpus_path = Path(path)
    manifest_path = corpus_path.with_suffix(corpus_path.suffix + ".MANIFEST.json")
    raw = corpus_path.read_bytes()
    corpus = json.loads(raw)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(corpus, list)
        or not corpus
        or corpus != sorted(set(corpus))
        or manifest.get("benchmark") != "OSWorld-V1"
        or manifest.get("corpus_sha256") != hashlib.sha256(raw).hexdigest()
        or manifest.get("shingle_count") != len(corpus)
    ):
        raise RuntimeError("OSWorld-V1 instruction corpus failed provenance validation")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osworld-root", type=Path, required=True)
    parser.add_argument("--task-json", type=Path, required=True)
    parser.add_argument("--failed-attempt", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--reuse-learning-from", type=Path,
        help="reuse Actor-generated memory/diagnosis from a prior Curriculum attempt",
    )
    parser.add_argument(
        "--continue-curriculum-from", type=Path,
        help="continue the persistent Curriculum conversation from a prior attempt",
    )
    args = parser.parse_args()

    osworld_root = args.osworld_root.resolve(strict=True)
    task_path = args.task_json.resolve(strict=True)
    failed_attempt = args.failed_attempt.resolve(strict=True)
    lineage = args.lineage.resolve()
    if lineage.exists() and any(lineage.iterdir()):
        raise FileExistsError(f"Curriculum lineage already contains artifacts: {lineage}")
    lineage.mkdir(parents=True, exist_ok=True)

    os.environ["OSWORLD_ROOT"] = str(osworld_root)
    os.environ["RSIAGENT_ROOT"] = str(ROOT)
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    sys.path.insert(0, str(osworld_root))
    os.chdir(osworld_root)

    from config.runtime_paths import normalize_verifier_config_paths
    from config.settings import load
    from explore.practice_loop import PracticeHooks, _atomic_install_memory, _read_memory_tree
    from explore.target_learning import _promote_learning
    from explore.unified_evolution import UnifiedCurriculumSession, evolve_until_ready
    from benchmarks.osworld.setup import _reset_null_vm_sealed
    from explore.target_isolation import TargetIsolationSeal
    from env.vm import VM
    from desktop_env.desktop_env import DesktopEnv
    # The shared exam fence contains V2 grader constants. V1 task text and
    # instructions are independently covered by the V1 corpus built below.
    from tools import exam_fence
    exam_fence.V2_DIR = "/home/lzl/OSWorld-V2/evaluation_examples/task_class"

    class NoEvaluationDesktopEnv(DesktopEnv):
        def evaluate(self):
            raise RuntimeError("official evaluation is disabled inside Curriculum practice")

    def boot_v1_practice_vm():
        env = NoEvaluationDesktopEnv(
            provider_name="docker", action_space="pyautogui", os_type="Ubuntu",
            screen_size=(1920, 1080), headless=True, require_a11y_tree=False,
            cache_dir=str(lineage / "practice_cache"),
        )
        return env, VM(env)

    task = json.loads(task_path.read_text(encoding="utf-8"))
    prior = json.loads((failed_attempt / "v1_result.json").read_text(encoding="utf-8"))
    transcript = json.loads((failed_attempt / "agent/transcript.json").read_text(encoding="utf-8"))
    if prior.get("benchmark") != "OSWorld-V1" or float(prior.get("score", 1)) >= 1:
        raise RuntimeError("the supplied prior attempt is not a scored OSWorld-V1 failure")
    if str(task.get("id")) != str(prior.get("task_id")):
        raise RuntimeError("task JSON does not match the failed attempt")

    corpus_path = lineage / "v1_instruction_corpus.json"
    corpus_manifest = _build_v1_corpus(osworld_root, corpus_path)
    _validate_v1_corpus(str(corpus_path))

    target_cfg = load(str(ROOT / "config/roles/target.yaml"))
    actor_cfg = load(str(ROOT / "config/roles/actor.yaml"))
    verifier_path = ROOT / "config/roles/practice_verifier.yaml"
    verifier_cfg = load(str(verifier_path))
    curriculum_cfg = load(str(ROOT / "config/roles/curriculum.yaml"))
    for cfg in (target_cfg, actor_cfg, verifier_cfg, curriculum_cfg):
        normalize_verifier_config_paths(cfg, ROOT)
    practice_control_cfg = dataclasses.replace(
        target_cfg, agentic_verifier_config=str(verifier_path.resolve())
    )

    hooks = dataclasses.replace(
        PracticeHooks(), validate_corpus=_validate_v1_corpus
    )
    target = str(task["instruction"])
    report = (
        "VERDICT: FAIL\n"
        "Outcome authority: external OSWorld-V1 evaluator, called only after the prior Actor loop ended.\n"
        f"Official V1 score: {prior['score']}\n"
        f"Prior Actor status: {prior.get('agent_status')}\n"
        f"Prior Actor turns/programs: {prior.get('turns')}/{prior.get('programs_run')}\n"
        "This is an external benchmark result, not a report produced by RSIAgent's Verifier Agent."
    )
    memory_root = lineage / "active_memory"
    journal_root = lineage / "memory_journal"
    episode = lineage / "target_failure_learning"
    emit_records = []

    def target_emit(event, *, status, project_open, memory_phase_open, payload):
        emit_records.append({
            "event": event, "status": status,
            "project_open": project_open,
            "memory_phase_open": memory_phase_open,
            "payload": payload,
        })
        (lineage / "target_learning_events.jsonl").open("a", encoding="utf-8").write(
            json.dumps(emit_records[-1], ensure_ascii=False) + "\n"
        )

    # Recreate the task's clean initial state so the same Actor can inspect the
    # failed execution transcript and the target document while distilling memory.
    if args.reuse_learning_from:
        prior_learning = args.reuse_learning_from.resolve(strict=True)
        memory = _read_memory_tree(str(prior_learning / "active_memory"))
        diagnosis = (prior_learning / "target_failure_learning/learning_diagnosis.md").read_text(
            encoding="utf-8"
        )
        if not memory or not diagnosis.strip():
            raise RuntimeError("prior Curriculum attempt has no committed Actor learning")
    else:
        target_env = DesktopEnv(
            provider_name="docker", action_space="pyautogui", os_type="Ubuntu",
            screen_size=(1920, 1080), headless=True, require_a11y_tree=False,
            cache_dir=str(args.cache_dir.resolve()),
        )
        try:
            target_env.reset(task_config=task)
            target_vm = VM(target_env)
            memory, diagnosis, _ = _promote_learning(
                hooks=hooks, vm=target_vm, cfg=actor_cfg, lineage=lineage,
                episode_dir=episode, experience_index=1, before_memory={},
                actor_history=transcript["messages"], terminal_outcome="FAIL",
                verifier_report=report, target=target, audit_mode="exam",
                emit=target_emit, project_open=False, corpus_path=str(corpus_path),
                memory_dir=memory_root, journal_dir=journal_root,
                experience_kind="osworld-v1-external-grader-failure",
            )
        finally:
            target_env.close()

    _atomic_install_memory(str(lineage / "curriculum_input_memory"), memory)
    practice_env, practice_vm = boot_v1_practice_vm()
    seal = TargetIsolationSeal()
    try:
        def prepare_practice_tools(setup_controller):
            configured = setup_controller.setup([{
                "type": "command",
                "parameters": {
                    "command": ["python3 -m pip install --user python-docx"],
                    "shell": True,
                },
            }])
            if not configured:
                raise RuntimeError("could not provision python-docx for DOCX practice")

        def reset_practice_vm(vm, direction):
            return _reset_null_vm_sealed(
                vm, direction, seal, prepare_unsealed=prepare_practice_tools
            )

        practice_hooks = dataclasses.replace(hooks, reset_vm=reset_practice_vm)
        curriculum_session = UnifiedCurriculumSession()
        if args.continue_curriculum_from:
            prior_curriculum = args.continue_curriculum_from.resolve(strict=True)
            prior_transcript = json.loads(
                (prior_curriculum / "evolution/curriculum/turn_001/segment_000/transcript.json")
                .read_text(encoding="utf-8")
            )
            curriculum_session.history = list(prior_transcript.get("messages", []))

        def curriculum_emit(event, **kwargs):
            with (lineage / "curriculum_events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"event": event, **kwargs}, ensure_ascii=False) + "\n")

        result = evolve_until_ready(
            practice_vm, str(lineage / "evolution"), target, report, diagnosis,
            memory, actor_cfg, verifier_cfg, curriculum_cfg, actor_cfg,
            corpus_path=str(corpus_path), trigger_authority="phase2_outcome_protocol",
            triggering_outcome="FAIL", curriculum_memory_access="read_only",
            agentic_verifier_cfg=practice_control_cfg,
            target_visible_inputs=(), hooks=practice_hooks,
            event_sink=curriculum_emit, session=curriculum_session,
        )
    finally:
        practice_env.close()
        seal.close()

    final_memory = Path(result.memory_dir).resolve(strict=True)
    payload = {
        "benchmark": "OSWorld-V1",
        "task_id": task["id"],
        "task_instruction": target,
        "prior_v1_score": prior["score"],
        "prior_actor_status": prior.get("agent_status"),
        "trigger_authority": "external_osworld_v1_evaluator",
        "curriculum_trigger_protocol": "phase2_outcome_protocol",
        "corpus": corpus_manifest,
        "actor_learning_diagnosis": diagnosis,
        "curriculum_status": result.status,
        "curriculum_projects": result.projects,
        "curriculum_reason": result.reason,
        "final_memory_dir": str(final_memory),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }
    (lineage / "curriculum_result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("V1_CURRICULUM_RESULT " + json.dumps(payload, ensure_ascii=False), flush=True)
    return 0 if result.status == "ready_for_retry" else 2


if __name__ == "__main__":
    raise SystemExit(main())
