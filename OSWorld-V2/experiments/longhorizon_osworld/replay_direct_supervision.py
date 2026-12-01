"""Offline replay of a failed GUI action through the direct supervisor path.

No VM or GUI controller is created. The supervisor rechecks recorded before /
after screenshots, then (only if it says CONTINUE) the Executor proposes one
next JSON action against the recorded after screenshot. That proposal is not
executed; this replay checks role routing and whether the direct feedback is
actionable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.longhorizon_osworld.codex_relay_backend import CodexRelayBackend
from experiments.longhorizon_osworld.manual_gui_relay import ManualGUIExecutorAdapter


DEFAULT_RUN = Path(
    "/mnt/docker_disk/tmp/data/runs/"
    "task063_score06_direct_resume_r7_20261001"
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _parse_payload(raw: str) -> dict[str, Any]:
    candidates = [raw.strip()]
    if "{" in raw and "}" in raw:
        candidates.append(raw[raw.find("{") : raw.rfind("}") + 1])
    for item in reversed(candidates):
        try:
            value = json.loads(item)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def _round_evidence(
    run_dir: Path,
    round_index: int,
    episode_request_id: str | None = None,
    episode_step: int | None = None,
) -> tuple[str, dict[str, Any], Path, Path, dict[str, Any]]:
    round_dir = run_dir / "lh_harness" / "role_orchestration" / "rounds" / f"round_{round_index:03d}"
    executor_meta = _read_json(round_dir / "executor_metadata.json")
    episode_id = str(episode_request_id or (executor_meta.get("metadata") or {}).get("request_id") or "")
    if not episode_id:
        raise RuntimeError(f"round_{round_index:03d} 缺少 Executor episode request_id")

    result = _read_json(run_dir / "result.json")
    task = str(result.get("task") or "").split("\n\n本次运行只提供图形界面能力", 1)[0]
    rounds = _read_jsonl(run_dir / "lh_harness" / "role_orchestration" / "rounds.jsonl")
    current = next((row for row in reversed(rounds) if row.get("round_index") == round_index), {})
    manager_contract = str(current.get("plan_text") or "").strip()
    if not manager_contract:
        manager_contract = task

    action_rows = [
        row for row in _read_jsonl(run_dir / "workspace" / "action_evidence" / "events.jsonl")
        if row.get("episode_request_id") == episode_id and isinstance(row.get("action"), dict)
    ]
    if episode_step is not None:
        action_rows = [row for row in action_rows if row.get("episode_step") == episode_step]
    if not action_rows:
        raise RuntimeError(f"{episode_id} 没有记录到已执行 GUI 动作，不能回放动作结果")
    last = action_rows[-1]
    before_path = Path(str((last.get("before") or {}).get("path") or ""))
    after_path = Path(str((last.get("after") or {}).get("path") or ""))
    if not before_path.is_file() or not after_path.is_file():
        raise RuntimeError(f"动作 {last.get('episode_step')} 的前后截图缺失")

    supervision_rows = [
        row for row in _read_jsonl(run_dir / "workspace" / "action_evidence" / "events.jsonl")
        if row.get("episode_request_id") == episode_id
        and row.get("event") == "action_advice_supervision"
        and row.get("episode_step") == last.get("episode_step")
    ]
    previous_feedback = supervision_rows[-1] if supervision_rows else {}
    evidence = {
        "round": round_index,
        "episode_request_id": episode_id,
        "task": task,
        "manager_task_contract": manager_contract,
        "action": last.get("action"),
        "action_result": last.get("action_result"),
        "execution_error": last.get("execution_error"),
        "previous_supervisor_feedback": previous_feedback,
        "before_screenshot": str(before_path),
        "after_screenshot": str(after_path),
    }
    return manager_contract, evidence, before_path, after_path, last


async def replay(
    run_dir: Path,
    round_index: int,
    output_dir: Path,
    episode_request_id: str | None = None,
    episode_step: int | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manager_contract, evidence, before_path, after_path, action_row = _round_evidence(
        run_dir, round_index, episode_request_id, episode_step
    )
    backend = CodexRelayBackend(
        workspace=output_dir / "relay_workspace",
        run_id=f"direct_supervision_replay_task063_r{round_index}",
        role_timeout_seconds=240,
        max_role_turns=2,
        max_process_turns=6,
    )
    prompt = ManualGUIExecutorAdapter._direct_action_supervisor_prompt(
        manager_contract,
        action_row["action"],
        str(action_row.get("action_result") or "unknown"),
        str(action_row.get("execution_error") or "") or None,
        evidence["previous_supervisor_feedback"],
    )
    (output_dir / "evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "supervisor_prompt.txt").write_text(prompt, encoding="utf-8")
    try:
        supervisor_result = await backend.request(
            role="action_advice_supervisor_direct_replay",
            prompt=prompt,
            image_paths=[before_path, after_path],
            request_id=f"task063_r{round_index}_direct_supervisor_replay",
            timeout_seconds=240,
        )
        supervisor = _parse_payload(str(supervisor_result.get("text") or ""))
        executor_result: dict[str, Any] | None = None
        if supervisor.get("decision") == "CONTINUE" and str(supervisor.get("guidance") or "").strip():
            executor_prompt = (
                manager_contract
                + "\n\n这是当前失败步骤的纠错续做。动作判断器和执行前动作反馈守门器均跳过；"
                "直接遵循实时监督器的具体纠正意见，只输出一个完整 JSON GUI 动作，不得声称动作已经执行。\n"
                + "监督器反馈：\n"
                + json.dumps(supervisor, ensure_ascii=False, indent=2)
            )
            executor_result = await backend.request(
                role="gui_executor",
                prompt=executor_prompt,
                image_paths=[after_path],
                request_id=f"task063_r{round_index}_executor_proposal_replay",
                timeout_seconds=240,
            )
    finally:
        await backend.close()

    executor_action = (executor_result or {}).get("structured_action") if executor_result else None
    if executor_result and not isinstance(executor_action, dict):
        executor_action = _parse_payload(str(executor_result.get("text") or "")) or None
    result = {
        "offline_only": True,
        "gui_actions_executed": 0,
        "round": round_index,
        "episode_request_id": evidence["episode_request_id"],
        "episode_step": action_row.get("episode_step"),
        "supervisor_status": supervisor_result.get("status"),
        "supervisor_decision": supervisor.get("decision"),
        "supervisor_feedback": supervisor,
        "executor_proposal_status": (executor_result or {}).get("status") if executor_result else None,
        "executor_proposed_action": executor_action,
        "action_judge_called": False,
        "preflight_guard_called": False,
        "note": "Executor 提案未发送到桌面；本回放验证角色路由和指导，不证明 GUI 目标已完成。",
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--round", type=int, default=23)
    parser.add_argument("--episode-request-id")
    parser.add_argument("--episode-step", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    suffix = f"round_{args.round:03d}"
    if args.episode_step is not None:
        suffix += f"_step_{args.episode_step:03d}"
    output_dir = args.output_dir or args.run_dir / "offline_direct_supervision_replay" / suffix
    print(json.dumps(asyncio.run(replay(args.run_dir, args.round, output_dir, args.episode_request_id, args.episode_step)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
