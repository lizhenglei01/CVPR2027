"""Offline Codex replay of a failed score-gate correction on Task063 rounds 2–3.

Reads only the recorded role outputs, action trace, subtask assessments, and
screenshots from the completed online run. It never opens or controls a GUI.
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


DEFAULT_RUN = Path(
    "/media/lzl/Windows-SSD/Windows/WINDOWS/image/longhorizon_osworld_probe/runs/"
    "task063_aligned_step_online16_20260928"
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else "[missing]"


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(_read(path))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


async def replay(run_dir: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    task_data = _json(run_dir / "result.json")
    task = str(task_data.get("task") or "")
    # Keep the original benchmark instruction while excluding appended Harness
    # policy text that was not part of the user's task.
    task = task.split("\n\n本次运行只提供图形界面能力", 1)[0]
    rounds = run_dir / "lh_harness" / "role_orchestration" / "rounds"
    r2, r3 = rounds / "round_002", rounds / "round_003"
    old_case = _json(run_dir / "supervision" / "failure_cases" / "round_002.json")
    old_attribution = old_case.get("attribution") or {}

    evidence = {
        "original_task": task,
        "predicted_part": {
            "part_id": "P02",
            "part": "将 Steve Jobs 气泡的尾巴指向他的嘴。",
            "observable_completion": "该气泡尾尖落在 Steve Jobs 的嘴部。",
            "progress_signal": "第 2、3 轮均未观察到预期分数增长。",
        },
        "round_2": {
            "manager_plan": _read(r2 / "manager_plan.txt"),
            "executor_output": _read(r2 / "executor_output.txt"),
            "auditor_report": _read(r2 / "auditor_report.txt"),
            "subtask_score": _json(r2 / "subtask_score.json"),
        },
        "previous_supervisor_diagnosis": {
            "category": old_attribution.get("category"),
            "diagnosis": old_attribution.get("diagnosis_summary"),
            "correction_sent_to_manager": old_attribution.get("manager_correction"),
        },
        "round_3_after_correction": {
            "manager_plan": _read(r3 / "manager_plan.txt"),
            "executor_output": _read(r3 / "executor_output.txt"),
            "auditor_report": _read(r3 / "auditor_report.txt"),
            "subtask_score": _json(r3 / "subtask_score.json"),
        },
        "required_analysis": (
            "上一轮监督器把问题归因为尾尖微调不够，并让 Manager 继续微调；该反馈已执行，但预期分数仍未出现。"
            "请重新检查原始任务中的台词与说话者对应关系，核对 Manager 计划操作的文字气泡、动作实际对象、截图和两轮评分。"
            "判断上次诊断是否被新证据支持；若不支持，修正根因并明确将纠错反馈路由给 Manager、Executor/动作判断器或 Auditor 中最合适的角色。"
            "不要把子任务 PASS 等同于预期分数已获得，也不要假定上次根因正确。不得读取或假设 evaluator/GT。"
        ),
    }
    (output_dir / "replay_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    prompt = (
        "你是运行级 OSWorld 监督器。这是一次离线纠错回放，不连接桌面。"
        "请基于原始任务、两轮计划/动作/截图报告、局部子任务评分以及‘预期进展仍未出现’的信号重新判断。"
        "本次重点是验证之前给出的修正是否真正解决问题；没有解决就必须重做根因归因，不要重复给同一种建议。"
        "只返回 JSON：{\"prior_diagnosis_correct\":true|false,\"root_cause\":\"...\","
        "\"feedback_recipient\":\"manager|executor_or_action_judge|auditor|multiple\","
        "\"correction\":\"...\",\"evidence\":[\"...\"],"
        "\"score_gate_action\":\"hold|release\"}。\n\n"
        + json.dumps(evidence, ensure_ascii=False)
    )
    (output_dir / "supervisor_prompt.txt").write_text(prompt, encoding="utf-8")
    images = [
        r2 / "executor_final_screenshot.png",
        r3 / "executor_final_screenshot.png",
        r3 / "auditor_final_screenshot.png",
    ]
    images = [path for path in images if path.is_file()]
    backend = CodexRelayBackend(
        workspace=output_dir / "relay_workspace",
        run_id="task063_score_gate_correction_replay_20260928",
        role_timeout_seconds=240,
        max_role_turns=1,
        max_process_turns=4,
    )
    try:
        response = await backend.request(
            role="task_supervisor_score_gate_replay",
            prompt=prompt,
            image_paths=images,
            request_id="task063_round2_round3_failed_score_correction",
            timeout_seconds=240,
        )
    finally:
        await backend.close()
    raw = str(response.get("text") or "")
    (output_dir / "response.txt").write_text(raw, encoding="utf-8")
    parsed: dict[str, Any] = {}
    candidates = [raw]
    if "{" in raw and "}" in raw:
        candidates.append(raw[raw.find("{"):raw.rfind("}") + 1])
    for candidate in reversed(candidates):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            parsed = value
            break
    text = json.dumps(parsed, ensure_ascii=False).casefold()
    revised_binding = any(token in text for token in ("hey", "virtual assistant")) and any(
        token in text for token in ("siri 图标", "siri icon", "说话者", "speaker")
    )
    result = {
        "status": response.get("status"),
        "diagnosis": parsed,
        "identified_line_to_speaker_binding_issue": revised_binding,
        "offline_only": True,
        "gui_actions_executed": 0,
        "input_rounds": [2, 3],
        "images_attached": [str(path) for path in images],
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/osworld_task063_score_gate_correction_20260928"),
    )
    args = parser.parse_args()
    print(json.dumps(asyncio.run(replay(args.run_dir, args.output_dir)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
