"""Offline replay: feed a rejected Task063 Manager step back into Manager.

This is a real Codex relay call, but it never connects to or manipulates an OSWorld
desktop. It checks that Manager receives the gate's concrete rejection reason,
then sends the regenerated task/step pair through the same semantic gate used by
the GUI executor adapter.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS_SRC = ROOT / "third_party/LongHorizon-Harness/src"
for path in (ROOT, HARNESS_SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.longhorizon_osworld.codex_relay_backend import CodexRelayBackend
from experiments.longhorizon_osworld.manual_gui_relay import ManualGUIExecutorAdapter
from lh_harness.role_prompts import MANAGER_NEXT_GUI, build_role_manager_prompt
from lh_harness.types import ManagedRound


TASK = (
    "在 SiriDemo.pptx 中，把 “Hey, I'm your virtual assistant.” 气泡尾部指向手机上的 Siri 图标中心；"
    "复制黄色圆环并通过分层和裁剪做出尾部穿环效果；保持 Steve Jobs、手机和原始圆环不动。"
)
BAD_PLAN = (
    "当前任务状态: 尚未确认完成。\n"
    "任务契约: Hey 气泡指向 Siri 图标；其余任务约束保持不变。\n"
    "依赖判断: 可以先完成气泡目标。\n"
    "任务: 调整 “Hey, I'm your virtual assistant.” 气泡尾部，使其指向手机上的 Siri 图标中心。\n"
    "当前步骤ID: bubble_hey\n"
    "当前执行步骤: 调整 “Siri, an intelligent assistant that helps you get things done just by asking.” 气泡尾部，使其指向 Steve Jobs 嘴部。\n"
    "边界: 不移动气泡本体、Steve Jobs、手机或圆环。\n"
    "下一步: GUI任务"
)
REJECTION_FEEDBACK = (
    "Manager 执行步骤一致性门控拒绝了当前步骤；本轮未执行任何 GUI 动作。\n"
    "当前任务与步骤：\n"
    "任务：调整 “Hey, I'm your virtual assistant.” 气泡尾部，使其指向手机上的 Siri 图标中心。\n"
    "当前执行步骤：调整另一条 Siri 长文本气泡，使其指向 Steve Jobs 嘴部。\n"
    "拒绝原因：任务要求调整 Hey 气泡并指向 Siri 图标；步骤却替换了目标气泡和指向位置。\n"
    "请在下一轮保留当前任务目标和语义步骤 ID，根据拒绝原因重新生成执行细化。"
    "执行步骤必须是当前任务的从属操作，不得更换目标对象或预期结果；"
    "若当前任务已足够具体，可让执行步骤重复任务或只写直接支持它的 GUI 操作。"
)


def _extract(label: str, text: str) -> str:
    match = re.search(rf"(?im)^\s*{re.escape(label)}\s*[:：]\s*(.+?)\s*$", text)
    return match.group(1).strip() if match else ""


async def run(output_dir: Path, screenshot: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prior_round = ManagedRound(
        round_index=2,
        next_step=MANAGER_NEXT_GUI,
        plan_text=BAD_PLAN,
        executor_output="步骤一致性门拒绝；本轮未执行 GUI 动作。",
        auditor_report="本轮未产生 GUI 变化；保留原任务目标。",
        harness_feedback=REJECTION_FEEDBACK,
        task_state="当前截图显示 SiriDemo 幻灯片，两个气泡和手机均可见；本轮没有改动。",
        task_contract="修改指定气泡并完成原始任务，同时保护明确要求不移动的对象。",
    )
    manager_prompt = build_role_manager_prompt(
        task=TASK,
        rounds=[prior_round],
        round_index=3,
        round_budget=16,
        task_state=prior_round.task_state,
        task_contract=prior_round.task_contract,
        language="zh",
    )
    if REJECTION_FEEDBACK not in manager_prompt:
        raise AssertionError("拒绝原因未进入下一轮 Manager 提示")
    (output_dir / "manager_input.txt").write_text(manager_prompt, encoding="utf-8")

    backend = CodexRelayBackend(
        workspace=output_dir / "relay_workspace",
        run_id="manager_replan_after_step_rejection_20260928",
        role_timeout_seconds=240,
        max_role_turns=1,
        max_process_turns=4,
    )
    try:
        manager_result = await backend.request(
            role="manager",
            prompt=manager_prompt,
            image_paths=[screenshot],
            request_id="task063_manager_replan_after_rejection",
        )
        manager_text = str(manager_result.get("text") or "")
        (output_dir / "manager_response.txt").write_text(manager_text, encoding="utf-8")

        task = _extract("任务", manager_text)
        step = _extract("当前执行步骤", manager_text)
        semantic_id = _extract("当前步骤ID", manager_text) or "bubble_hey"
        contract = (
            "当前 Manager 任务与执行细化：\n"
            f"持久语义步骤 ID：{semantic_id}\n"
            f"任务：{task}\n"
            f"当前执行步骤：{step}\n"
        )
        gate_adapter = ManualGUIExecutorAdapter(
            workspace=output_dir / "executor_gate_workspace", backend=backend
        )
        gate_result = await gate_adapter._validate_manager_execution_step(
            contract,
            request_id="task063_regenerated_step",
            timeout_seconds=180,
        ) if task and step else {
            "allowed": False,
            "decision": "UNCERTAIN",
            "reason": "Manager 响应缺少可解析的任务或当前执行步骤字段",
            "checked": False,
        }
        result = {
            "task": TASK,
            "rejection_feedback_was_in_manager_prompt": REJECTION_FEEDBACK in manager_prompt,
            "manager_status": manager_result.get("status"),
            "manager_plan": manager_text,
            "regenerated_task": task,
            "regenerated_execution_step": step,
            "semantic_step_id": semantic_id,
            "semantic_gate": gate_result,
            "screenshot": str(screenshot),
            "offline_only": True,
            "gui_actions_executed": 0,
        }
        (output_dir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result
    finally:
        await backend.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/osworld_manager_replan_after_reject_20260928"),
    )
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=ROOT / "task063_round3_auditor_final_screenshot.png",
    )
    args = parser.parse_args()
    result = asyncio.run(run(args.output_dir, args.screenshot))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
