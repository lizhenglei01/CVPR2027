#!/usr/bin/env python3
"""无模型调用的官方 LongHorizon 恢复闭环回放。

该测试只使用官方 ``lh_harness.manager.run``，通过确定性角色适配器注入：
第一轮未完成、第二轮修复成功。它验证的是官方账本和恢复路由，不操作
OSWorld VM，也不修改正式实验结果。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LH_ROOT = REPO_ROOT / "third_party" / "LongHorizon-Harness"
sys.path.insert(0, str(LH_ROOT / "src"))

from lh_harness.environment.local import LocalEnvironment  # noqa: E402
from lh_harness.manager import run  # noqa: E402
from lh_harness.types import EpisodeBudget, EpisodeResult, HarnessConfig  # noqa: E402


PLAN_1 = """Next: gui

Current Task State:
- 子目标待完成：Role_Assumptions!B4 应为 1400000
- 当前尚未有可信的保存证据

Task Contract:
- 目标：修改 Sales AE 的 Annual Quota
- 前置条件：已打开目标工作簿和 Role_Assumptions
- 目标位置：Role_Assumptions!B4
- 预期结果：数值 1400000 并保存原文件
- 允许修改范围：仅 B4
- 完成条件：独立 Auditor 读到 B4=1400000 且文件已保存
- 禁止事项：不得修改其它单元格，不得另存副本
- 审计证据：目标单元格读回值、文件路径和保存状态

Plan:
先定位目标单元格并尝试写入，然后交给 Auditor 检查。
"""

PLAN_2 = """Next: gui

Current Task State:
- 子目标仍未完成
- 上轮审计证据：目标单元格未达到预期值
- 恢复任务：重新定位 Role_Assumptions!B4，清理错误内容并重试

Task Contract:
- 目标：修复 Sales AE 的 Annual Quota
- 前置条件：工作簿仍在原路径，B4 是唯一目标
- 目标位置：Role_Assumptions!B4
- 预期结果：数值 1400000 并保存原文件
- 允许修改范围：仅 B4
- 完成条件：独立 Auditor 读到 B4=1400000 且文件已保存
- 禁止事项：不得继续修改其它工作表，不得另存副本
- 审计证据：修复后的目标单元格读回值、文件路径和保存状态

Plan:
根据上一轮审计缺口执行恢复：重新定位、清理错误值、写入 1400000、保存，再提交独立审计。
"""

PLAN_DONE = """Next: done

Current Task State:
- 恢复子任务已完成并通过独立审计

Plan:
所有本轮合同要求均已满足。
"""

AUDIT_INCOMPLETE = """Status: incomplete
Integrity: clean
Contract audit: aligned

Summary:
目标单元格尚未达到预期值，不能锁定子目标。

Missing:
- Role_Assumptions!B4 尚未读到数值 1400000
- 需要重新定位并重试输入后再次审计
"""

AUDIT_COMPLETE = """Status: complete
Integrity: clean
Contract audit: aligned

Summary:
独立只读检查确认 Role_Assumptions!B4 已保存为数值 1400000，且没有超出合同范围的修改。
"""


class ReplayAgent:
    def __init__(self, role: str) -> None:
        self.role = role
        self.calls = 0

    async def run_episode(self, prompt, _env, _budget, live_trajectory_path=None):
        self.calls += 1
        if self.role == "manager":
            reply = PLAN_1 if self.calls == 1 else PLAN_2 if self.calls == 2 else PLAN_DONE
        elif self.role == "executor":
            reply = (
                "第一轮已尝试定位，但目标值未成功写入，等待审计确认。"
                if self.calls == 1
                else "已重新定位 B4，清理错误内容，写入 1400000 并保存。"
            )
        elif self.role == "auditor":
            reply = AUDIT_INCOMPLETE if self.calls == 1 else AUDIT_COMPLETE
        else:
            reply = "已完成官方恢复闭环回放。"
        return EpisodeResult(
            status="done",
            actions_log=json.dumps({"type": "replay.result", "role": self.role, "call": self.calls}),
            duration_ms=1,
            metadata={"replay": True, "role": self.role},
        ) if self.role == "unused" else EpisodeResult(
            status="done",
            actions_log=json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": reply}}),
            duration_ms=1,
            metadata={"replay": True, "role": self.role},
        )


async def main() -> int:
    root = Path("/mnt/docker_disk/tmp/data/recovery_smoke_offline_v3").resolve()
    root.mkdir(parents=True, exist_ok=True)
    manager = ReplayAgent("manager")
    executor = ReplayAgent("executor")
    auditor = ReplayAgent("auditor")
    final = ReplayAgent("final")
    config = HarnessConfig(
        max_total_episodes=3,
        workspace_path=str(root / "workspace"),
        harness_dir=str(root / "harness"),
        log_dir=str(root / "lh_harness"),
        manager_budget=EpisodeBudget(10),
        gui_executor_budget=EpisodeBudget(10),
        auditor_budget=EpisodeBudget(10),
        prompt_language="zh",
    )
    env = LocalEnvironment(str(root / "tmp"))
    result = await run(
        task="Task080 单目标恢复回放：把 Role_Assumptions!B4 改为 1400000 并保存。",
        env=env,
        config=config,
        manager_agent=manager,
        gui_executor_agent=executor,
        cli_executor_agent=executor,
        gui_auditor_agent=auditor,
        cli_auditor_agent=auditor,
        auditor_agent=auditor,
        final_response_agent=final,
    )
    summary = {
        "schema_version": 1,
        "mode": "official_manager_recovery_replay_no_api",
        "result": result,
        "calls": {
            "manager": manager.calls,
            "executor": executor.calls,
            "auditor": auditor.calls,
            "final_response": final.calls,
        },
        "assertions": {
            "two_execution_rounds": result.get("rounds_run") == 3 and sum(1 for item in result.get("rounds", []) if item.get("executor_output")) == 2,
            "completion_satisfied": result.get("completion_satisfied") is True,
            "first_audit_incomplete": bool(result.get("rounds")) and "incomplete" in str(result["rounds"][0].get("auditor_report", "")),
            "recovery_plan_generated": any("恢复" in str(item.get("plan_text", "")) for item in result.get("rounds", []) if isinstance(item, dict)),
        },
        "failure_recovery": {
            "failure_category": "subtask_incomplete",
            "recovery_attempts": 1,
            "recovery_success_rate": 1.0 if result.get("completion_satisfied") is True else 0.0,
        },
    }
    (root / "recovery_smoke.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["assertions"], ensure_ascii=False))
    return 0 if all(summary["assertions"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
