"""Offline replay of the Task063 round-3 Manager pre-dispatch validation.

The replay calls only the Codex supervisor. It reads the original task text,
the recorded bad Manager plan, the accepted semantic cursor, and screenshots;
it never starts a VM or executes GUI actions.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.longhorizon_osworld.codex_relay_backend import CodexRelayBackend
from experiments.longhorizon_osworld.semantic_progress import SemanticProgressLedger
from experiments.longhorizon_osworld.task_run_supervisor import TaskRunSupervisor


SOURCE_RUN = Path("/mnt/docker_disk/tmp/data/runs/task063_round3_supervisor_completion_offline_20261007")
DEFAULT_OUTPUT = Path("/mnt/docker_disk/tmp/data/runs/task063_pre_dispatch_plan_gate_offline_20261007")
BAD_TEXT = 'Hey, I\'m your virtual assistant.'
GOOD_TEXT = "Siri, an intelligent assistant that helps you get things done just by asking."


def _task_instruction() -> str:
    source = ROOT / "evaluation_examples/task_class/task_063.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "instruction"
                for target in statement.targets
            ):
                return ast.literal_eval(statement.value)
    raise RuntimeError("无法从 Task063 定义中读取原始任务说明")


def _round3_plan() -> str:
    events = SOURCE_RUN / "supervision/events.jsonl"
    for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "supervisor_decision" and int(row.get("round") or 0) == 3:
            evidence = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
            plan = str(evidence.get("manager_plan") or "").strip()
            if plan:
                return plan
    raise RuntimeError("离线材料中找不到第三轮 Manager 原始计划")


def _corrected_plan(original: str) -> str:
    # Keep the recorded plan context and replace only the current target/task
    # fields with the correction established by the round-3 supervisor replay.
    changed = original.replace(BAD_TEXT, GOOD_TEXT)
    if changed == original:
        raise RuntimeError("第三轮计划中没有找到预期的 Hey 台词对象，无法构造对照计划")
    changed = changed.replace(
        "目标气泡已选中、黄色尾尖控制柄可见。只需对该控制柄做局部微调；不得重复先前拖动或改变其他对象。",
        "当前选中的是另一只气泡；先选中长文本 Jobs 气泡并确认其黄色尾尖控制柄，再只调整该控制柄；不得移动主体或其他对象。",
    )
    return changed


async def replay(output_dir: Path, timeout: int) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    workspace = output_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    plan = _round3_plan()
    corrected = _corrected_plan(plan)
    instruction = _task_instruction()

    ledger = SemanticProgressLedger()
    ledger.next_index = 2
    step = ledger.propose(
        "将 Steve Jobs 的台词（Siri, an intelligent assistant...）对应气泡尾尖指向嘴部，避免遮挡鼻口",
        round_index=2,
        requested_id="S0002",
    )["step"]
    step["expected_part_ids"] = ["P02"]
    step["expected_part_progress"] = "step"
    ledger.save(workspace / "semantic_progress.json")

    image_paths = [
        ROOT / "task063_round3_executor_final_screenshot.png",
        ROOT / "task063_round3_auditor_final_screenshot.png",
    ]
    event_path = output_dir / "supervision/events.jsonl"
    event_path.parent.mkdir(parents=True, exist_ok=True)
    event_path.write_text(
        json.dumps({
            "event": "round_evidence_indexed",
            "round": 3,
            "evidence_paths": {
                "executor_final_screenshot": str(image_paths[0]),
                "auditor_final_screenshot": str(image_paths[1]),
            },
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    backend = CodexRelayBackend(
        workspace=workspace / "relay_workspace",
        run_id="task063_round3_manager_plan_gate_replay_20261007",
        role_timeout_seconds=timeout,
        max_role_turns=4,
        max_process_turns=4,
    )
    supervisor = TaskRunSupervisor(
        output_dir=output_dir,
        workspace_dir=workspace,
        task_id="063",
        task_instruction=instruction,
        codex_backend=backend,
        codex_timeout_seconds=timeout,
    )
    results = []
    for label, candidate in (("recorded_round3_plan", plan), ("corrected_round3_plan", corrected)):
        result = await supervisor.validate_manager_plan(candidate, "gui")
        results.append({"label": label, **result})

    report = {
        "offline_only": True,
        "vm_started": False,
        "gui_actions_executed": 0,
        "original_task_source": str(ROOT / "evaluation_examples/task_class/task_063.py"),
        "source_manager_plan": str(SOURCE_RUN / "supervision/events.jsonl"),
        "results": results,
        "expected": {
            "recorded_round3_plan_allowed": False,
            "corrected_round3_plan_allowed": True,
        },
        "passed": len(results) == 2 and results[0].get("allowed") is False and results[1].get("allowed") is True,
    }
    (output_dir / "result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    result = asyncio.run(replay(args.output_dir.resolve(), args.timeout))
    print(json.dumps({
        "output_dir": str(args.output_dir.resolve()),
        "results": [
            {key: item.get(key) for key in ("label", "allowed", "confidence", "reason")}
            for item in result["results"]
        ],
        "passed": result["passed"],
        "vm_started": result["vm_started"],
        "gui_actions_executed": result["gui_actions_executed"],
    }, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
