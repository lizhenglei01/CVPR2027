#!/usr/bin/env python3
"""运行官方 LongHorizon-Harness 的通用 OSWorld 适配入口。

本文件只负责把 OSWorld 环境和 DeepSeek Harness 接到官方
Manager/Executor/Auditor 协议上，不包含任务、应用、文件、坐标或字段专属规则。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LH_ROOT = REPO_ROOT / "third_party/LongHorizon-Harness"
DSH_ROOT = Path(os.environ.get("DEEPSEEK_HARNESS_ROOT", "/home/lzl/deepseek-harness"))
DEFAULT_ROOT = Path(os.environ.get("LONGHORIZON_OSWORLD_ROOT", "/mnt/docker_disk/tmp/data"))
ISOLATED_DSH_ROOT = DEFAULT_ROOT / "dsh_source_v015"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(LH_ROOT / "src"))

from experiments.longhorizon_osworld.deepseek_gui_adapter import IsolatedDeepSeekGUIAdapter  # noqa: E402
from experiments.longhorizon_osworld.desktop_bridge import OSWorldEnvironmentBridge, ensure_local_layout  # noqa: E402
from experiments.longhorizon_osworld.runtime_evaluation import evaluate_loaded_task  # noqa: E402
from lh_harness.manager import run as run_longhorizon  # noqa: E402
from lh_harness.types import EpisodeBudget, HarnessConfig  # noqa: E402


def capture_requested_artifact(desktop_env, output_dir: Path, guest_path: str) -> dict[str, object]:
    """按调用者显式指定的路径做通用只读快照，不解析任务内容或计算分数。"""
    report: dict[str, object] = {
        "guest_path": guest_path or None,
        "status": "not_requested" if not guest_path else "unknown",
        "method": "OSWorld controller get_file + immutable byte snapshot",
    }
    if guest_path:
        try:
            blob = desktop_env.controller.get_file(guest_path)
            if not blob:
                report["error"] = "controller returned no artifact bytes"
            else:
                safe_name = Path(guest_path).name or "artifact.bin"
                snapshot_path = output_dir / f"artifact_snapshot_{safe_name}"
                snapshot_path.write_bytes(blob)
                report.update({"status": "verified", "byte_size": len(blob), "local_snapshot": str(snapshot_path)})
        except Exception as exc:  # noqa: BLE001 - preserve evidence
            report["error"] = f"{type(exc).__name__}: {exc}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "artifact_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def build_intent_aware_computer_tool(run_output_dir: Path) -> Path:
    """Create the generic GUI tool schema used by the action-level plugins.

    The three semantic fields are metadata only; the underlying official
    computer implementation still executes the original GUI action.
    """
    source_path = ISOLATED_DSH_ROOT / "osworld-plugin/src/osworld-tool.mjs"
    source = source_path.read_text(encoding="utf-8")
    marker = "        seconds: { type: 'number' }"
    metadata = (
        "        seconds: { type: 'number' },\n"
        "        target_bbox: { description: 'strict target control rectangle; array, object, or JSON string in normalized 0-1000 coordinates' },\n"
        "        target_bbox_space: { type: 'string', description: 'screen_normalized_0_1000 or window_crop_normalized_0_1000' },\n"
        "        screen_target_bbox: { description: 'host-generated full-screen bbox after MCP crop mapping; do not invent' },\n"
        "        mcp_window_crop_preview_path: { type: 'string', description: 'host evidence path for the MCP local crop' },\n"
        "        mcp_window_crop_native_path: { type: 'string', description: 'host evidence path for the native MCP crop' },\n"
        "        mcp_window_crop_size: { description: 'host-provided MCP crop size' },\n"
        "        mcp_window_geometry: { description: 'host-provided source window geometry' },\n"
        "        target: { type: 'string', description: 'semantic target for verification only' },\n"
        "        purpose: { type: 'string', description: 'why this one action is being proposed' },\n"
        "        expected_effect: { type: 'string', description: 'observable effect expected after this action' },\n"
        "        local_plan: { type: 'string', description: 'short revisable semantic route' },\n"
        "        local_stage: { type: 'string', description: 'current semantic stage' },\n"
        "        stage_goal: { type: 'string', description: 'observable goal of the current stage' }"
    )
    if marker not in source:
        raise RuntimeError("无法在 GUI 工具副本中定位 seconds 参数，拒绝生成不完整协议")
    # The action plugins run before the registered tool, but their mutations
    # are not a sufficient enforcement boundary: an older tool schema may
    # strip target_bbox or a later adapter may reconstruct args.x/args.y.
    # Enforce the protocol again inside the actual computer implementation.
    bbox_helpers = r'''
const TOOL_ROLE = String(process.env.ACTION_SEMANTIC_VERIFIER_ROLE || '')
const REQUIRE_TARGET_BBOX = (!TOOL_ROLE || TOOL_ROLE === 'gui_executor' || TOOL_ROLE === 'executor')
  && !/^(0|false|no|off)$/i.test(String(process.env.ACTION_LOOP_REQUIRE_TARGET_BBOX || 'true'))
const MCP_WINDOW_STATE_FILE = process.env.OSWORLD_MCP_WINDOW_STATE_FILE
  || `${process.env.OSWORLD_WORKSPACE || process.env.OSWORLD_RUNTIME_TMP || '/tmp'}/mcp_window_state.json`

async function readMcpWindowState() {
  try { return JSON.parse(await readFile(MCP_WINDOW_STATE_FILE, 'utf8')) } catch { return null }
}

function screenNormalized(pixel, size) {
  return Math.max(0, Math.min(1000, Math.round(Number(pixel) * 1000 / Math.max(1, Number(size) - 1))))
}

async function mapWindowCropAtToolBoundary(bbox, state) {
  const window = state?.window || {}
  const wx = Number(window.x), wy = Number(window.y)
  const ww = Number(window.width), wh = Number(window.height)
  if (![wx, wy, ww, wh].every(Number.isFinite) || ww <= 1 || wh <= 1) {
    throw new Error('TARGET_BBOX_MAPPING_REQUIRED: current MCP window geometry is unavailable')
  }
  const match = String(state?.screen_size || '').match(/(\d+)x(\d+)/)
  const screenWidth = Number(match?.[1] || process.env.OSWORLD_SCREEN_W || 1920)
  const screenHeight = Number(match?.[2] || process.env.OSWORLD_SCREEN_H || 1080)
  const mapX = value => wx + Number(value) * (ww - 1) / 1000
  const mapY = value => wy + Number(value) * (wh - 1) / 1000
  const mapped = {
    x1: screenNormalized(mapX(bbox.x1), screenWidth),
    y1: screenNormalized(mapY(bbox.y1), screenHeight),
    x2: screenNormalized(mapX(bbox.x2), screenWidth),
    y2: screenNormalized(mapY(bbox.y2), screenHeight),
    coordinate_space: 'screen_normalized_0_1000',
  }
  if (!(mapped.x1 < mapped.x2 && mapped.y1 < mapped.y2)) {
    throw new Error('TARGET_BBOX_MAPPING_REQUIRED: mapped target bbox collapsed')
  }
  return mapped
}

async function normalizeTargetBboxAtToolBoundary(args = {}) {
  const action = String(args?.action || '').toLowerCase()
  if (!['click', 'double_click'].includes(action) || !REQUIRE_TARGET_BBOX) return args
  const space = String(args.target_bbox_space || args.target_bbox?.coordinate_space || '')
  let raw = args.target_bbox ?? args.button_bbox ?? args.control_bbox
  if (raw == null) throw new Error(space === 'window_crop_normalized_0_1000'
    ? 'TARGET_BBOX_MAPPING_REQUIRED: local target_bbox was not mapped to a full-screen bbox before execution'
    : 'TARGET_BBOX_REQUIRED: click/double_click requires target_bbox; coordinate-only actions are rejected')
  if (typeof raw === 'string') {
    const text = raw.trim()
    try { raw = JSON.parse(text) } catch {
      const numbers = text.match(/-?\d+(?:\.\d+)?/g)
      if (numbers?.length === 4) raw = numbers
    }
  }
  const values = Array.isArray(raw) ? raw : [raw?.x1, raw?.y1, raw?.x2, raw?.y2]
  if (values.length !== 4 || values.some(value => !Number.isFinite(Number(value)))) {
    throw new Error('TARGET_BBOX_REQUIRED: target_bbox must contain four finite normalized coordinates')
  }
  const [x1, y1, x2, y2] = values.map(value => Number(value))
  if (!(x1 >= 0 && y1 >= 0 && x2 <= 1000 && y2 <= 1000 && x1 < x2 && y1 < y2)) {
    throw new Error('TARGET_BBOX_REQUIRED: target_bbox must be a non-empty rectangle within 0-1000')
  }
  const source = { x1, y1, x2, y2, coordinate_space: space }
  const target = space === 'window_crop_normalized_0_1000'
    ? await mapWindowCropAtToolBoundary(source, await readMcpWindowState())
    : { x1, y1, x2, y2, coordinate_space: 'screen_normalized_0_1000' }
  const centerX = Math.round((target.x1 + target.x2) / 2)
  const centerY = Math.round((target.y1 + target.y2) / 2)
  return {
    ...args,
    target_bbox: target,
    screen_target_bbox: target,
    source_target_bbox: source,
    x: centerX,
    y: centerY,
    bbox_center: { x: centerX, y: centerY },
    coordinate_source: space === 'window_crop_normalized_0_1000'
      ? 'host_window_crop_bbox_to_screen_center' : 'host_bbox_center',
  }
}

'''
    source = source.replace("export function apply(ctx) {", bbox_helpers + "export function apply(ctx) {", 1)
    execute_marker = "    async execute(args) {\n      const action = String(args?.action || '')"
    execute_replacement = "    async execute(args) {\n      args = await normalizeTargetBboxAtToolBoundary(args)\n      const action = String(args?.action || '')"
    if execute_marker not in source:
        raise RuntimeError("无法在 GUI 工具副本中定位 execute 入口，拒绝生成未加固工具")
    source = source.replace(execute_marker, execute_replacement, 1)
    runtime_tool = run_output_dir / "osworld-tool-intent-aware.mjs"
    runtime_tool.write_text(source.replace(marker, metadata, 1), encoding="utf-8")
    return runtime_tool


def observed_failure_events(result: dict[str, object]) -> list[dict[str, object]]:
    """只记录官方回合中有直接证据的失败，不根据任务名称推断。"""
    events: list[dict[str, object]] = []
    rounds = result.get("rounds")
    if not isinstance(rounds, list):
        return events
    for item in rounds:
        if not isinstance(item, dict):
            continue
        executor = item.get("executor_status")
        if isinstance(executor, dict):
            status = str(executor.get("status") or "")
            if status == "timeout":
                events.append({"category": "timeout_unknown", "round": item.get("round_index")})
            elif status in {"error", "failed"}:
                events.append({"category": "agent_runtime_failure", "round": item.get("round_index"), "detail": executor.get("error")})
        report = str(item.get("auditor_report") or "")
        if re.search(r"(?i)(input_corruption|输入污染|文本污染|重复字符|字符污染)", report):
            events.append({"category": "input_corruption", "round": item.get("round_index")})
        if re.search(r"(?i)(wrong_location|目标位置错误|未能切换到)", report):
            events.append({"category": "wrong_location", "round": item.get("round_index")})
        if re.search(r"(?im)^\s*(?:状态|status)\s*[:：]\s*(?:incomplete|未完成)\s*$", report):
            events.append({"category": "subtask_incomplete", "round": item.get("round_index")})
    return events


def audit_is_complete(result: dict[str, object]) -> bool:
    rounds = result.get("rounds")
    if not isinstance(rounds, list):
        return False
    reports = [str(item.get("auditor_report") or "") for item in rounds if isinstance(item, dict) and str(item.get("auditor_report") or "").strip()]
    if not reports:
        return False
    report = reports[-1]
    return bool(
        re.search(r"(?im)^\s*(?:状态|status)\s*[:：]\s*(?:complete|完成)\s*$", report)
        and re.search(r"(?im)^\s*(?:完整性|integrity)\s*[:：]\s*clean\s*$", report)
        and re.search(r"(?im)^\s*(?:契约审计|contract\s+audit)\s*[:：]\s*(?:aligned|对齐)\s*$", report)
    )


def recovery_success_rate(result: dict[str, object]) -> float | None:
    rounds = result.get("rounds")
    if not isinstance(rounds, list):
        return None
    failures: list[int] = []
    for index, item in enumerate(rounds):
        if not isinstance(item, dict):
            continue
        executor = item.get("executor_status")
        status = str(executor.get("status") or "") if isinstance(executor, dict) else ""
        report = str(item.get("auditor_report") or "")
        if status in {"timeout", "error", "failed"} or re.search(r"(?im)^\s*(?:状态|status)\s*[:：]\s*(?:incomplete|未完成)\s*$", report):
            failures.append(index)
    if not failures:
        return None
    for failure in failures:
        for item in rounds[failure + 1 :]:
            if not isinstance(item, dict):
                continue
            report = str(item.get("auditor_report") or "")
            if re.search(r"(?im)^\s*(?:状态|status)\s*[:：]\s*(?:complete|完成)\s*$", report) and re.search(r"(?im)^\s*(?:完整性|integrity)\s*[:：]\s*clean\s*$", report):
                return 1.0
    return 0.0


def summarize_subtasks(result: dict[str, object]) -> dict[str, object]:
    """从官方合同和审计报告汇总子任务，不解析任何任务专属字段。"""
    rounds = result.get("rounds")
    if not isinstance(rounds, list):
        return {"count": 0, "completed_count": 0, "completion_rate": 0.0, "goals": []}
    entries: dict[str, dict[str, object]] = {}
    location_pattern = re.compile(r"([A-Za-z_][A-Za-z0-9_]*![A-Z]+\d+(?::[A-Z]+\d+)?)")
    for item in rounds:
        if not isinstance(item, dict):
            continue
        contract = str(item.get("task_contract") or "")
        state = str(item.get("task_state") or "")
        if re.sub(r"\s+", "", contract) in {"", "任务契约:", "任务契约："}:
            continue
        matches = location_pattern.findall(contract + "\n" + state)
        goal = matches[0] if matches else re.sub(r"\s+", " ", contract.strip())[:240]
        if not goal:
            continue
        entry = entries.setdefault(goal, {"goal": goal, "rounds": [], "audited_complete": False})
        entry["rounds"].append(item.get("round_index"))
        entry["audited_complete"] = bool(entry["audited_complete"] or audit_is_complete({"rounds": [item]}))
    goals = list(entries.values())
    completed = sum(1 for entry in goals if entry.get("audited_complete") is True)
    return {"count": len(goals), "completed_count": completed, "completion_rate": completed / len(goals) if goals else 0.0, "goals": goals}


def load_task(task_id: str):
    from task_loader import load_task_config
    return load_task_config(None, task_id=task_id, base_dir=str(REPO_ROOT / "evaluation_examples"), eval_version="v2", prefer_class=True)


async def main(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    layout = ensure_local_layout(root)
    run_output_dir = layout["runs"] / args.run_id
    if args.resume and not run_output_dir.exists():
        raise SystemExit(f"续跑目录不存在，不能续跑: {run_output_dir}")
    run_output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["OSWORLD_MCP_WINDOW_STATE_FILE"] = str(layout["workspace"] / "mcp_window_state.json")
    if args.vm_dir:
        os.environ["OSWORLD_DOCKER_VM_DIR"] = args.vm_dir
    if args.assets_dir:
        os.environ["OSWORLD_FILE_BASE_URL"] = args.assets_dir
    if not os.environ.get("OSWORLD_DOCKER_VM_DIR"):
        raise SystemExit("请通过 --vm-dir 或 OSWORLD_DOCKER_VM_DIR 指定 VM 目录")
    if not os.environ.get("OSWORLD_FILE_BASE_URL"):
        raise SystemExit("请通过 --assets-dir 或 OSWORLD_FILE_BASE_URL 指定任务资产目录")

    task = load_task(args.task_id)
    from desktop_env.desktop_env import DesktopEnv
    env = DesktopEnv(provider_name="docker", action_space="pyautogui", cache_dir=str(root / "cache"), screen_size=(1920, 1080), headless=True, require_a11y_tree=False, require_terminal=False, os_type="Ubuntu", path_to_vm=args.vm_path or None)
    bridge = OSWorldEnvironmentBridge(env, str(layout["tmp"]))
    try:
        observation = {"screenshot": env.controller.get_screenshot()} if args.resume else env.reset(task)
        startup_preflight = await asyncio.to_thread(bridge.startup_preflight)
        (run_output_dir / "setup.json").write_text(json.dumps({"task_id": args.task_id, "instruction": task.instruction, "screenshot_bytes": len(observation.get("screenshot") or b""), "startup_preflight": startup_preflight}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        model = args.model
        gui_patch = root / "gui-only-isolated.patch.yml"
        gui_patch.write_text((ISOLATED_DSH_ROOT / "osworld-plugin/gui-only.patch.yml").read_text(encoding="utf-8").replace(str(DSH_ROOT), str(ISOLATED_DSH_ROOT)), encoding="utf-8")
        intent_aware_tool = build_intent_aware_computer_tool(run_output_dir)
        with gui_patch.open("a", encoding="utf-8") as handle:
            handle.write(
                "\n# 通用动作级验证与语义步骤门控；角色权限由环境变量控制。\n"
                "- id: osworld-computer\n  disabled: true\n"
                "- insert:\n    - id: osworld-computer\n"
                + f"      name: {json.dumps(str(intent_aware_tool), ensure_ascii=False)}\n"
                "- insert:\n    - id: osworld-action-semantic-verifier\n"
                + f"      name: {json.dumps(str(REPO_ROOT / 'scripts/dsh/action-semantic-verifier.mjs'), ensure_ascii=False)}\n"
                "- insert:\n    - id: osworld-executor-action-loop-v1\n"
                + f"      name: {json.dumps(str(REPO_ROOT / 'scripts/dsh/action-loop-v1.mjs'), ensure_ascii=False)}\n"
                "- insert:\n    - id: isolated-episode-step-boundary\n"
                + f"      name: {json.dumps(str(ISOLATED_DSH_ROOT / 'osworld-plugin/cuadebug-segment-stop.mjs'), ensure_ascii=False)}\n"
            )
        model_patch = root / "model-isolated.patch.yml"
        model_patch.write_text("- id: agent-default-model\n  config:\n    provider: deepseek-official\n" + f"    model: {json.dumps(model, ensure_ascii=False)}\n", encoding="utf-8")
        adapters = {}
        for role in ("manager", "gui_executor", "gui_auditor"):
            adapters[role] = IsolatedDeepSeekGUIAdapter(workspace=layout["workspace"], prompt_dir=layout["tmp"] / "prompts", dsh_home=layout["dsh_home"], dsh_binary=Path(args.dsh_binary), gui_patch=gui_patch, model_patch=model_patch, model=model, vm_url=f"http://{env.vm_ip}:{env.server_port}", osworld_workspace=layout["workspace"], role=role, max_steps=args.agent_steps)
        config = HarnessConfig(max_total_episodes=args.max_rounds, workspace_path=str(layout["workspace"]), harness_dir=str(root / "harness"), log_dir=str(run_output_dir / "lh_harness"), prompt_language=args.prompt_language, prompt_context_mode=args.prompt_context_mode, manager_budget=EpisodeBudget(max_duration_seconds=args.role_timeout), gui_executor_budget=EpisodeBudget(max_duration_seconds=args.role_timeout), auditor_budget=EpisodeBudget(max_duration_seconds=args.role_timeout))
        task_prompt = (
            task.instruction
            + "\n\n请使用官方 LongHorizon-Harness 的 Manager、Executor、Auditor 协议。"
            "本次实验只允许图形界面执行：所有环境观察、应用切换、资料阅读、编辑和验证都必须路由为 GUI 任务；不得选择命令行路线，也不得通过终端代替图形界面操作。"
            "最终路由必须单独输出‘下一步: GUI任务’。"
            "Manager 根据原始任务和已审计状态动态拆分子任务，不得假设固定应用、文件、工作表、字段、坐标、目标值或子任务顺序。"
            "每轮必须只生成一个最小、边界清楚、可独立验收的当前子任务；不得把整个原始任务、多个区域或多个独立交付物放进一个合同。"
            "当前合同必须明确唯一目标对象、前置条件、允许范围、预期结果、完成条件、禁止事项和审计证据。"
            "在当前合同之后，必须输出一个通用的有序语义步骤路线，不得输出坐标或固定鼠标脚本。"
            "每个步骤单独一行，严格使用以下字段：SEMANTIC_STEP_1=语义目标；SEMANTIC_STEP_1_DONE_WHEN=可观察完成条件；"
            "随后依次输出 SEMANTIC_STEP_2、SEMANTIC_STEP_2_DONE_WHEN 等。步骤必须覆盖当前合同从准备、定位、修改到验证所需的语义过程，"
            "但每一步只描述要达到的状态，不描述固定坐标。一次只把当前第一个未完成步骤交给 Executor，后续步骤由宿主在验证通过后释放。"
            "如果关键资料尚未确认，当前子任务只能是确认一个必要的资料事实或环境事实，不能同时规划后续业务修改。"
            "Executor 只执行当前合同；Auditor 只读检查真实环境和最终状态。"
            "只有 Auditor 以独立证据确认当前合同完成后，Manager 才能锁定当前子任务并选择下一项；失败时根据审计缺口重新规划。"
            "不要把执行者自述当作完成证据，不要用自然语言摘要、截图变化或动作数量替代最终状态验证。"
        )
        result = await run_longhorizon(task=task_prompt, env=bridge, config=config, manager_agent=adapters["manager"], gui_executor_agent=adapters["gui_executor"], cli_executor_agent=adapters["gui_executor"], gui_auditor_agent=adapters["gui_auditor"], cli_auditor_agent=adapters["gui_auditor"], auditor_agent=adapters["gui_auditor"], resume=args.resume)
        score_result = {"status": "skipped", "reason": "未请求评分"} if args.skip_evaluation else evaluate_loaded_task(env)
        result["score"] = score_result
        result_path = run_output_dir / "result.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        artifact_report = capture_requested_artifact(env, run_output_dir, args.artifact_path)
        role_counts: dict[str, int] = {}
        role_durations_ms: dict[str, list[int]] = {}
        for metadata_path in sorted((run_output_dir / "lh_harness").rglob("metadata.json")):
            episode = json.loads(metadata_path.read_text(encoding="utf-8"))
            role = str(episode.get("role") or metadata_path.parent.parent.name)
            role_counts[role] = role_counts.get(role, 0) + 1
            duration = episode.get("duration_ms")
            if isinstance(duration, int):
                role_durations_ms.setdefault(role, []).append(duration)
        metrics = {
            "schema_version": 2,
            "run_id": args.run_id,
            "implementation": "official LongHorizon-Harness roles + generic OSWorld adapter",
            "task_id": args.task_id,
            "agent_steps_per_episode": args.agent_steps,
            "max_rounds": args.max_rounds,
            "role_episode_calls": role_counts,
            "total_role_episode_calls": sum(role_counts.values()),
            "provider_api_requests": None,
            "role_durations_ms": role_durations_ms,
            "token_usage": {"status": "官方 DSH 日志未提供可核验 usage，未估算"},
            "completion": {"status": result.get("status"), "completion_satisfied": result.get("completion_satisfied"), "rounds_run": result.get("rounds_run"), "abort_reason": result.get("abort_reason")},
            "subtask": {**summarize_subtasks(result), "last_audit_complete": audit_is_complete(result), "locked_only_after_audit": True},
            "failure_taxonomy": {"observed_events": observed_failure_events(result), "recovery_success_rate": recovery_success_rate(result)},
            "artifacts": {"result": str(result_path), "harness_report": str(run_output_dir / "lh_harness" / "report.json"), "artifact_verification": str(run_output_dir / "artifact_verification.json")},
            "artifact_verification": artifact_report,
            "score": score_result,
        }
        (run_output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "finished", "result": str(result_path)}, ensure_ascii=False))
        return 0
    finally:
        await bridge.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", default="deepseek-v4-flash-vision-exp")
    parser.add_argument("--dsh-binary", default=str(ISOLATED_DSH_ROOT / "apps/cli/lib/bin.js"))
    parser.add_argument("--skip-evaluation", action="store_true", help="仅调试运行链，不调用当前任务官方评分器")
    parser.add_argument("--vm-path", default="")
    parser.add_argument("--vm-dir", default="")
    parser.add_argument("--assets-dir", default="")
    parser.add_argument("--artifact-path", default="")
    parser.add_argument("--prompt-language", default="zh")
    parser.add_argument(
        "--prompt-context-mode",
        choices=("full", "compact"),
        default="full",
        help="角色上下文模式；full 保持原行为，compact 压缩历史审计上下文",
    )
    parser.add_argument("--max-rounds", type=int, default=1)
    parser.add_argument("--role-timeout", type=int, default=300)
    parser.add_argument("--agent-steps", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    def _request_shutdown(_signum, _frame):
        raise KeyboardInterrupt("收到终止信号，开始清理 OSWorld 环境")

    signal.signal(signal.SIGTERM, _request_shutdown)
    signal.signal(signal.SIGINT, _request_shutdown)
    try:
        raise SystemExit(asyncio.run(main(parse_args())))
    except KeyboardInterrupt as exc:
        print(f"\n{exc}", file=sys.stderr, flush=True)
        raise SystemExit(130)
