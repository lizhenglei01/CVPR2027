#!/usr/bin/env python3
"""运行官方 LongHorizon-Harness 的通用 OSWorld 适配入口。

本文件只负责把 OSWorld 环境和 DeepSeek Harness 接到官方
Manager/Executor/Auditor 协议上，不包含任务、应用、文件、坐标或字段专属规则。
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import io
import json
import os
import re
import signal
import shutil
import sys
from contextlib import redirect_stderr, redirect_stdout, suppress
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LH_ROOT = REPO_ROOT / "third_party/LongHorizon-Harness"
DSH_ROOT = Path(os.environ.get("DEEPSEEK_HARNESS_ROOT", "/home/lzl/deepseek-harness"))
DEFAULT_ROOT = Path(os.environ.get("LONGHORIZON_OSWORLD_ROOT", "/mnt/docker_disk/tmp/data"))
DEFAULT_VM_PATH = os.environ.get(
    "OSWORLD_VM_PATH",
    "/media/lzl/Windows-SSD/Windows/WINDOWS/image/osworld-v2-ubuntu-x86.qcow2",
)
DEFAULT_VM_DIR = os.environ.get(
    "OSWORLD_DOCKER_VM_DIR",
    "/media/lzl/Windows-SSD/Windows/WINDOWS/image",
)
DEFAULT_ASSETS_DIR = os.environ.get(
    "OSWORLD_FILE_BASE_URL",
    "/media/lzl/EAGET忆捷/image",
)
ISOLATED_DSH_ROOT = DEFAULT_ROOT / "dsh_source_v015"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(LH_ROOT / "src"))

from experiments.longhorizon_osworld.deepseek_gui_adapter import IsolatedDeepSeekGUIAdapter  # noqa: E402
from experiments.longhorizon_osworld.manual_gui_relay import ManualGUIExecutorAdapter, ManualPromptRelayAdapter  # noqa: E402
from experiments.longhorizon_osworld.codex_relay_backend import CodexRelayBackend  # noqa: E402
from experiments.longhorizon_osworld.desktop_bridge import OSWorldEnvironmentBridge, ensure_local_layout  # noqa: E402
from experiments.longhorizon_osworld.runtime_evaluation import evaluate_loaded_task  # noqa: E402
from experiments.longhorizon_osworld.round_checkpoint import save_application_state_if_eligible  # noqa: E402
from experiments.longhorizon_osworld.vm_checkpoint import (  # noqa: E402
    prepare_resume_branch,
    round_checkpoint_reasons,
    save_round_checkpoint,
    snapshot_name,
)
from experiments.longhorizon_osworld.task_run_supervisor import TaskRunSupervisor  # noqa: E402
from experiments.longhorizon_osworld.score_expectation import (  # noqa: E402
    build_score_expectation_prompt,
    format_manager_expectation_context,
    normalize_score_expectation,
    parse_json_object,
    score_scalar,
)
from lh_harness.manager import run as run_longhorizon  # noqa: E402
from lh_harness.types import EpisodeBudget, EpisodeResult, HarnessConfig  # noqa: E402


def evaluate_loaded_task_quietly(env):
    """Keep evaluator diagnostics out of role-facing/runtime console context."""
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return evaluate_loaded_task(env)


PROGRESS_FIRST_MANAGER_POLICY = """
通用 Manager 推进策略（progress-first）：
- 每轮区分具体修改、必要界面导航和证据判断。具体修改与必要导航均可通过 `下一步: GUI任务` 交给 Executor；MANAGER_REVIEW_REQUIRED 是证据状态，不是路由。
- 纯观察、枚举、候选发现和跨页面对照属于 Manager/Auditor 的视觉职责，不得作为 Executor 的 GUI 子任务；Manager 必须先利用当前视觉证据完成判断，再给出一个明确可定位、可执行的修改目标。
- 如果目标页面或区域尚未显示，但有明确的导航入口，Manager 应分派一个必要导航动作（切页、打开目标视图、展开、滚动或缩放），以目标区域显示清楚为本轮完成条件。Executor 完成后立即交接，由 Manager/Auditor 根据新截图诊断；不要求 Executor 输出候选清单。只有缺失证据无法通过已知的允许操作获取时才选择 `下一步: 阻塞`。
- 观察/定位只用于解除真实阻塞依赖；同一事实一旦被 Auditor 确认，不得重复安排纯观察。
- 当 GUI 步骤需要读取任务资料、界面数据或规则时，Executor 应在操作过程中顺手记录与原始目标有关的可见事实及其页面/区域出处；Auditor 核验后把事实写入可信状态，Manager 后续据此行动，不重复读取已确认内容。
- 阅读/查找类子任务的验收结果不要求一定找到文字或数据。Manager 应允许“内容已读到”与“目标范围已核实为空/无匹配项”两种有效结果；空白视口、被遮挡或疑似未加载不能直接当成空白结论。Auditor 核实确为空后，Manager 应记录该否定结果并继续任务，不得反复安排同一查看。
- 每轮只安排一个主状态变化，但优先选择会改变任务目标状态的动作；不要把多个连续轮次消耗在同一对象的重复定位上。
- 完成必要的最小前置确认后，立即进入执行，不等待无关的额外截图或窗口确认。
- 规划轮次时预留足够预算给实际修改、保存/提交和最终验收；不能把最后轮次耗在纯前置观察。
- GUI 修改动作必须声明通用动作意图、目标范围、明确起点/终点和需要保持不变的属性；动作失败后更换策略，不重复同一失败动作。
- Auditor 已确认某个动作结果后，不要再次安排相同动作或相同观察。
- 默认不要把纯观察或纯枚举作为独立子任务；如果当前截图已经能定位问题，必须直接输出一个明确的修改目标。
- 证据可见后由 Manager 自己产出诊断和下一轮唯一修改目标；必要导航的完成只代表视图已就绪，不代表内容修复完成。不要重复导航到已经清晰可见的区域。
- Executor 不负责全范围审查；修改后由 Auditor 统一复查当前作用范围并发现其他问题。
- 每轮只能处理一个最小未完成范围；当任务包含多个页面、区域或对象集合时，只选择当前最高优先级的一个范围，不要在同一轮顺带扫描后续页面。
""".strip()


COVERAGE_AUDIT_MANAGER_POLICY = """
通用目标覆盖审计协议（适用于所有任务，不读取 evaluator/GT）:
- Manager 必须为当前语义步骤定义一个当前作用范围，并说明要枚举的对象类型、完成条件和保持不变的约束；不要写任务专属坐标或固定对象数量。
- 请在 Manager 输出末尾严格给出以下字段：
  COVERAGE_SCOPE_ID=<当前语义作用范围的稳定语义 id>
  COVERAGE_OBJECT_TYPES=["对象类型1","对象类型2"]
  COVERAGE_COMPLETION=<所有候选对象通过时才成立的完成条件>
  COVERAGE_PRESERVE=["需要保持不变的通用约束"]
- Executor 每次只处理一个 Manager 明确指定的可执行目标；不得自行承担 Coverage Scanner 或全范围审计。
- 每次修改后的全范围扫描由 Auditor 完成；Executor 只需报告当前目标是否达到目标状态。
- 全范围完成条件只约束 Auditor/Manager 的子任务验收，不阻塞 Executor 对当前唯一目标返回 COMPLETE。
- MCP/隐藏状态只能用于后台真值记录和离线诊断；正式决策只能依据角色允许看到的视觉信息和动作证据。
""".strip()


def _print_harness_progress(event: str, payload: dict[str, object]) -> None:
    """把官方轮次事件转换成简短中文终端状态。"""
    round_id = payload.get("round", "?")
    role = {
        "manager": "任务管理器",
        "gui_executor": "图形执行器",
        "gui_auditor": "独立审计器",
        "subtask_scorer": "子任务评分器",
        "final_response": "最终汇总",
    }.get(str(payload.get("role", "")), str(payload.get("role", "")))
    status = {"completed": "完成", "error": "错误", "failed": "失败", "cancelled": "已取消"}.get(str(payload.get("status", "")), str(payload.get("status", "")))
    if event == "round_start":
        print(f"\n【轮次开始】第 {round_id} 轮 / 共 {payload.get('round_budget', '?')} 轮", flush=True)
    elif event == "role_start":
        print(f"【角色开始】第 {round_id} 轮：{role}", flush=True)
    elif event == "role_done":
        detail = f"，下一步：{payload.get('next_step')}" if payload.get("next_step") else ""
        print(f"【角色结束】第 {round_id} 轮：{role}，状态：{status}{detail}", flush=True)
    elif event == "resumed":
        print(f"【继续运行】从第 {payload.get('from_round', '?')} 轮之后继续", flush=True)
    elif event == "supervisor_decision":
        decision = str(payload.get("decision") or "review").upper()
        review = payload.get("codex_review") if isinstance(payload.get("codex_review"), dict) else {}
        attempts = review.get("reflection_attempt_count")
        suffix = f"；复核 {attempts} 次" if attempts else ""
        print(f"【任务监督】第 {round_id} 轮：{decision}{suffix}；{_short(payload.get('reason'), 220)}", flush=True)


def _short(value: object, limit: int = 180) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


async def _stream_action_progress(run_output_dir: Path, event_sink=None) -> None:
    """实时打印任务合同、当前语义步骤、技能和每个原子动作。"""
    evidence_path = run_output_dir / "workspace" / "action_evidence" / "action_loop_v1.jsonl"
    harness_dir = run_output_dir / "lh_harness"
    seen = 0
    seen_skill_events: set[int] = set()
    last_contract = ""
    last_state = ""
    labels = {
        "ACTION_SUCCESS": "动作成功",
        "ACTION_FAILED": "动作失败",
        "ACTION_UNCERTAIN": "动作不确定",
    }
    while True:
        try:
            round_dirs = sorted(harness_dir.glob("role_orchestration/rounds/round_*/"))
            if round_dirs:
                latest = round_dirs[-1]
                contract_path = latest / "task_contract.txt"
                state_path = latest / "task_state.txt"
                if contract_path.exists():
                    contract = contract_path.read_text(encoding="utf-8", errors="replace").strip()
                    if contract and contract != last_contract:
                        last_contract = contract
                        print(f"【当前大子任务】{_short(contract, 500)}", flush=True)
                if state_path.exists():
                    state = state_path.read_text(encoding="utf-8", errors="replace").strip()
                    if state and state != last_state:
                        last_state = state
                        print(f"【当前任务状态】{_short(state, 500)}", flush=True)
            lines = evidence_path.read_text(encoding="utf-8", errors="replace").splitlines() if evidence_path.exists() else []
            for line in lines[seen:]:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event_sink is not None:
                    try:
                        event_sink(item)
                    except Exception:
                        pass
                event = item.get("event")
                if event == "SKILL_HINTS_RETRIEVED":
                    skills = item.get("skills") if isinstance(item.get("skills"), list) else []
                    names = [
                        f"{_short(skill.get('skill_name') or skill.get('skill_id'), 80)}（{skill.get('status', '未知')}）"
                        for skill in skills if isinstance(skill, dict)
                    ]
                    print(f"【技能参考】当前语义步骤 {_short(item.get('semantic_step', {}).get('step_id') if isinstance(item.get('semantic_step'), dict) else item.get('semantic_step_index'))}；候选：{'、'.join(names) if names else '无'}", flush=True)
                    continue
                if event in {"ORACLE_PRECHECK_REQUIRED", "ORACLE_PRECHECK_PASSED"}:
                    action = item.get("action") if isinstance(item.get("action"), dict) else {}
                    print(f"【动作前检查】{event}；目标：{_short(action.get('target'))}；允许范围：{_short(item.get('mcp_window_range'))}；前台：{_short(item.get('oracle_before', {}).get('active_window') if isinstance(item.get('oracle_before'), dict) else '')}", flush=True)
                    continue
                if event != "action_verification":
                    continue
                action = item.get("action") if isinstance(item.get("action"), dict) else {}
                result = labels.get(str(item.get("verification") or item.get("action_effect") or ""), str(item.get("verification") or item.get("action_effect") or "未知"))
                semantic = item.get("semantic_step") if isinstance(item.get("semantic_step"), dict) else {}
                skill_usage = item.get("skill_usage") if isinstance(item.get("skill_usage"), dict) else {}
                skill_text = skill_usage.get("declared_skill_id") or ("已提供参考，未声明采用" if skill_usage.get("reference_available") else "未使用")
                print(
                    f"【动作 {item.get('step', '?')}】{action.get('action', '未知')}；"
                    f"目标：{str(action.get('target') or '')[:100]}；"
                    f"目的：{str(action.get('purpose') or '')[:100]}；"
                    f"预期：{str(action.get('expected_effect') or '')[:120]}；"
                    f"结果：{result}；当前语义步骤：{_short(semantic.get('goal') or semantic.get('step_id') or item.get('semantic_step_index'), 160)}；"
                    f"阶段：{item.get('stage_status') or item.get('local_stage') or '未知'}；"
                    f"技能：{_short(skill_text, 100)}；是否推进：{item.get('stage_after') or '未知'}",
                    flush=True,
                )
            seen = len(lines)
        except OSError:
            pass
        await asyncio.sleep(0.5)


class UnsupportedRouteAdapter:
    """GUI-only 路由策略失效时的安全兜底适配器。

    正常情况下，Harness 的 ``route_policy=gui_only`` 会在绑定执行器前把
    Manager 的 CLI 路由转换为 GUI，因此不会走到这里。保留该适配器是为了
    防止未来绕过路由策略时静默把 GUI 适配器冒充成 CLI 适配器。
    """

    async def run_episode(self, prompt, env, budget, live_trajectory_path=None):
        return EpisodeResult(
            status="error",
            error="当前运行配置为仅图形界面，官方 Manager 选择了命令行路线；未执行任何动作",
            metadata={"route_guard": "gui_only", "requested_route": "cli"},
        )


def _normalize_gui_only_manager_output(text: str) -> str:
    """Return a display-only GUI-only route normalization.

    The authoritative conversion now happens in the Harness after parsing the
    Manager route.  This helper is retained for callers that only need a
    normalized display string; it must not be used as the execution control
    path because that would hide the Manager's original route decision.
    """
    raw = str(text or "").strip()
    route_pattern = re.compile(
        r"^\s*[`*]*下一步\s*[:：]\s*(GUI任务|CLI任务|请示用户|完成|阻塞)"
        r"(?:\s+.*)?[`*]*\s*$"
    )
    lines = raw.splitlines()
    found_route = False
    normalized: list[str] = []
    for line in lines:
        match = route_pattern.match(line)
        if not match:
            normalized.append(line)
            continue
        found_route = True
        route = match.group(1)
        if route == "GUI任务":
            normalized.append("下一步: GUI任务")
        elif route == "CLI任务":
            normalized.append("下一步: GUI任务")
            normalized.append("路由说明: GUI-only 宿主已将 Manager 的 CLI 路由转换为 GUI。")
        else:
            normalized.append(f"下一步: {route}")
    if not found_route:
        # 任务内容仍然存在时，GUI-only 宿主可以安全补充唯一允许的路线；
        # 如果连任务内容都没有，则阻塞，避免凭空启动 Executor。
        has_task_content = any(
            marker in raw for marker in ("任务:", "任务：", "任务契约:", "任务契约：")
        )
        normalized.append("下一步: GUI任务" if has_task_content else "下一步: 阻塞")
    return "\n".join(normalized).strip()


class GUIOnlyManagerAdapter(IsolatedDeepSeekGUIAdapter):
    """只补充通用合同字段和当前语义步骤路线；不注入任务专属规则。"""

    async def run_episode(self, prompt, env, budget, live_trajectory_path=None):
        prompt += (
            "\n\nManager 当前只需要生成一个最小、可独立验收的语义子任务合同，不要重述整个总任务。"
            "合同请简洁包含：当前目标、目标对象、预期状态、前置条件、允许变化、必须保持不变的内容、完成标准、禁止事项、审计证据。"
            "GUI 任务还必须包含一个有顺序的短语义路线，以及明确标出的‘当前执行步骤’。路线通常包含定位、确认、操作、验证等阶段，但必须根据当前任务动态生成。"
            "当前执行步骤是一个语义目标或阶段，不是一个固定鼠标动作；必须明确目标对象、步骤目的、可接受的中间状态、完成标准、禁止越界和失败后的缺口。完成该步骤可能需要多个原子 GUI 动作，但不得提前写死坐标或固定动作脚本。"
            "在当前执行步骤之后必须补充‘执行细化说明:’，说明本轮唯一目标、证据、允许/禁止变化、动作后的可观察完成标准和失败后的替代策略。若缺少目标视图，分派具体必要导航并以视图显示为完成标准；候选诊断由 Manager/Auditor 在取得截图后完成，不交给 Executor 猜测。"
            "后续步骤可以写入路线供 Manager 维护，但不得要求 Executor 提前执行；目标必须足够具体，使 Executor 能在当前截图中定位，具体动作和像素坐标由 Executor 在当前步骤内动态决定，不得写死任务专属规则。"
            "请使用明确标题‘步骤路线:’和‘当前执行步骤:’，当前步骤必须位于单独区块中；不要把后续步骤混入当前步骤的执行要求。"
            "合同必须从原始任务说明和已审计状态推导，不能引用其它任务的文件、工作表、单元格或答案。"
            "GUI-only 路由由宿主固定；你只需提供上述任务内容，宿主会补充唯一合法路由。"
            "当前语义步骤还必须定义通用覆盖审计合同：作用范围、对象类型、完成条件和保持不变约束；"
            "如果当前步骤涉及读取原始任务所需的资料、规则或界面数据，应要求 Executor 在导航/查看过程中记录直接可见的关键信息及其出处；Auditor 根据截图核验并写入可信状态，Manager 后续复用已核实信息规划修改，不重复安排已完成的信息读取。"
            "完成不能依据单个最显眼对象，要等整个作用范围重新扫描后确认。"
            "默认不要输出纯观察/纯枚举子任务；当前截图能定位问题时直接生成修改目标。必要的切页、打开、展开、滚动或缩放可以单独作为 GUI 前置任务，完成后交接截图，由 Manager/Auditor 判断问题；不要求 Executor 枚举或审计。"
            "每轮只能处理一个最小未完成范围；如果任务包含多个页面或区域，只选择当前最高优先级的一个页面/区域，不能把第2、3、4页合并成一次观察，也不能提前扫描后续范围。"
        )
        result = await super().run_episode(prompt, env, budget, live_trajectory_path)
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        visible = metadata.get("assistant_visible_output")
        if isinstance(visible, str):
            # Keep the raw visible Manager plan intact.  The Harness must parse
            # the original route, record it, and then apply config.route_policy
            # before binding an executor. Rewriting this field here would make
            # the original CLI decision invisible to route telemetry.
            metadata["route_policy"] = "gui_only"
        result.metadata = metadata
        return result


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


def load_task(
    task_id: str,
    *,
    task_root: str | None = None,
    task_domain: str | None = None,
    eval_version: str = "v2",
):
    from task_loader import load_task_config
    if eval_version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported evaluation version: {eval_version}")
    return load_task_config(
        None,
        task_id=task_id,
        base_dir=task_root or str(REPO_ROOT / "evaluation_examples"),
        domain=task_domain,
        eval_version=eval_version,
        prefer_class=(eval_version == "v2"),
    )


def task_instruction(task: object) -> str:
    """Return the instruction from either a V2 task class or V1 JSON config."""
    value = task.get("instruction") if isinstance(task, dict) else getattr(task, "instruction", None)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Loaded task has no non-empty instruction")
    return value


def build_runtime_gui_patch(run_output_dir: Path) -> Path:
    """为本次运行生成隔离补丁，并真正挂载 Executor 闭环插件。

    Manager、Executor、Auditor 仍由官方 LongHorizon 编排；这里仅把动作级
    验证插件安装到三者共享的 DSH 补丁中。插件通过角色环境变量只在
    ``gui_executor`` 进程内生效，避免验证结果污染 Manager 或 Auditor。
    """
    gui_patch = run_output_dir / "gui-only-with-executor-loop.patch.yml"
    base_patch = (ISOLATED_DSH_ROOT / "osworld-plugin/gui-only.patch.yml").read_text(encoding="utf-8")
    base_patch = base_patch.replace(str(DSH_ROOT), str(ISOLATED_DSH_ROOT))
    local_plugins = (
        "\n# 通用 Executor 动作级闭环；不包含任何任务专属规则。\n"
        "- insert:\n"
        "    - id: osworld-action-semantic-verifier\n"
        f"      name: {json.dumps(str(REPO_ROOT / 'scripts/dsh/action-semantic-verifier.mjs'), ensure_ascii=False)}\n"
        "\n- insert:\n"
        "    - id: osworld-executor-action-loop-v1\n"
        f"      name: {json.dumps(str(REPO_ROOT / 'scripts/dsh/action-loop-v1.mjs'), ensure_ascii=False)}\n"
    )
    gui_patch.write_text(base_patch + local_plugins, encoding="utf-8")
    return gui_patch


def build_intent_aware_computer_tool(run_output_dir: Path) -> Path:
    """为本次运行生成允许动作元数据的 GUI 工具副本。

    ``target/purpose/expected_effect`` 只用于记录和验证，实际执行函数
    仍只读取官方 GUI 动作参数。把它们声明进工具协议，避免模型生成后
    被 ``additionalProperties: false`` 在进入验证插件前丢弃。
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
        "        stage_goal: { type: 'string', description: 'observable goal of the current stage' },\n"
        "        skill_id: { type: 'string', description: 'skill reference adopted for this action, or none' },\n"
        "        skill_used: { type: 'string', description: 'legacy alias for adopted skill reference' },\n"
        "        skill_reason: { type: 'string', description: 'why the selected skill is applicable, or why no skill is applicable' }"
    )
    if marker not in source:
        raise RuntimeError("无法在 GUI 工具副本中定位 seconds 参数，拒绝生成不完整协议")
    # Defense in depth: the registered computer tool itself must convert the
    # model's target rectangle to the click center.  Middleware validation is
    # useful evidence, but it is not the final execution boundary.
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
  const x = Math.round((target.x1 + target.x2) / 2)
  const y = Math.round((target.y1 + target.y2) / 2)
  return {
    ...args,
    target_bbox: target,
    screen_target_bbox: target,
    source_target_bbox: source,
    x,
    y,
    bbox_center: { x, y },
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


async def main(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    layout = ensure_local_layout(root)
    run_output_dir = layout["runs"] / args.run_id
    branch_manifest = None
    if args.resume_round is not None:
        if args.resume or not args.resume_from_run_id:
            raise SystemExit("--resume-round 需要 --resume-from-run-id，且不能与旧 --resume 同时使用")
        if args.resume_round < 1 or args.resume_round >= args.max_rounds:
            raise SystemExit("--resume-round 必须在 1 到 max-rounds-1 之间，续跑才能留有后续轮次预算")
        if not args.round_vm_checkpoints:
            raise SystemExit("从轮次检查点续跑需要启用 --round-vm-checkpoints")
        branch_manifest = prepare_resume_branch(
            root=root,
            source_root=args.resume_source_root or None,
            source_run_id=args.resume_from_run_id,
            round_index=args.resume_round,
            branch_run_id=args.run_id,
            task_id=args.task_id,
            share_vm_state=args.resume_share_vm_state,
        )
    elif args.resume_share_vm_state:
        raise SystemExit("--resume-share-vm-state 必须与 --resume-round 和 --resume-from-run-id 一起使用")
    if args.resume and not run_output_dir.exists():
        raise SystemExit(f"续跑目录不存在，不能续跑: {run_output_dir}")
    run_output_dir.mkdir(parents=True, exist_ok=True)
    # 每次运行使用独立提示、账本、动作证据和 DSH 状态，避免旧任务或旧
    # 轮次的文件污染当前 Manager/Executor/Auditor 上下文。
    run_layout = {
        "workspace": run_output_dir / "workspace",
        "tmp": run_output_dir / "tmp",
        "dsh_home": run_output_dir / "dsh_home",
    }
    for path in run_layout.values():
        path.mkdir(parents=True, exist_ok=True)
    if args.round_vm_checkpoints or (
        args.operator_guidance_executor
        and (
            args.operator_guidance_checkpoint_interval > 0
            or args.operator_guidance_checkpoint_time_seconds > 0
        )
    ):
        os.environ["OSWORLD_DOCKER_VM_STATE_DIR"] = str(run_output_dir / "vm_state")
        os.environ["OSWORLD_DOCKER_RUN_ID"] = args.run_id
    if branch_manifest is not None:
        os.environ["OSWORLD_DOCKER_RESTORE_SNAPSHOT"] = str(
            branch_manifest["vm"]["qemu_snapshot"]
        )
    # The immutable DSH execution object cannot carry host-generated mapped
    # coordinates back through pre-execute.  The action loop and the concrete
    # computer tool share this per-run MCP window geometry bridge instead.
    os.environ["OSWORLD_MCP_WINDOW_STATE_FILE"] = str(run_layout["workspace"] / "mcp_window_state.json")
    if args.skill_library:
        source_skill_library = Path(args.skill_library).expanduser().resolve()
        if not source_skill_library.is_file():
            raise SystemExit(f"技能库文件不存在: {source_skill_library}")
        target_skill_library = run_layout["workspace"] / "skill_library.json"
        default_skill_library = REPO_ROOT / "experiments/longhorizon_osworld/default_skill_library.json"
        if source_skill_library == default_skill_library.resolve():
            shutil.copy2(source_skill_library, target_skill_library)
        else:
            from experiments.longhorizon_osworld.skill_runtime import merge_skill_library_payloads

            default_payload = json.loads(default_skill_library.read_text(encoding="utf-8"))
            custom_payload = json.loads(source_skill_library.read_text(encoding="utf-8"))
            merged_payload = merge_skill_library_payloads(default_payload, custom_payload)
            target_skill_library.write_text(
                json.dumps(merged_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        print(f"【技能库加载】{source_skill_library}", flush=True)
    if args.vm_dir:
        os.environ["OSWORLD_DOCKER_VM_DIR"] = args.vm_dir
    if args.assets_dir:
        os.environ["OSWORLD_FILE_BASE_URL"] = args.assets_dir
    if not os.environ.get("OSWORLD_DOCKER_VM_DIR"):
        raise SystemExit("请通过 --vm-dir 或 OSWORLD_DOCKER_VM_DIR 指定 VM 目录")
    if not os.environ.get("OSWORLD_FILE_BASE_URL"):
        raise SystemExit("请通过 --assets-dir 或 OSWORLD_FILE_BASE_URL 指定任务资产目录")

    task = load_task(
        args.task_id,
        task_root=args.task_root,
        task_domain=args.task_domain,
        eval_version=args.eval_version,
    )
    # Pass the generic task identity to the isolated verifier only for
    # context-specific skill statistics; it is never used as a task rule.
    os.environ["OSWORLD_TASK_ID"] = str(args.task_id)
    from desktop_env.desktop_env import DesktopEnv
    env = DesktopEnv(provider_name="docker", action_space="pyautogui", cache_dir=str(root / "cache"), screen_size=(1920, 1080), headless=True, require_a11y_tree=False, require_terminal=False, os_type="Ubuntu", path_to_vm=args.vm_path or None)
    bridge = OSWorldEnvironmentBridge(env, str(run_layout["tmp"]))
    codex_backend: CodexRelayBackend | None = None
    try:
        if branch_manifest is not None:
            # The provider has already restored QEMU RAM/device/disk state.
            # Bind OSWorld's evaluator/task metadata without running task setup,
            # which would reset the restored desktop.
            env._set_task_info(task)
            desktop_state = branch_manifest.get("desktop_env_state")
            if isinstance(desktop_state, dict):
                actions = desktop_state.get("action_history")
                if isinstance(actions, list):
                    env.action_history = actions
                if isinstance(desktop_state.get("traj_no"), int):
                    env._traj_no = desktop_state["traj_no"]
                if isinstance(desktop_state.get("step_no"), int):
                    env._step_no = desktop_state["step_no"]
            observation = {"screenshot": env.controller.get_screenshot()}
        else:
            if args.resume:
                # An in-place resume skips env.reset(task) to preserve the
                # restored desktop, but still needs the task's evaluator and
                # task metadata for score snapshots and per-round scoring.
                env._set_task_info(task)
            observation = {"screenshot": env.controller.get_screenshot()} if args.resume else env.reset(task)
        # Give application startup overlays time to appear, then clear them
        # before the first Manager call. This is generic keyboard-only setup;
        # it does not consume an HOr round or contain task-specific targets.
        startup_preflight = (
            {"status": "skipped", "reason": "纯人工指导模式不在操作员指令外执行 GUI 动作"}
            if args.operator_guidance_executor
            else {"status": "skipped", "reason": "续跑必须保持恢复后的桌面原样"}
            if branch_manifest is not None or args.resume
            else await asyncio.to_thread(
                bridge.startup_preflight,
                attempts=8,
                initial_delay=5.0,
            )
        )
        instruction = task_instruction(task)
        (run_output_dir / "setup.json").write_text(json.dumps({"task_id": args.task_id, "instruction": instruction, "screenshot_bytes": len(observation.get("screenshot") or b""), "startup_preflight": startup_preflight}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        model = args.model
        if args.codex_relay:
            role_aliases = None
            if args.replay_mode == "three_role":
                role_aliases = {
                    "manager": "manager",
                    "score_predictor": "manager",
                    "semantic_step_judge": "manager",
                    "manager_plan_supervisor": "supervisor",
                    "gui_executor": "executor",
                    "skill_matcher": "executor",
                    "action_verifier": "supervisor",
                    "action_advice_supervisor": "supervisor",
                    "action_feedback_guard": "supervisor",
                    "gui_auditor": "supervisor",
                    "task_supervisor": "supervisor",
                    "task_run_supervisor": "supervisor",
                    "task_fact_resolver": "supervisor",
                    "subtask_scorer": "supervisor",
                    "final_response": "supervisor",
                }
            codex_backend = CodexRelayBackend(
                workspace=run_layout["workspace"],
                run_id=args.run_id,
                model=args.codex_model or None,
                role_timeout_seconds=args.role_timeout,
                role_aliases=role_aliases,
            )
        score_profile_path = run_output_dir / "score_expectation.json"
        score_profile: dict[str, object] = {"likely_score_bearing_parts": []}
        if (args.resume or branch_manifest is not None) and score_profile_path.is_file():
            try:
                saved_profile = json.loads(score_profile_path.read_text(encoding="utf-8"))
                if isinstance(saved_profile, dict):
                    score_profile = saved_profile
            except (OSError, json.JSONDecodeError):
                pass
        elif (
            codex_backend is not None
            and not args.operator_guidance_executor
            and args.replay_mode != "three_role"
        ):
            # A dedicated fresh role receives only the task's original
            # instruction. No evaluator, score snapshot, screenshots, run
            # history, or conversation history are included in this forecast.
            forecast = await codex_backend.request(
                role="score_predictor",
                prompt=build_score_expectation_prompt(instruction),
                request_id=f"{args.run_id}_blind_score_forecast",
                timeout_seconds=args.role_timeout,
            )
            forecast_text = str(forecast.get("text") or "")
            score_profile = normalize_score_expectation(parse_json_object(forecast_text))
            score_profile["forecast_status"] = forecast.get("status")
            score_profile["thread_reused"] = forecast.get("thread_reused")
            score_profile["raw_manager_response"] = forecast_text
            score_profile["input_scope"] = {
                "task_instruction_only": True,
                "evaluator_source_provided": False,
                "score_snapshot_provided": False,
                "run_history_provided": False,
                "conversation_history_provided": False,
            }
            score_profile_path.write_text(
                json.dumps(score_profile, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"【盲预测完成】Manager 预测 {len(score_profile.get('likely_score_bearing_parts', []))} 项候选结果；未提供评分器或分数",
                flush=True,
            )
        manager_planning_context = format_manager_expectation_context(score_profile)
        initial_score_snapshot = None
        if score_profile.get("likely_score_bearing_parts") and not args.operator_guidance_executor:
            try:
                initial_score_snapshot = score_scalar(evaluate_loaded_task_quietly(env))
            except Exception:
                # Score-delta supervision is disabled when a generic baseline
                # snapshot cannot be read; the blind forecast itself still runs.
                initial_score_snapshot = None
        gui_patch = build_runtime_gui_patch(run_output_dir)
        intent_aware_tool = build_intent_aware_computer_tool(run_output_dir)
        with gui_patch.open("a", encoding="utf-8") as handle:
            handle.write("\n- id: osworld-computer\n  disabled: true\n- insert:\n    - id: osworld-computer\n" + f"      name: {json.dumps(str(intent_aware_tool), ensure_ascii=False)}\n" + "- insert:\n    - id: isolated-episode-step-boundary\n" + f"      name: {json.dumps(str(ISOLATED_DSH_ROOT / 'osworld-plugin/cuadebug-segment-stop.mjs'), ensure_ascii=False)}\n")
        model_patch = run_output_dir / "model-isolated.patch.yml"
        model_patch.write_text("- id: agent-default-model\n  config:\n    provider: deepseek-official\n" + f"    model: {json.dumps(model, ensure_ascii=False)}\n", encoding="utf-8")
        adapters = {}
        action_checkpoint_callback = None
        if args.operator_guidance_executor and (
            args.operator_guidance_checkpoint_interval > 0
            or args.operator_guidance_checkpoint_time_seconds > 0
        ):
            action_checkpoint_root = run_output_dir / "action_checkpoints"
            checkpoint_sequence = sum(
                1 for path in action_checkpoint_root.glob("checkpoint_*") if path.is_dir()
            )

            def action_checkpoint_callback(action_count, screenshot_bytes, metadata):
                nonlocal checkpoint_sequence
                checkpoint_sequence += 1
                attempt_id = f"checkpoint_{checkpoint_sequence:05d}"
                checkpoint_dir = action_checkpoint_root / attempt_id
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                snapshot_name = f"lh_operator_{checkpoint_sequence:05d}"
                # QEMU savevm stores RAM/device/disk state in this run's overlay.
                event_path = action_checkpoint_root / "events.jsonl"
                base_event = {
                    "attempt_id": attempt_id,
                    "run_id": args.run_id,
                    "task_id": args.task_id,
                    "executed_gui_action_count": int(action_count),
                    "qemu_snapshot": snapshot_name,
                    "created_at": datetime.now().astimezone().isoformat(),
                    "metadata": metadata,
                }
                with event_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({**base_event, "status": "saving"}, ensure_ascii=False) + "\n")
                    stream.flush()
                try:
                    monitor_result = env.provider.save_state(env.path_to_vm, snapshot_name)
                    screenshot_path = None
                    if screenshot_bytes:
                        try:
                            screenshot_path = checkpoint_dir / "desktop.png"
                            screenshot_path.write_bytes(screenshot_bytes)
                        except OSError:
                            screenshot_path = None
                    manifest = {
                        **base_event,
                        "status": "complete",
                        "monitor_confirmation": bool(monitor_result),
                        "screenshot": str(screenshot_path) if screenshot_path else None,
                    }
                    if not manifest["monitor_confirmation"]:
                        raise RuntimeError("QEMU 未确认快照已写入")
                    (checkpoint_dir / "checkpoint.json").write_text(
                        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    with event_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(manifest, ensure_ascii=False) + "\n")
                        stream.flush()
                    print(
                        f"【完整快照已确认】GUI动作={action_count} QEMU标签={snapshot_name} "
                        f"原因={metadata.get('checkpoint_reason', 'fallback')} 目录={checkpoint_dir}",
                        flush=True,
                    )
                    return True
                except Exception as exc:
                    failure = {
                        **base_event,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "failed_at": datetime.now().astimezone().isoformat(),
                    }
                    with event_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(failure, ensure_ascii=False) + "\n")
                        stream.flush()
                    (checkpoint_dir / "checkpoint_error.json").write_text(
                        json.dumps(failure, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    print(f"【完整快照失败】保留上一个已确认快照：{failure['error']}", flush=True)
                    return False

        if args.operator_guidance_executor:
            adapter = ManualGUIExecutorAdapter(
                workspace=run_layout["workspace"],
                backend=codex_backend,
                max_steps=args.operator_guidance_max_actions,
                executor_session_actions=args.executor_session_actions,
                enable_action_batches=True,
                max_batch_actions=None,
                disable_action_loop_timeout=args.disable_action_loop_timeout,
                operator_guidance=True,
                action_checkpoint_interval=args.operator_guidance_checkpoint_interval,
                action_checkpoint_time_seconds=args.operator_guidance_checkpoint_time_seconds,
                action_checkpoint_callback=action_checkpoint_callback,
            )
            print(
                "【纯人工指导模式】只有操作员提供目标和下一步指导；Codex Executor 只翻译为 GUI 动作。"
                "Manager、Auditor、监督器、评分器和动作判断器均不会启动。",
                flush=True,
            )
            operator_result = await adapter.run_operator_session(
                instruction,
                bridge,
                EpisodeBudget(max_duration_seconds=args.role_timeout),
            )
            operator_confirmed_complete = bool(
                operator_result.metadata.get("operator_confirmed_complete")
            )
            reported_status = (
                "complete" if operator_confirmed_complete else
                "incomplete" if operator_result.status == "done" else
                operator_result.status
            )
            score_result = (
                evaluate_loaded_task_quietly(env)
                if not args.skip_evaluation and operator_confirmed_complete
                else {"status": "skipped", "reason": "操作员未确认完成或跳过官方评分"}
            )
            result = {
                "schema_version": 1,
                "variant": "operator_guided_gui_only",
                "mode": "operator_executor_direct_loop",
                "status": reported_status,
                "task_id": args.task_id,
                "task": instruction,
                "completion_authority": "human_operator",
                "roles_started": ["gui_executor"],
                "other_roles_started": [],
                "operator_result": {
                    "error": operator_result.error,
                    "actions_log": operator_result.actions_log,
                    "metadata": operator_result.metadata,
                },
                "score": score_result,
                "checkpoint_action_fallback": args.operator_guidance_checkpoint_interval,
                "checkpoint_time_fallback_seconds": args.operator_guidance_checkpoint_time_seconds,
                "run_id": args.run_id,
            }
            result_path = run_output_dir / "result.json"
            result_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"【人工指导会话结束】状态={reported_status} "
                f"动作数={operator_result.metadata.get('action_count', 0)} "
                f"官方评分状态={score_result.get('status', 'unknown')} 结果={result_path}",
                flush=True,
            )
            return 0 if operator_confirmed_complete else 1

        for role in ("manager", "gui_executor", "gui_auditor"):
            if args.manual_all:
                if role == "gui_executor":
                    adapters[role] = ManualGUIExecutorAdapter(workspace=run_layout["workspace"])
                else:
                    adapters[role] = ManualPromptRelayAdapter(
                        workspace=run_layout["workspace"],
                        role=role,
                    )
                continue
            if args.codex_relay:
                if role == "gui_executor":
                    adapters[role] = ManualGUIExecutorAdapter(
                        workspace=run_layout["workspace"],
                        backend=codex_backend,
                        max_steps=args.agent_steps,
                        executor_session_actions=args.executor_session_actions,
                        enable_action_batches=(
                            args.executor_action_mode == "batch" or args.operator_guidance_executor
                        ),
                        max_batch_actions=None,
                        disable_action_loop_timeout=args.disable_action_loop_timeout,
                        operator_guidance=args.operator_guidance_executor,
                        action_checkpoint_interval=(
                            args.operator_guidance_checkpoint_interval
                            if args.operator_guidance_executor else 0
                        ),
                        action_checkpoint_callback=action_checkpoint_callback,
                        three_role_mode=args.replay_mode == "three_role",
                    )
                else:
                    adapters[role] = ManualPromptRelayAdapter(
                        workspace=run_layout["workspace"],
                        role=role,
                        backend=codex_backend,
                    )
                continue
            if role == "gui_executor" and args.manual_executor:
                adapters[role] = ManualGUIExecutorAdapter(workspace=run_layout["workspace"])
                continue
            adapter_type = GUIOnlyManagerAdapter if role == "manager" else IsolatedDeepSeekGUIAdapter
            adapters[role] = adapter_type(workspace=run_layout["workspace"], prompt_dir=run_layout["tmp"] / "prompts", dsh_home=run_layout["dsh_home"], dsh_binary=Path(args.dsh_binary), gui_patch=gui_patch, model_patch=model_patch, model=model, vm_url=f"http://{env.vm_ip}:{env.server_port}", osworld_workspace=run_layout["workspace"], role=role, max_steps=args.agent_steps)
        if args.manual_all:
            adapters["final_response"] = ManualPromptRelayAdapter(workspace=run_layout["workspace"], role="final_response")
        elif args.codex_relay and args.replay_mode != "three_role":
            adapters["final_response"] = ManualPromptRelayAdapter(workspace=run_layout["workspace"], role="final_response", backend=codex_backend)
        if args.codex_relay and args.replay_mode != "three_role":
            adapters["subtask_scorer"] = ManualPromptRelayAdapter(
                workspace=run_layout["workspace"],
                role="subtask_scorer",
                backend=codex_backend,
            )
        config = HarnessConfig(
            max_total_episodes=args.max_rounds,
            workspace_path=str(run_layout["workspace"]),
            harness_dir=str(root / "harness"),
            log_dir=str(run_output_dir / "lh_harness"),
            prompt_language=args.prompt_language,
            prompt_context_mode=args.prompt_context_mode,
            manager_feedback_mode=args.manager_feedback_mode,
            route_policy="gui_only",
            manager_planning_context=manager_planning_context,
            manager_budget=EpisodeBudget(max_duration_seconds=args.role_timeout),
            gui_executor_budget=EpisodeBudget(max_duration_seconds=args.role_timeout),
            auditor_budget=EpisodeBudget(max_duration_seconds=args.role_timeout),
        )
        task_supervisor = TaskRunSupervisor(
            output_dir=run_output_dir,
            workspace_dir=run_layout["workspace"],
            task_id=args.task_id,
            task_instruction=instruction,
            codex_backend=codex_backend,
            codex_timeout_seconds=args.role_timeout,
            evolution_dir=root / "skill_evolution",
            score_expectation_profile=score_profile,
            initial_score_snapshot=initial_score_snapshot,
            manager_feedback_mode=args.manager_feedback_mode,
        )
        if branch_manifest is not None:
            # Re-evaluate the checkpoint's last finished round with the current
            # supervisor before asking Manager for the next round. This lets a
            # code fix repair stale semantic-part state from an older run.
            checkpoint_record = branch_manifest.get("framework", {}).get("round_record")
            if isinstance(checkpoint_record, dict):
                checkpoint_dir = (
                    (Path(args.resume_source_root).resolve() if args.resume_source_root else root)
                    / "runs" / args.resume_from_run_id / "round_checkpoints"
                    / f"round_{int(args.resume_round):03d}"
                )
                checkpoint_screenshot = checkpoint_dir / "desktop.png"
                evidence_paths = {
                    "executor_final_screenshot": str(checkpoint_screenshot),
                    "auditor_final_screenshot": str(checkpoint_screenshot),
                }
                recovery_decision = await task_supervisor.on_round({
                    "round_index": int(args.resume_round),
                    "task": instruction,
                    "round_record": checkpoint_record,
                    "evidence_paths": evidence_paths,
                })
                # A checkpoint recovery is itself a completed supervision pass.
                # If it diagnoses an Executor-side problem, seed the same direct
                # retry handoff used after a live round so the next round does not
                # ask Manager to reinterpret the already-reviewed correction.
                if (
                    str(recovery_decision.get("retry_route") or "") == "retry_executor"
                    and str(recovery_decision.get("decision") or "").lower() != "stop"
                    and recovery_decision.get("direct_retry_eligible") is True
                ):
                    role_dir = Path(config.log_dir) / "role_orchestration"
                    role_dir.mkdir(parents=True, exist_ok=True)
                    direct_retry = {
                        "route": "retry_executor",
                        "direct_retry_eligible": True,
                        "manager_plan_valid": True,
                        "current_step_id": (recovery_decision.get("codex_review") or {}).get("audit_adjudication", {}).get("step_id"),
                        "current_step_status": (recovery_decision.get("codex_review") or {}).get("audit_adjudication", {}).get("target_status"),
                        "source_round": int(args.resume_round),
                        "feedback": str(recovery_decision.get("retry_feedback") or ""),
                        "plan_text": str(checkpoint_record.get("plan_text") or ""),
                        "next_step": str(checkpoint_record.get("next_step") or "gui"),
                        "task_state": str(checkpoint_record.get("task_state") or ""),
                        "task_contract": str(checkpoint_record.get("task_contract") or ""),
                        "related_report_refs": list(checkpoint_record.get("related_report_refs") or []),
                        "executor_output": str(checkpoint_record.get("executor_output") or ""),
                        "executor_final_screenshot_path": str(checkpoint_screenshot),
                    }
                    retry_path = role_dir / "pending_direct_retry.json"
                    temporary_retry_path = retry_path.with_suffix(".json.tmp")
                    temporary_retry_path.write_text(
                        json.dumps(direct_retry, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    temporary_retry_path.replace(retry_path)
                    print(
                        "【续跑纠错直达】监督器判定为执行问题；下一轮跳过 Manager，"
                        "把纠正意见直接交给 Executor。",
                        flush=True,
                    )
                completed_parts = (
                    recovery_decision.get("evidence", {}).get("predicted_parts_completed", [])
                    if isinstance(recovery_decision, dict)
                    and isinstance(recovery_decision.get("evidence"), dict)
                    else []
                )
                print(
                    f"【续跑前监督复核】来源第 {args.resume_round} 轮；"
                    f"监督器确认整体完成预测项：{completed_parts or '无'}；"
                    f"下一轮从第 {int(args.resume_round) + 1} 轮开始。",
                    flush=True,
                )
        # 这里是传给官方三个角色的共享任务文本。不能把 Manager 的输出协议
        # 拼进来，否则 Executor 也会把它当成自己的输出格式，而不去调用 GUI。
        # 角色分工、合同格式和审计门控由官方 LongHorizon-Harness 提示负责。
        task_prompt = (
            instruction
            + "\n\n本次运行只提供图形界面能力，不提供命令行执行能力；需要改变真实桌面状态时必须通过图形界面。"
            "长任务应按官方管理—执行—审计循环逐轮推进，每轮只处理一个边界清楚、可独立验收的最小目标。"
            "当前目标未被独立审计确认前，不得把执行者自述、动作数量或截图变化当作完成证据；失败时保留缺口并从未完成目标继续。"
            "每轮 Manager 计划会在派发给 Executor 前由任务监督器独立核验；计划必须与原始任务和当前语义游标一致，未通过核验的计划不会执行。"
        )
        task_prompt += "\n\n" + COVERAGE_AUDIT_MANAGER_POLICY
        if args.manager_progress_first:
            task_prompt += "\n\n" + PROGRESS_FIRST_MANAGER_POLICY
        def supervised_progress(event: str, payload: dict[str, object]) -> None:
            task_supervisor.record_runtime_event(event, payload)
            _print_harness_progress(event, payload)

        async def persist_round_checkpoint(
            round_index: int,
            round_record: object,
            reasons: list[str],
            *,
            source: str,
        ) -> None:
            policy_path = run_output_dir / "checkpoint_policy.jsonl"
            policy_path.parent.mkdir(parents=True, exist_ok=True)
            policy_event = {
                "round_index": round_index,
                "source": source,
                "action": "save" if reasons else "skip",
                "reasons": reasons,
                "event_at": datetime.now().astimezone().isoformat(),
            }
            if not reasons:
                with policy_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(policy_event, ensure_ascii=False) + "\n")
                    stream.flush()
                print(f"【轮末检查点跳过】第 {round_index} 轮：普通轮，未命中周期或关键事件。", flush=True)
                return
            with policy_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({**policy_event, "phase": "save_started"}, ensure_ascii=False) + "\n")
                stream.flush()
            checkpoint_started = asyncio.get_running_loop().time()
            try:
                await asyncio.to_thread(
                    save_round_checkpoint,
                    run_dir=run_output_dir,
                    workspace=run_layout["workspace"],
                    round_index=round_index,
                    task_id=args.task_id,
                    run_id=args.run_id,
                    provider=env.provider,
                    path_to_vm=env.path_to_vm,
                    round_record=round_record,
                    desktop_state={
                        "action_history": list(env.action_history),
                        "traj_no": int(env._traj_no),
                        "step_no": int(env._step_no),
                    },
                    screenshot_capture=env.controller.get_screenshot,
                    checkpoint_reasons=reasons,
                )
                with policy_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        **policy_event,
                        "phase": "save_completed",
                        "event_at": datetime.now().astimezone().isoformat(),
                        "elapsed_seconds": round(asyncio.get_running_loop().time() - checkpoint_started, 3),
                    }, ensure_ascii=False) + "\n")
                    stream.flush()
                print(
                    f"【轮末检查点】第 {round_index} 轮桌面、Harness 状态和截图已保存；"
                    f"触发原因：{', '.join(reasons)}；恢复后从第 {round_index + 1} 轮继续。",
                    flush=True,
                )
            except Exception as exc:  # checkpoint failure must be explicit, not mistaken for success
                failure = {
                    "status": "failed",
                    "round_index": round_index,
                    "error": f"{type(exc).__name__}: {exc}",
                    "failed_at": datetime.now().astimezone().isoformat(),
                    "elapsed_seconds": round(asyncio.get_running_loop().time() - checkpoint_started, 3),
                }
                checkpoint_dir = run_output_dir / "round_checkpoints" / f"round_{round_index:03d}"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                (checkpoint_dir / "checkpoint_error.json").write_text(
                    json.dumps(failure, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                with policy_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        **policy_event,
                        "action": "failed",
                        "phase": "save_failed",
                        "event_at": failure["failed_at"],
                        "elapsed_seconds": failure["elapsed_seconds"],
                        "error": failure["error"],
                    }, ensure_ascii=False) + "\n")
                    stream.flush()
                print(f"【轮末检查点失败】第 {round_index} 轮：{failure['error']}", flush=True)

        save_round_vm_checkpoints = (
            args.round_vm_checkpoints and not args.disable_round_vm_checkpoint_saves
        )

        async def checkpointed_supervisor(context: dict[str, object]) -> dict[str, object]:
            decision = await task_supervisor.on_round(context)
            if not save_round_vm_checkpoints:
                return decision
            round_index = int(context.get("round_index") or 0)
            reasons = round_checkpoint_reasons(
                round_index=round_index,
                max_rounds=args.max_rounds,
                interval=args.round_checkpoint_interval,
                round_record=context.get("round_record"),
                supervision=decision,
                score_expectation_profile=task_supervisor.score_expectation_profile,
            )
            await persist_round_checkpoint(
                round_index, context.get("round_record"), reasons, source="supervisor"
            )
            return decision

        async def checkpoint_runtime_failure(context: dict[str, object]) -> None:
            if not save_round_vm_checkpoints:
                return
            round_index = int(context.get("round_index") or 0)
            phase = str(context.get("failure_phase") or "runtime")
            await persist_round_checkpoint(
                round_index,
                context.get("round_record"),
                ["runtime_failure", f"runtime_{phase}"],
                source="runtime_failure",
            )

        async def score_gated_application_save(
            save_env, round_index: int, plan_text: str, subtask_score: dict[str, object]
        ) -> None:
            record = await save_application_state_if_eligible(
                env=save_env,
                round_index=round_index,
                plan_text=plan_text,
                subtask_score=subtask_score,
                score_expectation_profile=task_supervisor.score_expectation_profile,
                workspace=run_layout["workspace"],
                enabled=args.round_save_checkpoint,
            )
            if record["decision"] == "save":
                print(
                    f"【得分目标保存】第 {round_index} 轮子任务审核通过，已尝试 Ctrl+S；"
                    "是否真正写入仍以桌面状态和官方评分为准。",
                    flush=True,
                )
            else:
                print(
                    f"【跳过应用保存】第 {round_index} 轮：本轮不是已完成的预测得分目标 "
                    f"（{record['reason']}）。",
                    flush=True,
                )

        progress_task = asyncio.create_task(
            _stream_action_progress(run_output_dir, event_sink=task_supervisor.record_action_event)
        )
        try:
            if args.resume_round is not None:
                config.max_total_episodes = max(1, args.max_rounds - args.resume_round)
            result = await run_longhorizon(
                task=task_prompt,
                env=bridge,
                config=config,
                manager_agent=adapters["manager"],
                gui_executor_agent=adapters["gui_executor"],
                cli_executor_agent=UnsupportedRouteAdapter(),
                gui_auditor_agent=adapters["gui_auditor"],
                cli_auditor_agent=UnsupportedRouteAdapter(),
                auditor_agent=adapters["gui_auditor"],
                subtask_scorer_agent=adapters.get("subtask_scorer"),
                subtask_score_hook=score_gated_application_save,
                subtask_evaluator=evaluate_loaded_task_quietly,
                supervisor_hook=checkpointed_supervisor,
                round_failure_checkpoint_hook=checkpoint_runtime_failure,
                manager_context_provider=task_supervisor.manager_gate_context,
                manager_plan_guard=task_supervisor.validate_manager_plan,
                final_response_agent=adapters.get("final_response"),
                resume=(args.resume or branch_manifest is not None),
                progress=supervised_progress,
            )
        finally:
            progress_task.cancel()
            with suppress(asyncio.CancelledError):
                await progress_task
        if save_round_vm_checkpoints:
            finished_rounds = result.get("rounds") if isinstance(result, dict) else None
            last_round = finished_rounds[-1] if isinstance(finished_rounds, list) and finished_rounds else None
            last_round = last_round if isinstance(last_round, dict) else {}
            last_round_index = int(last_round.get("round_index") or 0)
            if last_round_index > 0:
                manifest_path = (
                    run_output_dir / "round_checkpoints" / f"round_{last_round_index:03d}" / "checkpoint.json"
                )
                existing_complete = False
                try:
                    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                    existing_complete = (
                        existing.get("status") == "complete"
                        and existing.get("run_id") == args.run_id
                        and int(existing.get("round_index") or 0) == last_round_index
                    )
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    existing_complete = False
                if existing_complete:
                    print(f"【任务结束快照】最后一轮 {last_round_index} 已有有效检查点。", flush=True)
                else:
                    await persist_round_checkpoint(
                        last_round_index,
                        last_round,
                        ["run_finished"],
                        source="run_finished",
                    )
        score_result = {"status": "skipped", "reason": "未请求评分"} if args.skip_evaluation else evaluate_loaded_task_quietly(env)
        result["score"] = score_result
        result_path = run_output_dir / "result.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        artifact_report = capture_requested_artifact(env, run_output_dir, args.artifact_path)
        role_counts: dict[str, int] = {}
        role_durations_ms: dict[str, list[int]] = {}
        for metadata_path in sorted((run_output_dir / "lh_harness").rglob("metadata.json")):
            episode = json.loads(metadata_path.read_text(encoding="utf-8"))
            role = str(episode.get("role") or metadata_path.parent.parent.name)
            if args.replay_mode == "three_role":
                role = {"gui_executor": "executor", "gui_auditor": "supervisor"}.get(role, role)
            role_counts[role] = role_counts.get(role, 0) + 1
            duration = episode.get("duration_ms")
            if isinstance(duration, int):
                role_durations_ms.setdefault(role, []).append(duration)
        metrics = {
            "schema_version": 2,
            "run_id": args.run_id,
            "implementation": "official LongHorizon-Harness roles + generic OSWorld adapter",
            "replay_mode": args.replay_mode,
            "logical_model_roles": ["manager", "executor", "supervisor"] if args.replay_mode == "three_role" else None,
            "runtime_components": {
                "manager": "official LongHorizon Manager + generic semantic-contract prompt",
                "executor": "official GUI Executor + manager-issued task contract + configurable single/batch action loop",
                "action_semantic_verifier": "disabled in three_role mode; enabled only in gui_executor process otherwise",
                "auditor": "official read-only LongHorizon Auditor",
                "subtask_scorer": "read-only per-subtask acceptance scorer after Auditor",
                "blind_score_expectation": "task-text-only Manager forecast; Manager-only prompt context; no evaluator or score values included",
                "score_progress_reflection": "expected-part/phase association; no-progress trigger; up to 10 supervisor reviews; only a boolean progress signal is exposed",
                "coverage_audit": "generic whole-scope visual candidate ledger; no evaluator/GT input",
                "task_run_supervisor": "cross-role per-round evidence index, configurable Manager feedback mode, repeated role-specific correction and re-evaluation within the configured round budget; no stop threshold based on repeated subtask failures",
                "task_specific_rules": False,
            },
            "task_id": args.task_id,
            "prompt_context_mode": args.prompt_context_mode,
            "manager_feedback_mode": args.manager_feedback_mode,
            "codex_relay": args.codex_relay,
            "agent_steps_per_episode": args.agent_steps,
            "executor_action_mode": "batch" if args.operator_guidance_executor else args.executor_action_mode,
            "executor_batch_size": None if (args.executor_action_mode == "batch" or args.operator_guidance_executor) else 1,
            "executor_session_actions": args.executor_session_actions,
            "max_rounds": args.max_rounds,
            "round_vm_checkpoints": args.round_vm_checkpoints,
            "round_vm_checkpoint_saves": save_round_vm_checkpoints,
            "round_checkpoint_interval": args.round_checkpoint_interval,
            "resume_parent": {
                "run_id": args.resume_from_run_id,
                "source_root": str(Path(args.resume_source_root).resolve()) if args.resume_source_root else str(root),
                "round": args.resume_round,
                "qemu_snapshot": snapshot_name(args.resume_round) if args.resume_round else None,
                "vm_state_shared": bool(args.resume_share_vm_state),
            } if branch_manifest is not None else None,
            "role_episode_calls": role_counts,
            "total_role_episode_calls": sum(role_counts.values()),
            "provider_api_requests": None,
            "role_durations_ms": role_durations_ms,
            "token_usage": {"status": "官方 DSH 日志未提供可核验 usage，未估算"},
            "completion": {"status": result.get("status"), "completion_satisfied": result.get("completion_satisfied"), "rounds_run": result.get("rounds_run"), "abort_reason": result.get("abort_reason")},
            "subtask": {**summarize_subtasks(result), "last_audit_complete": audit_is_complete(result), "locked_only_after_audit": True},
            "failure_taxonomy": {"observed_events": observed_failure_events(result), "recovery_success_rate": recovery_success_rate(result)},
            "artifacts": {"result": str(result_path), "harness_report": str(run_output_dir / "lh_harness" / "report.json"), "artifact_verification": str(run_output_dir / "artifact_verification.json"), "score_expectation": str(score_profile_path), "checkpoint_policy": str(run_output_dir / "checkpoint_policy.jsonl"), "supervision": str(run_output_dir / "supervision"), "skill_evolution_cases": str(root / "skill_evolution" / "failure_cases.jsonl"), "coverage_contract": str(run_layout["workspace"] / "coverage_contract.json"), "coverage_ledger": str(run_layout["workspace"] / "coverage_ledger.json"), "reading_progress": str(run_layout["workspace"] / "reading_progress.json")},
            "artifact_verification": artifact_report,
            "score": score_result,
        }
        (run_output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "finished", "result": str(result_path)}, ensure_ascii=False))
        return 0
    finally:
        if codex_backend is not None:
            await codex_backend.close()
        await bridge.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", default="049")
    parser.add_argument(
        "--eval-version",
        choices=("v1", "v2"),
        default="v2",
        help="任务格式；v1 从 domain/UUID JSON 任务加载，v2 从 Python task class 加载",
    )
    parser.add_argument(
        "--task-root",
        default=str(REPO_ROOT / "evaluation_examples"),
        help="evaluation_examples 根目录；v1 时可指向 OSWorld-V1/evaluation_examples",
    )
    parser.add_argument(
        "--task-domain",
        default="",
        help="v1 任务所在分类目录，例如 libreoffice_writer、chrome 或 os",
    )
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument(
        "--run-id",
        default=f"task049_codex_relay_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        help="运行标识；默认自动生成唯一时间戳标识",
    )
    parser.add_argument("--model", default="deepseek-v4-flash-vision-exp")
    parser.add_argument(
        "--replay-mode",
        choices=("full", "three_role"),
        default="full",
        help="full 保持现有多角色闭环；three_role 仅使用 Manager、Executor、Supervisor 三种逻辑角色，并关闭单动作验证/建议模型调用",
    )
    parser.add_argument("--dsh-binary", default=str(ISOLATED_DSH_ROOT / "apps/cli/lib/bin.js"))
    parser.add_argument("--skip-evaluation", action="store_true", help="仅调试运行链，不调用当前任务官方评分器")
    parser.add_argument("--vm-path", default=DEFAULT_VM_PATH)
    parser.add_argument("--vm-dir", default=DEFAULT_VM_DIR)
    parser.add_argument("--assets-dir", default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--artifact-path", default="")
    parser.add_argument(
        "--skill-library",
        default=str(REPO_ROOT / "experiments/longhorizon_osworld/default_skill_library.json"),
        help="本次运行开始时加载的通用技能库（默认使用仓库内的默认库）",
    )
    parser.add_argument("--prompt-language", default="zh")
    parser.add_argument(
        "--prompt-context-mode",
        choices=("full", "compact"),
        default="full",
        help="角色上下文模式；full 保持原行为，compact 压缩历史审计上下文",
    )
    parser.add_argument(
        "--manager-feedback-mode",
        choices=("dual", "supervisor_only"),
        default="dual",
        help="Manager 接收双汇报（Auditor+监督器，默认）或仅接收监督器汇总；可逐次运行比较",
    )
    parser.add_argument("--max-rounds", type=int, default=16)
    parser.add_argument("--role-timeout", type=int, default=400)
    parser.add_argument(
        "--disable-action-loop-timeout",
        action="store_true",
        help="关闭 Codex Executor 单个子任务内的请求超时；只对 Executor、动作判断器和实时监督闭环生效，可能无限等待",
    )
    parser.add_argument("--agent-steps", type=int, default=60)
    parser.add_argument(
        "--executor-action-mode",
        choices=("single", "batch"),
        default="single",
        help="GUI Executor 动作模式；single 每次请求一个动作，batch 可一次请求并连续执行一小串动作",
    )
    parser.add_argument(
        "--executor-batch-size",
        type=int,
        default=None,
        help="兼容旧命令的废弃参数；batch 不设固定批次上限，动作数由模型根据任务选择",
    )
    parser.add_argument(
        "--executor-session-actions",
        type=int,
        default=8,
        help="Codex Executor 每完成多少个动作主动轮换会话；默认 8",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--resume-from-run-id",
        default="",
        help="从一个已经保存 QEMU 轮末快照的旧运行创建独立续跑分支",
    )
    parser.add_argument(
        "--resume-source-root",
        default="",
        help="源运行所在的根目录；留空时与 --root 相同，可从旧目录读快照并在 --root 下创建新运行",
    )
    parser.add_argument(
        "--resume-round",
        type=int,
        default=None,
        help="选择源运行的轮末检查点；恢复后从下一轮继续",
    )
    parser.add_argument(
        "--resume-share-vm-state",
        action="store_true",
        help="续跑时直接共享源运行的 VM 状态目录，避免复制 qcow2；恢复后的 QEMU 会继续修改源盘",
    )
    parser.add_argument(
        "--round-vm-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="按周期和关键事件保存真实 QEMU 桌面快照（默认关闭；需要时显式传 --round-vm-checkpoints）",
    )
    parser.add_argument(
        "--disable-round-vm-checkpoint-saves",
        action="store_true",
        help="续跑时仍从已有轮次快照恢复，但不保存新的 QEMU/Harness 轮次快照",
    )
    parser.add_argument(
        "--round-checkpoint-interval",
        type=int,
        default=2,
        help="每隔 N 轮做一次周期快照；从第 1 轮开始计数，默认 2（第 1、3、5…轮）",
    )
    parser.add_argument(
        "--manual-executor",
        action="store_true",
        help="暂停 GUI Executor，等待 workspace/manual_relay/*/response.json 的人工动作",
    )
    parser.add_argument(
        "--operator-guidance-executor",
        action="store_true",
        help="纯人工直控：操作员看图并给任务/动作指导，Codex Executor 只执行 GUI 动作；跳过其他角色",
    )
    parser.add_argument(
        "--operator-guidance-max-actions",
        type=int,
        default=1000,
        help="纯人工指导会话最多执行的 GUI 动作数，默认 1000",
    )
    parser.add_argument(
        "--operator-guidance-checkpoint-interval",
        type=int,
        default=40,
        help="人工指导模式的动作数兜底：至少执行 N 个 GUI 动作后允许保存；默认 40，设为 0 关闭此兜底",
    )
    parser.add_argument(
        "--operator-guidance-checkpoint-time-seconds",
        type=int,
        default=900,
        help="人工指导模式的时间兜底：距上次成功快照达到 N 秒后，在下一批动作后保存；默认 900 秒，设为 0 关闭",
    )
    parser.add_argument(
        "--manual-all",
        action="store_true",
        help="Manager/GUI Executor/GUI Auditor/Final 全部改为人工中转，原 DeepSeek 模式不变",
    )
    parser.add_argument(
        "--codex-relay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="使用常驻 Codex app-server Relay；默认开启，可用 --no-codex-relay 关闭",
    )
    parser.add_argument(
        "--codex-model",
        default="",
        help="常驻 Codex Relay 使用的模型；为空则使用当前 Codex 配置默认模型",
    )
    parser.add_argument(
        "--manager-progress-first",
        action="store_true",
        help="注入通用快速推进策略，减少重复观察轮次并为修改/保存预留预算",
    )
    parser.add_argument(
        "--round-save-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="在预测得分目标通过子任务审核后尝试应用内保存（默认开启）",
    )
    args = parser.parse_args()
    if args.executor_action_mode == "batch" and (not args.codex_relay or args.manual_all or args.manual_executor):
        parser.error("batch 模式仅支持 Codex Relay GUI Executor，不能与人工中转或 --no-codex-relay 同用")
    if args.operator_guidance_executor and (not args.codex_relay or args.manual_all or args.manual_executor):
        parser.error("人工语言指导模式需要 Codex Relay，且不能与 --manual-all 或 --manual-executor 同时使用")
    if args.operator_guidance_checkpoint_interval < 0:
        parser.error("--operator-guidance-checkpoint-interval 不能小于 0")
    if args.operator_guidance_checkpoint_time_seconds < 0:
        parser.error("--operator-guidance-checkpoint-time-seconds 不能小于 0")
    if args.operator_guidance_max_actions < 1:
        parser.error("--operator-guidance-max-actions 必须大于 0")
    return args


if __name__ == "__main__":
    # 不让 SIGTERM 直接杀死 Python，从而跳过 main() 的 finally。
    # 通过 KeyboardInterrupt 让 asyncio 正常展开，最终进入 bridge.close()
    # 并停止本次启动的 Docker OSWorld 容器。
    def _request_shutdown(_signum, _frame):
        raise KeyboardInterrupt("收到终止信号，开始清理 OSWorld 环境")

    signal.signal(signal.SIGTERM, _request_shutdown)
    signal.signal(signal.SIGINT, _request_shutdown)
    try:
        raise SystemExit(asyncio.run(main(parse_args())))
    except KeyboardInterrupt as exc:
        print(f"\n{exc}", file=sys.stderr, flush=True)
        raise SystemExit(130)
