from __future__ import annotations

import os
import shlex
import sys
import asyncio
import json
import urllib.request
import re
from pathlib import Path

from lh_harness.adapters.cli_agent import CommandAgentAdapter
from lh_harness.agent_logs import visible_output
from lh_harness.types import DEFAULT_DEEPSEEK_HARNESS_MODEL
from lh_harness.role_prompts import (
    MANAGER_NEXT_GUI,
    parse_role_manager_next_step,
)

try:
    from .third_party_skill_adapter import retrieve_mmskills
    from .coverage_audit import CoverageScanner, invalidate_ledger_file, load_json, record_report, save_json
    from .semantic_progress import (
        SemanticProgressLedger,
        reconcile_manager_step,
    )
except ImportError:  # 允许直接以脚本方式启动
    from third_party_skill_adapter import retrieve_mmskills
    from coverage_audit import CoverageScanner, invalidate_ledger_file, load_json, record_report, save_json
    from semantic_progress import (
        SemanticProgressLedger,
        reconcile_manager_step,
    )


def _action_evidence_line_count(workspace: Path | None) -> int:
    """Return the append-log cursor already present before this run's rounds."""
    if workspace is None:
        return 0
    path = workspace / "action_evidence" / "events.jsonl"
    if not path.exists():
        return 0
    try:
        return len(path.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return 0
    return 0


def _semantic_route_from_manager_prompt(prompt: str) -> list[dict[str, str]]:
    """Extract a generic Manager semantic route without knowing any task fields.

    The Manager is asked to emit these markers, but the fallback keeps older
    LongHorizon contracts runnable: an unstructured contract becomes one
    semantic step instead of exposing a fabricated multi-step plan.
    """
    text = str(prompt or "")
    steps: dict[int, dict[str, str]] = {}
    for match in re.finditer(
        r"(?im)^\s*(?:SEMANTIC_STEP_|语义步骤\s*)(\d+)\s*[:=：-]\s*(.+?)\s*$",
        text,
    ):
        index = int(match.group(1))
        value = match.group(2).strip()
        if value:
            steps.setdefault(index, {})["goal"] = value
    for match in re.finditer(
        r"(?im)^\s*(?:SEMANTIC_STEP_|语义步骤\s*)(\d+)_(?:DONE_WHEN|COMPLETION|完成条件)\s*[:=：-]\s*(.+?)\s*$",
        text,
    ):
        index = int(match.group(1))
        value = match.group(2).strip()
        if value:
            steps.setdefault(index, {})["completion_criteria"] = value
    route = []
    for index in sorted(steps):
        item = steps[index]
        if item.get("goal"):
            route.append({
                "step_id": f"S{len(route) + 1}",
                "goal": item["goal"],
                "completion_criteria": item.get("completion_criteria", "由动作级证据和当前步骤目标共同确认"),
            })
    if route:
        return route
    # The Manager's Chinese contract uses a human-readable route block rather
    # than SEMANTIC_STEP_ markers.  Parse only that block so later steps are
    # persisted as ordered semantic steps instead of collapsing the whole
    # contract into one opaque S1 goal.
    route_match = re.search(
        r"(?is)(?:^|\n)\s*步骤路线\s*[:：]\s*(.*?)(?=\n\s*(?:当前执行步骤|相关审计报告|相关已审计状态|边界)\s*[:：]|\Z)",
        text,
    )
    if route_match:
        for match in re.finditer(r"(?m)^\s*(\d+)[.、)]\s*(.+?)\s*$", route_match.group(1)):
            goal = re.sub(r"\s+", " ", match.group(2)).strip()
            if goal:
                route.append({
                    "step_id": f"S{len(route) + 1}",
                    "goal": goal[:1000],
                    "completion_criteria": "由当前步骤的动作证据和独立审计证据确认",
                })
    if route:
        return route
    # Do not invent task-specific steps. Keep the current Manager contract as
    # one opaque semantic goal when it has no structured route yet.
    for pattern in (
        r"(?im)^\s*(?:当前子任务|当前目标|子任务)\s*[:：]\s*(.+?)\s*$",
        r"(?im)^\s*(?:task\s*contract|任务契约)\s*[:：]\s*(.+?)\s*$",
    ):
        match = re.search(pattern, text)
        if match and match.group(1).strip():
            return [{
                "step_id": "S1",
                "goal": match.group(1).strip()[:1000],
                "completion_criteria": "由当前子任务合同和独立审计证据确认",
            }]
    return []


def _hide_future_semantic_steps(prompt: str) -> str:
    """Keep the current semantic step while hiding later route entries."""
    lines: list[str] = []
    for line in str(prompt or "").splitlines():
        match = re.match(r"\s*(?:SEMANTIC_STEP_|语义步骤\s*)(\d+)(?:_DONE_WHEN|_COMPLETION|_完成条件)?\s*[:=：-]", line, re.I)
        if match and int(match.group(1)) > 1:
            lines.append("[宿主已隐藏后续语义步骤；只有当前步骤通过独立验证后才会释放]")
        else:
            lines.append(line)
    return "\n".join(lines)


def _write_semantic_route(path: Path, route: list[dict[str, str]], *, current_index: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"steps": route, "current_index": current_index}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _manager_round_number(prompt: str) -> int:
    for pattern in (
        r"(?im)^\s*当前任务管理轮次\s*[:=：]\s*(\d+)",
        r"(?im)^\s*Round budget:\s*current=(\d+)",
    ):
        match = re.search(pattern, str(prompt or ""))
        if match:
            return int(match.group(1))
    return 0


def _coverage_contract_from_text(text: str) -> dict[str, object]:
    """Extract only the generic coverage contract emitted by Manager."""
    raw = str(text or "")

    def marker(name: str, default: object = "") -> object:
        match = re.search(rf"(?im)^\s*{re.escape(name)}\s*[:=：]\s*(.+?)\s*$", raw)
        return match.group(1).strip() if match else default

    def json_marker(name: str, default: object) -> object:
        value = marker(name, "")
        if not value:
            return default
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return default

    object_types = json_marker("COVERAGE_OBJECT_TYPES", [])
    preserve = json_marker("COVERAGE_PRESERVE", [])
    scope_declared = bool(re.search(r"(?im)^\s*COVERAGE_SCOPE_ID\s*[:=：]", raw))
    if not isinstance(object_types, list):
        object_types = []
    if not isinstance(preserve, list):
        preserve = []
    return {
        "scope_id": str(marker("COVERAGE_SCOPE_ID", "current_scope")),
        "object_types": [str(item) for item in object_types if str(item).strip()],
        "completion_criteria": str(marker("COVERAGE_COMPLETION", "")),
        "preserve_constraints": [str(item) for item in preserve if str(item).strip()],
        "scope_declared": scope_declared,
        "source": "manager_visual_contract",
    }


def _coverage_guarded_auditor_output(report: str, decision: dict[str, object]) -> str:
    """Make a non-eligible visual coverage report non-completing to Harness.

    The original report is retained in episode metadata and the ledger. This
    host-owned header only prevents a model's ``complete`` claim from bypassing
    the generic coverage invariant.
    """
    if decision.get("eligible_to_complete") is True:
        return report
    text = str(report or "").strip()
    lines = text.splitlines()
    replaced = False
    for index, line in enumerate(lines[:8]):
        if re.match(r"^\s*(?:状态|status)\s*[:：]\s*(?:complete|完成)\s*$", line, re.I):
            lines[index] = "状态: incomplete"
            replaced = True
            break
    if not replaced:
        lines = ["状态: incomplete", "完整性: suspect", "契约审计: needs_revision", *lines]
    lines.append(
        "COVERAGE_HOST_GATE=INCOMPLETE "
        f"stable={decision.get('candidate_set_stable')} "
        f"all_passed={decision.get('all_passed')} "
        f"unknown={decision.get('has_unknown')} failed={decision.get('has_failed')} "
        f"rescan_required={decision.get('rescan_required')}"
    )
    return "\n".join(lines).strip()


def _retrieve_skill_hints(path: Path, step: dict[str, str]) -> list[dict[str, object]]:
    """Read only semantic skill hints; coordinates are deliberately discarded."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    query = " ".join(str(step.get(key) or "") for key in ("goal", "completion_criteria")).lower()
    query_words = {item for item in re.findall(r"[\w\u4e00-\u9fff]+", query) if len(item) > 1}
    # 通用界面术语扩展；MMSkills 的目录和说明主要使用英文，不绑定具体任务。
    aliases = {
        "幻灯片": {"slide", "impress", "presentation"},
        "演示文稿": {"slide", "impress", "presentation"},
        "布局": {"layout", "structure"},
        "文字框": {"text", "textbox", "content"},
        "弹窗": {"dialog", "popup", "modal"},
        "窗口": {"window", "application", "app"},
        "表格": {"calc", "spreadsheet", "table"},
        "浏览器": {"chrome", "browser"},
    }
    for word, translated in aliases.items():
        if word in query:
            query_words.update(translated)
    scored: list[tuple[float, dict[str, object]]] = []
    for skill in data.get("skills", []):
        if not isinstance(skill, dict):
            continue
        corpus = " ".join(str(skill.get(key) or "") for key in ("skill_name", "semantic_goal"))
        corpus += " " + json.dumps(skill.get("trigger", {}), ensure_ascii=False)
        overlap = len(query_words & {item for item in re.findall(r"[\w\u4e00-\u9fff]+", corpus.lower()) if len(item) > 1})
        success = int(skill.get("success_count") or 0)
        failure = int(skill.get("failure_count") or 0)
        score = overlap + (success / max(1, success + failure)) - (0.25 if failure > success else 0)
        if score > 0:
            # Only semantic fields are exposed to Executor; no historical x/y.
            scored.append((score, {
                "skill_id": skill.get("skill_id"),
                "skill_name": skill.get("skill_name"),
                "version": skill.get("version"),
                "semantic_goal": skill.get("semantic_goal"),
                "preferred_strategy": {key: skill.get("preferred_strategy", {}).get(key) for key in ("action", "target", "purpose", "expected_effect", "local_stage")},
                "failed_strategies": [{"action": item.get("strategy", {}).get("action"), "target": item.get("strategy", {}).get("target"), "purpose": item.get("strategy", {}).get("purpose")} for item in skill.get("failure_strategies", [])[-3:]],
                "success_count": success,
                "failure_count": failure,
            }))
    return [item for _score, item in sorted(scored, key=lambda pair: pair[0], reverse=True)[:3]]


def _retrieve_mmskill_hints(root: Path, step: dict[str, str], limit: int = 2) -> list[dict[str, object]]:
    """读取 MMSkills 的语义和状态卡摘要。

    这里只提供参考信息，不传递固定坐标，也不直接执行技能包中的动作。
    图片先只记录可用文件名，避免把整个技能库的图片一次性塞进上下文。
    """
    # 统一走第三方适配层；下面保留旧读取逻辑只是为了兼容历史补丁，
    # 不改变当前执行器的动作验证和门控。
    return retrieve_mmskills(
        root,
        " ".join(str(step.get(key) or "") for key in ("goal", "completion_criteria")),
        limit=limit,
    )
    query = " ".join(str(step.get(key) or "") for key in ("goal", "completion_criteria")).lower()
    query_words = {item for item in re.findall(r"[\w\u4e00-\u9fff]+", query) if len(item) > 1}
    aliases = {
        "幻灯片": {"slide", "impress", "presentation"},
        "演示文稿": {"slide", "impress", "presentation"},
        "布局": {"layout", "structure"},
        "文字框": {"text", "textbox", "content"},
        "弹窗": {"dialog", "popup", "modal"},
        "窗口": {"window", "application", "app"},
        "表格": {"calc", "spreadsheet", "table"},
        "浏览器": {"chrome", "browser"},
    }
    for word, translated in aliases.items():
        if word in query:
            query_words.update(translated)
    candidates: list[tuple[float, dict[str, object]]] = []
    for skill_file in root.glob("**/SKILL.md"):
        try:
            text = skill_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        heading = skill_file.parent.name.replace("_", " ")
        description = ""
        for line in text.splitlines()[:20]:
            if line.lower().startswith("description:"):
                description = line.split(":", 1)[1].strip().strip("'\"")
                break
        corpus = f"{heading} {description} {text[:4000]}".lower()
        words = {item for item in re.findall(r"[\w\u4e00-\u9fff]+", corpus) if len(item) > 1}
        overlap = len(query_words & words)
        if overlap == 0:
            continue
        state_cards = skill_file.parent / "runtime_state_cards.json"
        compact_cards: list[dict[str, object]] = []
        if state_cards.exists():
            try:
                payload = json.loads(state_cards.read_text(encoding="utf-8"))
                for card in payload.get("states", [])[:6]:
                    compact_cards.append({
                        "state_id": card.get("state_id"),
                        "when_to_use": card.get("when_to_use"),
                        "visible_cues": card.get("visible_cues", [])[:5],
                        "verification_cue": card.get("verification_cue"),
                        "failure_recovery_summary": card.get("failure_recovery_summary"),
                    })
            except (OSError, json.JSONDecodeError):
                pass
        images = sorted(str(item.relative_to(skill_file.parent)) for item in skill_file.parent.glob("Images/*") if item.is_file())
        score = float(overlap) + (0.5 if "impress" in str(skill_file).lower() and any(k in query for k in ("slide", "幻灯片", "演示", "布局")) else 0.0)
        candidates.append((score, {
            "skill_name": heading,
            "skill_path": str(skill_file.relative_to(root)),
            "description": description,
            "guidance": text[:5000],
            "state_cards": compact_cards,
            "available_reference_images": images,
        }))
    return [item for _score, item in sorted(candidates, key=lambda pair: pair[0], reverse=True)[:limit]]


class IsolatedDeepSeekGUIAdapter(CommandAgentAdapter):
    """独立 LongHorizon 实验使用的 DeepSeek GUI 执行器适配层。

    这是连接代码，不是重新实现 LongHorizon 插件。每个角色仍由官方
    Manager 通过官方 AgentAdapter 协议单独调用。
    """

    def __init__(
        self,
        *,
        workspace: Path,
        prompt_dir: Path,
        dsh_home: Path,
        dsh_binary: Path,
        gui_patch: Path,
        model_patch: Path,
        model: str = DEFAULT_DEEPSEEK_HARNESS_MODEL,
        vm_url: str = "",
        osworld_workspace: Path | None = None,
        role: str = "gui_executor",
        max_steps: int = 20,
    ) -> None:
        bridge_runner = Path(__file__).with_name("dsh_bridge_runner.py")
        permission = "workspace-write" if role == "gui_executor" else "read-only"
        env_parts = [
            f"DSH_HOME={shlex.quote(str(dsh_home))}",
            f"DSH_PERMISSION_MODE={permission}",
            "DSH_TELEMETRY_DISABLED=1",
            "ALL_PROXY=",
            "all_proxy=",
            f"OSWORLD_MAX_STEPS={max(1, int(max_steps))}",
            # Stop the child slightly before the official episode deadline so
            # the bridge can flush the partial transcript and let the harness
            # persist a progress handoff instead of receiving a hard kill.
            "OSWORLD_EPISODE_TIMEOUT_SECONDS={timeout}",
            # The isolated DSH copy does not consume OSWORLD_MAX_STEPS itself.
            # The GUI patch mounts DSH's existing pre-step boundary hook so
            # short smoke tests terminate at a real agent-step boundary.
            f"CUADEBUG_SEGMENT_STEPS={max(10, int(max_steps))}",
            # A deliberate step-boundary rejection is an expected short-smoke
            # stop, not a provider failure. The bridge records the original
            # child exit code while normalizing the official result status.
            "OSWORLD_EXPECT_STEP_BOUNDARY=1",
            # The action verifier is installed in the shared GUI patch, but it
            # must only observe the Executor process. Manager and Auditor keep
            # their independent official contexts and do not receive action
            # verdicts as if they had executed the action.
            f"ACTION_SEMANTIC_VERIFIER_ROLE={shlex.quote(role)}",
            f"ACTION_LOOP_EVIDENCE_DIR={shlex.quote(str(workspace / 'action_evidence'))}",
            "ACTION_LOOP_REQUIRE_INTENT=1",
            f"ACTION_SEMANTIC_VERIFIER_EVIDENCE_DIR={shlex.quote(str(workspace / 'action_evidence'))}",
            f"OSWORLD_MCP_WINDOW_STATE_FILE={shlex.quote(str(workspace / 'mcp_window_state.json'))}",
            # Read-only state observation; it never replays the GUI action.
            "OSWORLD_UI_ORACLE_ENABLED=1",
            "OSWORLD_UI_ORACLE_TIMEOUT_MS=1500",
            "OSWORLD_UI_ORACLE_PRECHECK=1",
            f"OSWORLD_SEMANTIC_ROUTE_FILE={shlex.quote(str(workspace / 'semantic_route.json'))}",
        ]
        skill_library_file = os.environ.get("OSWORLD_SKILL_LIBRARY_FILE") or str(workspace / "skill_library.json")
        env_parts.append(f"OSWORLD_SKILL_LIBRARY_FILE={shlex.quote(skill_library_file)}")
        mmskills_dir = os.environ.get("OSWORLD_MMSKILLS_DIR")
        if not mmskills_dir:
            candidate = Path(__file__).resolve().parents[2] / "third_party" / "MMSkills" / "full_skills_library"
            if candidate.exists():
                mmskills_dir = str(candidate)
        if mmskills_dir:
            env_parts.append(f"OSWORLD_MMSKILLS_DIR={shlex.quote(mmskills_dir)}")
        if os.environ.get("OSWORLD_TASK_ID"):
            env_parts.append(f"OSWORLD_TASK_ID={shlex.quote(os.environ['OSWORLD_TASK_ID'])}")
        if vm_url:
            env_parts.append(f"OSWORLD_VM_URL={shlex.quote(vm_url)}")
        if osworld_workspace is not None:
            env_parts.append(f"OSWORLD_WORKSPACE={shlex.quote(str(osworld_workspace))}")
        if os.environ.get("DEEPSEEK_API_KEY"):
            # 角色命令实际由 OSWorld 虚拟机执行，虚拟机不会继承宿主机
            # 的环境变量；必须把宿主机已经设置的密钥安全地带入远端命令。
            # 日志层会通过 redact_secrets 隐去该值，不能只传变量名。
            env_parts.append(f"DEEPSEEK_API_KEY={shlex.quote(os.environ['DEEPSEEK_API_KEY'])}")
        command = (
            " ".join(env_parts)
            + " "
            + shlex.quote(sys.executable)
            + " "
            + shlex.quote(str(bridge_runner))
            + " --binary "
            + shlex.quote(str(dsh_binary))
            + " --prompt {prompt_path}"
            + " --gui-patch "
            + shlex.quote(str(gui_patch))
            + " --model-patch "
            + shlex.quote(str(model_patch))
        )
        super().__init__(
            command_template=command,
            workspace_path=str(workspace),
            prompt_dir=str(prompt_dir),
            visible_output_parser=visible_output,
        )
        self.model = model
        self.role = role
        self.vm_url = vm_url.rstrip("/")
        # Action evidence uses a process-wide monotonically increasing
        # sequence.  Each Auditor receives only the actions produced since
        # the previous Auditor call; earlier rounds are represented by the
        # official LongHorizon ledger and auditor reports.
        # A reused workspace may contain evidence from an older run.  Use the
        # append-log line position, not the action's sequence field: the tool
        # may restart its sequence at 1 in a new process.  Only records
        # appended after this cursor belong to the current run/round stream.
        self._auditor_line_cursor = _action_evidence_line_count(osworld_workspace)
        self._last_auditor_evidence: dict[str, object] | None = None
        self._coverage_contract_path = Path(self.workspace_path) / "coverage_contract.json"
        self._coverage_ledger_path = Path(self.workspace_path) / "coverage_ledger.json"
        self._semantic_progress_path = Path(self.workspace_path) / "semantic_progress.json"

    async def run_episode(
        self,
        prompt: str,
        env,
        budget,
        live_trajectory_path: str | None = None,
    ):
        route_path = Path(self.workspace_path) / "semantic_route.json"
        gate_path = route_path.parent / "semantic_gate.json"
        previous_coverage_contract = load_json(self._coverage_contract_path, {})
        if self.role == "manager":
            # Keep the durable semantic cursor across Manager rounds.  The
            # per-episode action gate remains fresh, but completed/in-flight
            # semantic steps must not be discarded here.
            try:
                gate_path.unlink()
            except FileNotFoundError:
                pass
            # Each Manager contract defines the scope of the current semantic
            # step. Never let a previous scope's PASS release this one.
            for path in (self._coverage_contract_path,):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            progress = SemanticProgressLedger.load(self._semantic_progress_path)
            prompt += (
                "\n\nHarness 持久语义步骤游标（权威进度，不是建议）：\n"
                + progress.manager_context()
                + "\nManager 必须基于该游标规划：未通过监督器独立审核的当前步骤必须继续；只可重规划未完成的后续步骤；"
                "不得重新发布已通过监督器独立审核的步骤。若当前步骤必须替换目标，必须标注 REPLACE_CURRENT_STEP: 原因；"
                "若确需重新打开已完成步骤，必须标注 REOPEN_COMPLETED_STEP: 原因，"
                "否则宿主会阻止该回退计划进入 Executor。请输出‘当前步骤ID: <游标给出的 ID>’；"
                "没有活动步骤时，使用上文给出的下一个可分配 ID。Harness 会校验并持久化此 ID。"
            )
        if self.role == "gui_auditor":
            contract = load_json(self._coverage_contract_path, {})
            if isinstance(contract, dict):
                prompt += CoverageScanner.prompt(contract)
            progress = SemanticProgressLedger.load(self._semantic_progress_path)
            active = progress.active_step()
            if active:
                prompt += (
                    "\n\n本轮待审计的持久语义步骤："
                    f"{active['step_id']} — {active.get('goal', '')}\n"
                    "请只根据本轮动作和截图判断该步骤是否完成；本次审计结果将决定步骤游标是否推进。"
                )
        if self.role == "gui_auditor" and hasattr(env, "read_artifact_evidence"):
            try:
                evidence = await asyncio.to_thread(
                    env.read_artifact_evidence,
                    since_index=self._auditor_line_cursor,
                )
                latest_index = evidence.get("last_log_index")
                if isinstance(latest_index, int):
                    self._auditor_line_cursor = max(self._auditor_line_cursor, latest_index)
                # A retry within the same round may not create new actions;
                # retain the current-round manifest rather than falling back
                # to all historical rounds.
                if evidence.get("evidence_count", 0):
                    self._last_auditor_evidence = evidence
                elif self._last_auditor_evidence is not None:
                    evidence = self._last_auditor_evidence
                prompt += (
                    "\n\n宿主侧只读文件证据（仅供独立审计交叉核验，禁止修改文件）：\n"
                    + json.dumps(evidence, ensure_ascii=False, indent=2)
                    + "\n完整动作证据已保存于 evidence_manifest 指向的 JSON 文件；提示中只列出本轮动作。\n"
                    + "\n请不要只看最终截图。若证据清单中存在动作前后截图，必须按需使用 read_image 检查与当前子任务相关的关键动作；"
                    "将动作级截图证据、最终界面证据和 Executor 自述分别列出。没有截图或无法读取时，明确标记证据缺失，不要把自述当作独立证据。"
                )
            except Exception as exc:  # noqa: BLE001 - preserve unavailable evidence
                prompt += f"\n\n宿主侧只读文件证据不可用：{type(exc).__name__}: {exc}"
        elif self.role == "gui_executor":
            contract = load_json(self._coverage_contract_path, {})
            progress = SemanticProgressLedger.load(self._semantic_progress_path)
            route = []
            active = progress.active_step()
            if active:
                route = [{
                    "step_id": str(active["step_id"]),
                    "goal": str(active.get("goal") or ""),
                    "completion_criteria": "监督器针对当前步骤明确判 PASS、保护约束通过后才能推进游标",
                }]
                prompt += (
                    "\n\nHarness 权威当前语义步骤 ID：" + str(active["step_id"])
                    + "\n当前步骤目标：" + str(active.get("goal") or "")
                    + "\n不要使用 Manager 历史路线中的其他步骤替代它。该 ID 会随本提示传给动作判断器和 Auditor。"
                )
            else:
                route = _semantic_route_from_manager_prompt(prompt)
            prompt = _hide_future_semantic_steps(prompt)
            if route_path is not None:
                route_path.parent.mkdir(parents=True, exist_ok=True)
                _write_semantic_route(route_path, route)
                # A new official Executor episode must not consume an
                # ACHIEVED verdict left by a previous Manager round.
                gate_path = route_path.parent / "semantic_gate.json"
                try:
                    gate_path.unlink()
                except FileNotFoundError:
                    pass
            if route:
                first = route[0]
                skill_hints = _retrieve_skill_hints(Path(self.workspace_path) / "skill_library.json", first)
                prompt += (
                    "\n\n宿主语义步骤门控：当前只允许执行下面这一项，后续步骤不会提供给你。\n"
                    f"当前语义步骤 {first['step_id']}：{first['goal']}\n"
                    f"当前步骤完成条件：{first['completion_criteria']}\n"
                    "只有独立语义验证器确认当前步骤达到完成条件后，宿主才会释放下一步骤。"
                    "动作有效但步骤未完成时继续当前步骤；不得自行跳到后续步骤。"
                )
                if skill_hints:
                    prompt += (
                        "\n\n当前步骤的历史技能参考（只作为建议，不是固定脚本；不得使用其中的坐标，仍需重新做窗口预检查和动作验证）：\n"
                        + json.dumps(skill_hints, ensure_ascii=False, indent=2)
                        + "\n失败策略只用于避免重复，不得原样重试。"
                    )
                mmskills_dir = os.environ.get("OSWORLD_MMSKILLS_DIR")
                if mmskills_dir:
                    mmskill_hints = _retrieve_mmskill_hints(Path(mmskills_dir), first)
                    if mmskill_hints:
                        prompt += (
                            "\n\nMMSkills 视觉技能参考（只读参考，不是固定脚本）：\n"
                            + json.dumps(mmskill_hints, ensure_ascii=False, indent=2)
                            + "\n只能使用其中的状态线索、前置条件和验证方法；不得照搬示例坐标或图片中的位置。"
                            "当前截图与状态卡不一致时，以当前真实截图和动作验证结果为准。"
                        )
            # 在 Executor 第一次提出动作前先读取一次客观窗口状态，
            # 让模型从第一步就知道目标窗口范围，而不是等第一次越界
            # 坐标被宿主拦截后才得到范围。
            if self.vm_url:
                try:
                    command = (
                        "screen=$(xdpyinfo 2>/dev/null | awk '/dimensions:/{print $2; exit}' || true); "
                        "sw=${screen%x*}; sh=${screen#*x}; "
                        "printf 'SCREEN=%s\\n' \"$screen\"; "
                        "wmctrl -lGx 2>/dev/null | while read -r id desk x y w h cls host title; do "
                        "  gx=$(xdotool getwindowgeometry --shell \"$id\" 2>/dev/null || true); "
                        "  eval \"$gx\" 2>/dev/null || true; "
                        "  [ -n \"$X\" ] || { X=$x; Y=$y; WIDTH=$w; HEIGHT=$h; }; "
                        "  x1=$((X*1000/(sw-1))); y1=$((Y*1000/(sh-1))); "
                        "  x2=$(((X+WIDTH)*1000/(sw-1))); y2=$(((Y+HEIGHT)*1000/(sh-1))); "
                        "  printf 'WINDOW_RANGE id=%s class=%s title=%s x1=%s y1=%s x2=%s y2=%s geometry_source=xdotool_getwindowgeometry\\n' \"$id\" \"$cls\" \"$title\" \"$x1\" \"$y1\" \"$x2\" \"$y2\"; "
                        "done"
                    )
                    body = json.dumps({
                        "command": ["bash", "-lc", command],
                        "shell": False,
                        "timeout": 2,
                    }).encode("utf-8")
                    request = urllib.request.Request(
                        f"{self.vm_url}/execute",
                        data=body,
                        headers={"content-type": "application/json"},
                        method="POST",
                    )
                    initial_state = await asyncio.to_thread(
                        lambda: urllib.request.urlopen(request, timeout=4).read().decode("utf-8", "replace")
                    )
                    prompt += (
                        "\n\n首次动作前已读取的 MCP 窗口状态：\n"
                        + initial_state[:12000]
                        + "\n请先从上述窗口列表选择当前目标窗口，并根据当前截图确定窗口内部控件。"
                        "第一次输出 click/double_click 时，target_bbox 必须已经完整落在所选目标窗口的范围内；"
                        "不能先输出一个窗口外框再等待宿主纠正。"
                    )
                except Exception as exc:  # noqa: BLE001 - preserve GUI execution
                    prompt += f"\n\n首次 MCP 窗口读取失败：{type(exc).__name__}: {exc}。请先观察截图，不要猜测窗口外坐标。"
            prompt += (
                "\n\n执行器当前语义步骤协议（通用于所有 GUI 子任务，不改变官方账本或任务契约）："
                "你不是全局任务规划器，不得重新拆解整个任务，也不得执行 Manager 路线中的后续语义步骤。"
                "但 Manager 给出的当前步骤是一个语义目标，不一定能由一个点击完成；你必须先根据当前截图为这个当前步骤生成一条很短、可修改的局部动作路线。"
                "局部路线只服务于当前步骤，例如‘激活并确认目标窗口可操作’可以包含：处理阻塞弹窗、激活窗口、再次确认可操作状态。不要把它扩展为整个任务路线。"
                "在第一次工具调用前，用简短字段说明：LOCAL_PLAN=当前步骤内的短路线、LOCAL_STAGE=当前局部阶段、STAGE_GOAL=本阶段可观察目标。"
                "只允许执行一个点击、双击、输入、按键、滚动、拖动或等待动作；每次动作后必须读取动作验证器返回的动作结果和阶段结果，再决定当前步骤内的下一动作。"
                "执行前确认当前截图仍满足动作前置条件，并把 Manager 的语义目标映射为当前屏幕坐标；不满足时不要猜测坐标，报告动作无法执行。"
                "执行后立即返回实际执行的动作、动作前后界面变化、工具结果，以及是否达到 Manager 给出的预期结果。"
                "动作有效但当前步骤尚未完成时，保持当前步骤并继续局部路线；动作失败、无进展、倒退或不确定时，换当前步骤内的策略，不得原样重复。"
                "当前步骤达到完成标准后立即停止，交给 Manager 进入下一语义步骤；不得自行执行路线中的后续 Manager 步骤。"
                "如果 computer 工具显示动作元数据参数可用，必须在同一次工具调用中填写 Manager 给出的目标、目的和预期结果；"
                "元数据只用于验证和记录，不改变 GUI 动作本身。"
                "当前有可见阻塞窗口时，先判断它是否阻断当前语义步骤；若阻断，允许在当前步骤内处理，若不阻断则不要无关操作。"
                "点击和双击不再由你输出点击坐标。宿主会先提供 MCP_WINDOW_CROP_INPUT 局部窗口图；你必须在这张局部图中识别目标控件本身的四个角，并在 computer 动作中填写 target_bbox=[x1,y1,x2,y2] 与 target_bbox_space=window_crop_normalized_0_1000，四个值是局部图 0-1000 归一化坐标；不要填写 x/y。"
                "target_bbox 必须只包住按钮本身，不能包住整个弹窗、窗口范围或周围空白；如果无法准确框出按钮，返回 UNCERTAIN，不要猜坐标。"
                "宿主会先在局部弹窗图上标记蓝色按钮框，再依据 MCP 返回的窗口几何把局部框映射到完整屏幕，在完整屏幕图上标记同一个蓝框，并用红色十字显示实际点击中心。"
                "不要把聊天窗口中缩放后的截图预览像素直接当作坐标；只使用局部图 0-1000 归一化坐标。"
                "动作前如果收到真实窗口范围，必须先确认目标窗口；窗口范围不是按钮框，不能直接把窗口中心当作点击位置。"
                "没有 target_bbox 和 target_bbox_space=window_crop_normalized_0_1000 的 click/double_click 不得提交。"
                "每个工具调用完成后等待验证反馈；只有当前步骤尚未完成且验证允许继续时，才在同一轮执行当前步骤内的下一个原子动作。"
            )
            if isinstance(contract, dict) and contract:
                prompt += (
                    "\n\n当前语义步骤的通用覆盖合同："
                    + json.dumps(contract, ensure_ascii=False)
                    + "\n每次只修复一个明确失败对象；修复后必须让 Auditor 重新扫描整个覆盖范围，"
                    "不能只报告该对象已修好，也不能自行宣布当前语义步骤完成。"
                )
        result = await super().run_episode(
            prompt,
            env,
            budget,
            live_trajectory_path=live_trajectory_path,
        )
        if self.role == "manager":
            visible = str((result.metadata or {}).get("assistant_visible_output") or "")
            progress = SemanticProgressLedger.load(self._semantic_progress_path)
            if parse_role_manager_next_step(visible) == MANAGER_NEXT_GUI:
                visible, proposal = reconcile_manager_step(
                    progress,
                    visible,
                    round_index=_manager_round_number(prompt),
                )
                if not proposal.get("accepted"):
                    metadata = result.metadata if isinstance(result.metadata, dict) else {}
                    metadata["semantic_progress_gate"] = proposal
                    metadata["assistant_visible_output"] = visible
                    result.metadata = metadata
                else:
                    step = proposal["step"]
                    metadata = result.metadata if isinstance(result.metadata, dict) else {}
                    metadata["semantic_progress_gate"] = proposal
                    metadata["assistant_visible_output"] = visible
                    result.metadata = metadata
                    route = [{
                        "step_id": str(step["step_id"]),
                        "goal": str(step["goal"]),
                        "completion_criteria": "Supervisor independent PASS, integrity clean, and no explicit contract violation",
                    }]
                    _write_semantic_route(
                        route_path,
                        route,
                        # semantic_route.json is the action-loop projection for
                        # this one active step; the global cursor lives in the
                        # durable semantic_progress.json ledger.
                        current_index=0,
                    )
                    progress.save(self._semantic_progress_path)
            contract = _coverage_contract_from_text(visible)
            save_json(self._coverage_contract_path, contract)
            previous_scope = previous_coverage_contract.get("scope_id") if isinstance(previous_coverage_contract, dict) else None
            if previous_scope and contract.get("scope_declared") and contract.get("scope_id") != previous_scope:
                try:
                    self._coverage_ledger_path.unlink()
                except FileNotFoundError:
                    pass
        elif self.role == "gui_executor":
            contract = load_json(self._coverage_contract_path, {})
            if isinstance(contract, dict) and contract:
                invalidate_ledger_file(self._coverage_ledger_path, contract)
        elif self.role == "gui_auditor":
            contract = load_json(self._coverage_contract_path, {})
            visible = str((result.metadata or {}).get("assistant_visible_output") or "")
            if isinstance(contract, dict) and contract:
                decision = record_report(self._coverage_ledger_path, visible, contract)
                metadata = result.metadata if isinstance(result.metadata, dict) else {}
                metadata["coverage_raw_assistant_visible_output"] = visible
                metadata["coverage_decision"] = decision
                metadata["assistant_visible_output"] = _coverage_guarded_auditor_output(visible, decision)
                result.metadata = metadata
                visible = metadata["assistant_visible_output"]
            # Auditor reports are evidence only. The run-level supervisor owns
            # the authoritative semantic cursor verdict and writes it after
            # considering the original goal, actions, screenshots, and report.
            metadata = result.metadata if isinstance(result.metadata, dict) else {}
            metadata["semantic_progress_audit"] = {
                "authority": "task_run_supervisor_pending",
                "cursor_advanced": False,
            }
            result.metadata = metadata
        return result
