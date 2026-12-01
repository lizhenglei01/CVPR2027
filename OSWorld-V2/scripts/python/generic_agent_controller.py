"""Task-agnostic controller hooks for OSWorld agents.

This module is deliberately independent of Task080, spreadsheets, WPS, or a
particular agent implementation.  It provides the small runtime contract that
the Harness plugins previously supplied only through the DeepSeek Harness
event bus:

    persistent task contract/ledger -> semantic stage judge -> agent prompt
    -> action execution -> local evidence -> optional goal-state auditor
    -> failure classification/recovery -> ledger

The controller never executes GUI actions and never declares a task complete.
It only records evidence and adds a short, structured reminder to the next
agent turn.  The feature is opt-in so existing experiments remain unchanged.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any


STAGES = {"ENVIRONMENT_PREP", "SOURCE_READING", "RETURN_TARGET", "LOCATE", "MUTATE", "VERIFY", "RECOVER"}
STATES = {"OBSERVE", "EXECUTE", "RECOVER"}

_GUI_ONLY_FORBIDDEN = (
    r"\bsubprocess\b",
    r"\bos\.system\b",
    r"\bos\.popen\b",
    r"\bcommands?\.\b",
    r"\bxdotool\b",
    r"\bgnome-terminal\b",
    r"\bxterm\b",
    r"\bterminal\b",
    r"\bshell\b",
    r"hotkey\s*\(.*['\"]ctrl['\"].*['\"]alt['\"].*['\"]t['\"]",
)


def _action_text(action: Any) -> str:
    if isinstance(action, str):
        return action
    try:
        return json.dumps(action, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(action)


def _action_kind(action: Any) -> str:
    text = _action_text(action).lower()
    if re.search(r"type|typewrite|write|paste", text):
        return "INPUT"
    if re.search(r"drag|moused?own|moused?up", text):
        return "DIRECT_MANIPULATION"
    if re.search(r"scroll|click|doubleclick|double_click|move|keypress|hotkey|press", text):
        return "NAVIGATION_OR_CONTROL"
    if re.search(r"wait|sleep", text):
        return "WAIT"
    return "OTHER"


class GenericAgentController:
    """Optional controller shared by arbitrary OSWorld agent runners."""

    def __init__(
        self,
        task_instruction: str,
        output_dir: str | Path,
        *,
        judge_client: Any = None,
        judge_model: str = "deepseek-v4-flash-vision-exp",
        judge_every: int = 10,
        judge_max_tokens: int = 512,
        include_screenshot_in_judge: bool = True,
        auditor_enabled: bool = False,
        gui_only: bool = False,
    ):
        self.task_instruction = str(task_instruction)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.output_dir / "generic_controller_ledger.jsonl"
        self.judge_client = judge_client
        self.judge_model = judge_model
        self.judge_every = max(1, int(judge_every))
        self.judge_max_tokens = max(128, int(judge_max_tokens))
        self.include_screenshot_in_judge = bool(include_screenshot_in_judge)
        self.auditor_enabled = bool(auditor_enabled and judge_client is not None)
        self.gui_only = bool(gui_only)
        self.events: list[dict[str, Any]] = []
        self.state: dict[str, Any] = {
            "stage": "ENVIRONMENT_PREP",
            "state": "OBSERVE",
            "confidence": 0.0,
            "instruction_understood": False,
            "source_information_sufficient": False,
            "target_application_ready": False,
            "target_object_located": False,
            "pending_business_goal": "",
            "confirmed_facts": [],
            "information_requirements": [],
            "task_contract": {
                "goals": [],
                "acceptance_criteria": [],
                "subgoals": [],
                "generated": False,
                "plan_source": None,
                "plan_generated": False,
            },
            "completed_subgoals": [],
            "active_subgoal": "",
            "active_subgoal_id": None,
            "folded_action_history": [],
            "folded_ui_state": {
                "last_screenshot_digest": None,
                "last_change_step": None,
                "semantic_summary": "",
            },
            "recent_step_record": [],
            "unresolved_ui_states": [],
            "tool_failure_evidence": False,
            "failure_events": [],
            "recovery_required": False,
            "last_recovery_type": None,
            "recent_new_information": False,
            "recent_business_progress": False,
            "last_action_effect": None,
            "last_pointer_position": None,
            "last_expected_change_status": None,
            "last_expected_change_reason": "",
            "last_action_intent": {
                "purpose": "",
                "subtask": "",
                "expected_change": "",
                "progress": "UNKNOWN",
                "reason": "",
                "provided": False,
            },
            "subtask_completion_requested": False,
            "last_judge_step": 0,
            "input_status": None,
            "pending_input": None,
            "last_audit_status": None,
            "last_audit_reason": "",
            "last_blocked_reason": "",
            "execution_window_remaining": 0,
            "execution_compliance_candidate": False,
            "recovery_repositioned": False,
            "subtask_attempts": {},
        }
        self._last_screenshot_digest: str | None = None
        self._last_action_step = 0

        self._record({"event": "controller_started", "task_instruction": self.task_instruction})

    def _record(self, event: dict[str, Any]) -> None:
        item = {"timestamp": time.time(), **event}
        self.events.append(item)
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")

    @staticmethod
    def _screenshot_digest(screenshot: bytes | None) -> str | None:
        if not screenshot:
            return None
        return hashlib.sha256(screenshot).hexdigest()

    def _state_summary(self) -> str:
        state = self.state
        active_item = next(
            (
                item for item in state["task_contract"]["subgoals"]
                if item.get("subgoal_id") == state.get("active_subgoal_id")
            ),
            None,
        )
        plan_text = "；".join(
            f"{item.get('subgoal_id')}:{item.get('status')}:{item.get('description')}"
            for item in state["task_contract"]["subgoals"]
        ) or "未生成"
        return (
            f"阶段={state['stage']}；判定={state['state']}；置信度={state['confidence']:.2f}；"
            f"资料是否充分={state['source_information_sufficient']}；"
            f"目标应用是否就绪={state['target_application_ready']}；"
            f"目标是否定位={state['target_object_located']}；"
            f"待执行目标={state['pending_business_goal'] or '未建立'}；"
            f"活动子目标={state['active_subgoal'] or '未建立'}；"
            f"当前子任务详情={json.dumps(active_item, ensure_ascii=False) if active_item else '无'}；"
            f"任务清单={plan_text}；"
            f"已完成子目标数={len(state['completed_subgoals'])}；"
            f"工具故障={state['tool_failure_evidence']}；"
            f"需要恢复={state['recovery_required']}；"
            f"执行窗口剩余={state['execution_window_remaining']}；"
            f"上一步动作意图={json.dumps(state['last_action_intent'], ensure_ascii=False)}；"
            f"上一步鼠标位置={json.dumps(state['last_pointer_position'], ensure_ascii=False)}；"
            f"上一步验证={state['last_expected_change_status'] or '未验证'}：{state['last_expected_change_reason'] or '无'}；"
            f"子任务审计请求={state['subtask_completion_requested']}；"
            f"未解决界面状态={','.join(state['unresolved_ui_states']) or '无'}"
        )

    @staticmethod
    def _split_task_plan(plan: str) -> list[str]:
        """Parse a model-proposed plan without imposing task-specific steps."""
        items: list[str] = []
        for raw_item in re.split(r"\s*\|\s*", str(plan or "")):
            item = re.sub(r"^\s*(?:\d+|[一二三四五六七八九十]+)[.、:)：-]?\s*", "", raw_item).strip()
            if item and item not in items:
                items.append(item[:1000])
        return items

    def _activate_next_subtask(self, step: int, reason: str) -> None:
        """Activate the first unfinished item; completed items are immutable."""
        if self.state.get("active_subgoal"):
            return
        for item in self.state["task_contract"]["subgoals"]:
            if item.get("status") in {"pending", "in_progress"}:
                item["status"] = "in_progress"
                item.setdefault("attempts", 0)
                item.setdefault("failure_events", [])
                item.setdefault("activated_step", step)
                self.state["active_subgoal_id"] = item["subgoal_id"]
                self.state["active_subgoal"] = item["description"]
                if not self.state.get("pending_business_goal"):
                    self.state["pending_business_goal"] = item["description"]
                self._record({
                    "event": "subgoal_activated",
                    "step": step,
                    "subgoal_id": item["subgoal_id"],
                    "subgoal": item["description"],
                    "reason": reason,
                })
                return

    def _ingest_task_plan(self, plan: str, step: int) -> None:
        """Store the first complete plan and never let later Judges reorder it."""
        contract = self.state["task_contract"]
        if contract.get("plan_generated"):
            return
        items = self._split_task_plan(plan)
        if not items:
            return
        for index, description in enumerate(items, start=1):
            contract["subgoals"].append({
                "subgoal_id": f"subgoal-{index}",
                "description": description,
                "status": "pending",
                "attempts": 0,
                "failure_events": [],
                "target": "",
                "expected_result": "",
                "verification_evidence": [],
            })
        contract["plan_generated"] = True
        contract["plan_source"] = {"step": step, "type": "semantic_judge"}
        contract["generated"] = True
        self._record({
            "event": "task_plan_created",
            "step": step,
            "subgoals": contract["subgoals"],
            "source": "semantic_judge",
        })
        self._activate_next_subtask(step, "首次生成任务清单")

    def _judge_prompt(self, step: int, recent: list[dict[str, Any]]) -> str:
        return (
            "你是任意桌面任务的阶段判断器，不执行动作，不选择坐标。\n"
            "根据任务说明、长期账本、最近动作和当前截图，只输出一行：\n"
            "PHASE=ENVIRONMENT_PREP|SOURCE_READING|RETURN_TARGET|LOCATE|MUTATE|VERIFY|RECOVER "
            "STATE=OBSERVE|EXECUTE|RECOVER CONFIDENCE=0.00\n"
            "可选第二行输出：SOURCE_SUFFICIENT=TRUE/FALSE；TARGET_READY=TRUE/FALSE；"
            "TARGET_LOCATED=TRUE/FALSE；GOAL=简短目标；SUBGOAL=当前子目标；"
            "FACT=已确认事实；REQUIREMENT=必须确认的信息；ACCEPTANCE=完成标准；"
            "TASK_PLAN=1.子任务一 | 2.子任务二 | 3.子任务三；TARGET=当前目标位置；"
            "EXPECTED_RESULT=当前子任务的预期结果；\n"
            "SUBTASK_STATUS=IN_PROGRESS|COMPLETED|NEEDS_RECOVERY；\n"
            "如果任务契约尚未生成，请从任务说明自动提出完整的通用任务清单、信息要求、"
            "子任务和验收标准；任务清单只生成一次，最多六项，每项不超过二十字；"
            "后续只更新证据和完成状态，不能重排或删除；"
            "不要使用特定任务的固定字段。\n"
            "只有确认下一步应产生业务状态改变时才能 STATE=EXECUTE；工具错误或动作无效才 STATE=RECOVER。\n"
            "不要因为最近几步只是导航就清空长期事实；导航可以是执行前定位。\n\n"
            f"任务说明：{self.task_instruction}\n"
            f"当前步：{step}\n"
            f"长期账本：{self._state_summary()}\n"
            f"最近记录：{json.dumps(recent[-8:], ensure_ascii=False)}\n"
            "长期事实、任务目标和已完成子目标只能追加或由环境证据确认，不能因为最近导航而清空。"
        )

    @staticmethod
    def _parse_judgment(text: str) -> dict[str, Any] | None:
        match = re.search(
            r"PHASE\s*=\s*(ENVIRONMENT_PREP|SOURCE_READING|RETURN_TARGET|LOCATE|MUTATE|VERIFY|RECOVER)"
            r".*?STATE\s*=\s*(OBSERVE|EXECUTE|RECOVER).*?CONFIDENCE\s*=\s*(0(?:\.\d+)?|1(?:\.0+)?)",
            str(text or ""),
            re.IGNORECASE | re.DOTALL,
        )
        if not match:
            return None
        stage = match.group(1).upper()
        state = match.group(2).upper()
        if stage != "MUTATE" and state == "EXECUTE":
            state = "OBSERVE"
        result: dict[str, Any] = {
            "stage": stage,
            "state": state,
            "confidence": float(match.group(3)),
            "raw": str(text)[:4000],
        }
        # Optional structured facts are deliberately parsed from individual
        # lines, so free-form reasoning cannot silently overwrite the ledger.
        for key, pattern in {
            "source_information_sufficient": r"SOURCE_SUFFICIENT\s*=\s*(TRUE|FALSE)",
            "target_application_ready": r"TARGET_READY\s*=\s*(TRUE|FALSE)",
            "target_object_located": r"TARGET_LOCATED\s*=\s*(TRUE|FALSE)",
        }.items():
            flag = re.search(pattern, str(text), re.IGNORECASE)
            if flag:
                result[key] = flag.group(1).upper() == "TRUE"
        for key, pattern in {
            "goal": r"(?:^|[\n;；])\s*GOAL\s*=\s*([^\n;；]+)",
            "subgoal": r"(?:^|[\n;；])\s*SUBGOAL\s*=\s*([^\n;；]+)",
            "fact": r"(?:^|[\n;；])\s*FACT\s*=\s*([^\n;；]+)",
            "requirement": r"(?:^|[\n;；])\s*REQUIREMENT\s*=\s*([^\n;；]+)",
            "acceptance": r"(?:^|[\n;；])\s*ACCEPTANCE\s*=\s*([^\n;；]+)",
            "task_plan": r"(?:^|[\n;；])\s*TASK_PLAN\s*=\s*(.*?)(?=[\n;；]\s*(?:TARGET|EXPECTED(?:_RESULT)?|GOAL|SUBGOAL|FACT|REQUIREMENT|ACCEPTANCE)\s*=|$)",
            "target": r"(?:^|[\n;；])\s*TARGET\s*=\s*([^\n;；]+)",
            "expected_result": r"(?:^|[\n;；])\s*EXPECTED(?:_RESULT)?\s*=\s*([^\n;；]+)",
        }.items():
            value = re.search(pattern, str(text), re.IGNORECASE)
            if value:
                result[key] = value.group(1).strip()[:1000]
        return result

    def _apply_judgment(self, judgment: dict[str, Any], step: int) -> None:
        """Apply only monotonic, structured fields to the Host-owned ledger."""
        self.state.update({
            "stage": judgment["stage"],
            "state": judgment["state"],
            "confidence": judgment["confidence"],
            "last_judge_step": step,
        })
        for field in (
            "source_information_sufficient",
            "target_application_ready",
            "target_object_located",
        ):
            # False from a fresh Judge cannot erase a fact already confirmed by
            # an earlier Judge, environment evidence, or an auditor.
            if judgment.get(field) is True:
                self.state[field] = True
        fact = judgment.get("fact")
        if fact and fact not in self.state["confirmed_facts"]:
            self.state["confirmed_facts"].append({
                "fact_id": f"fact-{len(self.state['confirmed_facts']) + 1}",
                "text": fact,
                "source_step": step,
                "source": "stage_judge",
            })
        goal = judgment.get("goal")
        if goal and not self.state["pending_business_goal"]:
            self.state["pending_business_goal"] = goal
            self.state["task_contract"]["goals"].append(goal)

        # Prefer the complete model-generated plan.  A later Judge may add
        # evidence, but cannot replace, reorder, or erase this plan.
        self._ingest_task_plan(judgment.get("task_plan", ""), step)
        subgoal = judgment.get("subgoal")
        if subgoal and not self.state["active_subgoal"] and not self.state["task_contract"].get("plan_generated"):
            self.state["active_subgoal"] = subgoal
            self.state["active_subgoal_id"] = f"subgoal-{len(self.state['completed_subgoals']) + 1}"
            self.state["task_contract"]["subgoals"].append({
                "subgoal_id": self.state["active_subgoal_id"],
                "description": subgoal,
                "status": "in_progress",
                "attempts": 0,
                "failure_events": [],
                "target": "",
                "expected_result": "",
                "verification_evidence": [],
            })
        active_item = next(
            (
                item for item in self.state["task_contract"]["subgoals"]
                if item.get("subgoal_id") == self.state.get("active_subgoal_id")
            ),
            None,
        )
        if active_item is not None:
            if judgment.get("target") and not active_item.get("target"):
                active_item["target"] = judgment["target"]
            if judgment.get("expected_result") and not active_item.get("expected_result"):
                active_item["expected_result"] = judgment["expected_result"]
        requirement = judgment.get("requirement")
        if requirement and requirement not in self.state["information_requirements"]:
            self.state["information_requirements"].append({
                "requirement_id": f"requirement-{len(self.state['information_requirements']) + 1}",
                "description": requirement,
                "source_step": step,
                "covered": False,
            })
        acceptance = judgment.get("acceptance")
        if acceptance and acceptance not in self.state["task_contract"]["acceptance_criteria"]:
            self.state["task_contract"]["acceptance_criteria"].append(acceptance)
        if any(judgment.get(key) for key in ("goal", "subgoal", "requirement", "acceptance")):
            self.state["task_contract"]["generated"] = True

        self._activate_next_subtask(step, "当前子任务已完成或尚未建立")

        # The Host owns a short execution window.  A later Judge observation
        # cannot downgrade it back to ordinary navigation before the agent has
        # attempted the active business mutation.
        if (
            judgment.get("stage") == "MUTATE"
            or judgment.get("state") == "EXECUTE"
        ) and float(judgment.get("confidence", 0.0)) >= 0.6:
            self.state["stage"] = "MUTATE"
            self.state["state"] = "EXECUTE"
            self.state["execution_window_remaining"] = max(
                self.state.get("execution_window_remaining", 0), 6
            )

    def _run_judge(self, step: int, screenshot: bytes | None) -> None:
        if self.judge_client is None or step % self.judge_every != 0:
            return
        recent = self.events[-8:]
        content: list[dict[str, Any]] = [{"type": "text", "text": self._judge_prompt(step, recent)}]
        if self.include_screenshot_in_judge and screenshot:
            content.append({
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(screenshot).decode("ascii")},
            })
        try:
            response = self.judge_client.chat.completions.create(
                model=self.judge_model,
                messages=[{"role": "user", "content": content}],
                temperature=0,
                max_tokens=self.judge_max_tokens,
                extra_body={"thinking": {"type": "disabled"}},
            )
            raw = response.choices[0].message.content or ""
            judgment = self._parse_judgment(raw)
            if judgment:
                self._apply_judgment(judgment, step)
            self._record({"event": "stage_judge", "step": step, "judgment": judgment, "raw": raw[:4000]})
        except Exception as exc:
            self._record({"event": "stage_judge_error", "step": step, "error": str(exc)})

    def before_agent(self, step: int, screenshot: bytes | None = None) -> str:
        """Return a short controller reminder appended to the task prompt."""
        if self._last_screenshot_digest is None:
            self._last_screenshot_digest = self._screenshot_digest(screenshot)
        self._run_judge(step, screenshot)
        state = self.state
        if state["state"] == "RECOVER":
            next_action = "先处理账本中的工具/界面故障并重新截图确认，不要继续业务写入。"
        elif state["stage"] == "RETURN_TARGET":
            next_action = "资料已经足够时，先回到任务目标应用并确认前台可操作。"
        elif state["stage"] == "LOCATE":
            next_action = "只定位当前目标，不重新阅读无关资料。"
        elif state["state"] == "EXECUTE" or state["stage"] == "MUTATE":
            next_action = "只执行当前子任务，完成后立即验证；未通过验证前不得切换其他子任务。"
        else:
            next_action = "按当前阶段获取必要信息；已确认事实和未解决界面状态不能被遗忘。"
        if state.get("execution_window_remaining", 0) > 0:
            next_action = (
                f"当前处于强制业务执行窗口，剩余 {state['execution_window_remaining']} 步；"
                "允许少量定位，但必须尽快对当前子目标产生一次直接修改并验证，"
                "不能再次打开终端或继续无目的缩放/阅读。"
            )
        if state.get("recovery_required") and state.get("last_recovery_type") in {
            "goal_not_completed",
            "input_corruption_or_value_mismatch",
            "target_or_focus_failure",
            "expected_change_not_confirmed",
        }:
            next_action = (
                "当前子目标尚未验收通过。先重新定位同一目标，清理或撤销错误状态，"
                "然后只重做这个子目标；未通过验收前不能切换到其他任务。"
            )
        verification = ""
        if state.get("last_blocked_reason"):
            verification += (
                f"上一动作被通用 GUI 安全层阻止：{state['last_blocked_reason']}。"
                "这不是任务完成，也不是可以换成命令行的信号；请在当前可见应用中重新定位，"
                "并改用符合当前阶段的 GUI 操作。"
            )
        protocol_error = state.get("last_protocol_error") or {}
        if protocol_error.get("type") == "multiple_atomic_actions":
            verification += (
                f"协议错误：上一条输出包含 {protocol_error.get('count', 0)} 个 GUI 子动作，"
                "本轮没有执行任何动作。请只重新输出一个最必要的原子动作，"
                "并为这个动作单独填写动作性质、目的、预期变化和推进理由。"
            )
        elif protocol_error.get("type") == "subgoal_switch_before_verification":
            verification += (
                f"状态错误：当前子任务是 {protocol_error.get('active_subgoal_id')}，"
                f"你声明的是 {protocol_error.get('declared_subgoal_id')}。"
                "由于上一动作尚未验证完成，本轮没有执行任何动作；请保持当前子任务，"
                "只输出一个用于恢复或重新定位的 GUI 动作。"
            )
        if state.get("last_recovery_type") == "expected_change_not_confirmed":
            verification += (
                "上一动作已经执行，但动作后的截图没有证明预期界面变化发生。"
                "当前子任务仍未完成，不得跳转到后续子任务。不要重复相同坐标，也不要打开终端；"
                "先回到当前可见窗口，重新确认焦点和目标位置，再选择新的 GUI 动作并立即验证。"
            )
        if state.get("last_expected_change_status") in {"NOT_CONFIRMED", "UNCERTAIN"}:
            verification += (
                f"上一动作的详细验证结果：{state.get('last_expected_change_reason') or '未获得明确界面证据'}。"
                f"动作声明坐标为：{json.dumps(state.get('last_pointer_position'), ensure_ascii=False)}。"
            )
        elif state.get("last_recovery_type") == "tool_failure":
            verification += (
                "上一动作疑似工具失败。先用无害的 GUI 截图或焦点确认判断输入通道是否可用，"
                "不要把工具失败误判为资料缺失，也不要改用命令行。"
            )
        if self.gui_only:
            verification += (
                "【当前为纯 GUI Agent】禁止打开终端、调用 shell/subprocess/xdotool 或读取隐藏文件；"
                "资料必须通过可见应用和截图阅读。若上一动作未达到预期，必须继续当前 GUI 子任务，"
                "不得改用终端或命令行。"
            )
        if state.get("pending_input") and state.get("input_status") in {None, "UNCERTAIN"}:
            verification = (
                "上一动作包含输入。先根据当前截图回读目标位置，并在回复首行输出 "
                "INPUT_STATUS=EXACT、INPUT_STATUS=CORRUPTED 或 INPUT_STATUS=UNCERTAIN；"
                "在确认前不要继续写入其他目标。"
            )
        elif state.get("input_status") == "CORRUPTED":
            verification = (
                "上一次输入已判定为 CORRUPTED。暂停后续业务写入，先重新定位并清理错误内容，"
                "换一种输入方式重试，然后再次回读。"
            )
        elif state.get("recovery_required"):
            verification = (
                f"上一步失败类型为 {state.get('last_recovery_type') or '未知失败'}。"
                "先执行重新定位、清理或换动作方式，再继续业务写入。"
            )
        return (
            "\n\n[通用任务控制器状态]\n"
            f"{self._state_summary()}\n"
            "任务清单由控制器按顺序维护；已完成项目不可重新打开，当前项目未验收前不得跳到后续项目。\n"
            f"控制建议：{next_action}\n"
            f"验证要求：{verification or '关键动作后根据新截图确认界面变化。'}\n"
            "每次输出动作代码前，必须先输出五项：\n"
            "SUBGOAL_ID：必须填写当前子任务编号，例如 subgoal-1；\n"
            "动作性质：必须填写语义动作或普通动作；\n"
            "动作目的：说明为什么现在做这个动作；\n"
            "当前子任务：说明它服务于哪个当前子任务；\n"
            "子任务状态：当前子任务仍在进行、已经完成或需要恢复；\n"
            "预期界面变化：说明动作成功后应看到什么；\n"
            "是否推进任务：是/否/不确定；\n"
            "推进理由：必须说明为什么这一步能推进当前子任务。\n"
            "一次回复只能包含一个 GUI 原子动作；不得在同一段代码中连续点击、点击后再按键或执行多个操作。\n"
            "如果只是观察、滚动或导航，也必须说明它为什么是当前子任务的必要步骤。\n"
            "控制器只提供状态证据，不替你决定具体坐标；动作后必须根据新截图确认结果。"
        )

    def observe_agent_response(self, response: Any, step: int) -> None:
        """Consume fixed-line statuses without treating free-form prose as proof."""
        text = str(response or "")
        self._record_action_intent(text, step)
        input_match = re.search(
            r"(?:^|\n)\s*INPUT_STATUS\s*=\s*(EXACT|CORRUPTED|UNCERTAIN)\b",
            text,
            re.IGNORECASE,
        )
        audit_match = re.search(
            r"(?:^|\n)\s*AUDIT_STATUS\s*=\s*(COMPLETED|NOT_COMPLETED|UNCERTAIN)\b",
            text,
            re.IGNORECASE,
        )
        subtask_status_match = re.search(
            r"(?:^|\n)\s*(?:SUBTASK_STATUS|子任务状态)\s*[:=：]\s*(IN_PROGRESS|COMPLETED|NEEDS_RECOVERY|进行中|已完成|需要恢复)\b",
            text,
            re.IGNORECASE,
        )
        if subtask_status_match:
            raw_status = subtask_status_match.group(1).upper()
            status = {
                "进行中": "IN_PROGRESS",
                "已完成": "COMPLETED",
                "需要恢复": "NEEDS_RECOVERY",
            }.get(raw_status, raw_status)
            self.state["subtask_completion_requested"] = status == "COMPLETED"
            self._record({
                "event": "subtask_status_declared",
                "step": step,
                "status": status,
                "subgoal_id": self.state.get("active_subgoal_id"),
            })
        # Ignore stray protocol-looking text during navigation.  An input
        # status is meaningful only after this controller recorded a pending
        # input attempt; otherwise it could falsely clear a write barrier.
        if (
            input_match
            and self.state.get("pending_input") is not None
            and self.state.get("input_status") in {None, "UNCERTAIN"}
        ):
            status = input_match.group(1).upper()
            self.state["input_status"] = status
            self._record({
                "event": "input_status",
                "step": step,
                "status": status,
                "intended_input": self.state.get("pending_input"),
                "source": "agent_response",
            })
            if status == "EXACT":
                self.state["pending_input"] = None
        if audit_match:
            status = audit_match.group(1).upper()
            self.state["last_audit_status"] = status
            self._record({
                "event": "goal_state_audit",
                "step": step,
                "status": status,
                "source": "agent_response",
            })

    def _record_action_intent(self, text: str, step: int) -> None:
        """Record the stated purpose of the next action for later analysis.

        This is an observability contract, not a replacement for action
        selection. Missing fields are logged instead of blocking the action,
        so formatting mistakes cannot deadlock a run.
        """
        def field(*labels: str) -> str:
            label_pattern = "|".join(re.escape(label) for label in labels)
            match = re.search(
                rf"(?:^|\n)\s*(?:{label_pattern})\s*[:=：]\s*(.+?)(?=\n|$)",
                text,
                re.IGNORECASE,
            )
            return match.group(1).strip()[:500] if match else ""

        subgoal_id = field("SUBGOAL_ID", "子任务编号", "子目标编号")
        action_class = field("动作性质", "动作类型", "ACTION_CLASS")
        purpose = field("动作目的", "ACTION_PURPOSE")
        subtask = field("当前子任务", "CURRENT_SUBTASK")
        expected_change = field("预期界面变化", "预期变化", "EXPECTED_CHANGE")
        progress_raw = field("是否推进任务", "是否推进", "PROGRESS")
        reason = field("推进理由", "理由", "PROGRESS_REASON")
        subtask_status = field("子任务状态", "SUBTASK_STATUS")
        progress = "UNKNOWN"
        if progress_raw:
            if re.match(r"^(是|能|可以|推进|yes|true)\b", progress_raw, re.IGNORECASE):
                progress = "YES"
            elif re.match(r"^(否|不能|不可以|不会|no|false)\b", progress_raw, re.IGNORECASE):
                progress = "NO"
            elif re.match(r"^(不确定|未知|uncertain)\b", progress_raw, re.IGNORECASE):
                progress = "UNCERTAIN"
            else:
                progress = progress_raw[:100]
        intent = {
            "subgoal_id": subgoal_id,
            "action_class": action_class,
            "purpose": purpose,
            "subtask": subtask,
            "expected_change": expected_change,
            "progress": progress,
            "reason": reason,
            "subtask_status": subtask_status,
            "provided": bool(subgoal_id or purpose or subtask or expected_change or progress_raw or reason),
        }
        self.state["last_action_intent"] = intent
        self._record({
            "event": "action_intent",
            "step": step,
            **intent,
            "complete": bool(subgoal_id and action_class and purpose and subtask and expected_change and progress_raw and reason),
            "raw": text[:2000],
        })

    def before_action(self, step: int, action: Any) -> bool:
        """Enforce generic barriers without taking over GUI control."""
        text = _action_text(action)
        gui_calls = self._count_atomic_gui_calls(text)
        if gui_calls > 1:
            self.state["last_blocked_reason"] = "一次输出包含多个 GUI 子动作"
            self.state["last_protocol_error"] = {
                "type": "multiple_atomic_actions",
                "count": gui_calls,
                "action": text[:1200],
            }
            self._record({
                "event": "action_blocked_multiple_subactions",
                "step": step,
                "reason": self.state["last_blocked_reason"],
                "count": gui_calls,
                "action": text[:1200],
            })
            return False
        if self.gui_only and any(re.search(pattern, text, re.IGNORECASE | re.DOTALL) for pattern in _GUI_ONLY_FORBIDDEN):
            self.state["last_blocked_reason"] = "检测到终端、shell 或隐藏状态访问"
            self._record({
                "event": "action_blocked_gui_only",
                "step": step,
                "reason": self.state["last_blocked_reason"],
                "action": text[:1200],
            })
            return False

        kind = _action_kind(action)
        intent = self.state.get("last_action_intent") or {}
        required_intent = (
            intent.get("provided")
            and intent.get("action_class")
            and intent.get("purpose")
            and intent.get("subtask")
            and intent.get("expected_change")
            and intent.get("reason")
            and intent.get("progress") not in {None, "UNKNOWN", ""}
        )
        # A subgoal id is mandatory only after the Host has generated and
        # activated a subgoal.  During initial environment preparation there
        # is no valid id to declare yet.
        active_item = next(
            (
                item for item in self.state["task_contract"]["subgoals"]
                if item.get("subgoal_id") == self.state.get("active_subgoal_id")
            ),
            None,
        )
        if active_item is not None and not intent.get("subgoal_id"):
            required_intent = False
        if not required_intent:
            self.state["last_blocked_reason"] = "动作缺少完整意图说明"
            self._record({
                "event": "action_blocked_intent_missing",
                "step": step,
                "reason": self.state["last_blocked_reason"],
                "action": text[:1200],
                "intent": intent,
            })
            return False

        if active_item and intent.get("subgoal_id") != active_item.get("subgoal_id"):
            if (
                self.state.get("recovery_required")
                and self.state.get("last_recovery_type") == "expected_change_not_confirmed"
            ):
                self.state["last_blocked_reason"] = "上一动作未确认完成，禁止切换子任务"
                self.state["last_protocol_error"] = {
                    "type": "subgoal_switch_before_verification",
                    "active_subgoal_id": active_item.get("subgoal_id"),
                    "declared_subgoal_id": intent.get("subgoal_id"),
                }
            else:
                self.state["last_blocked_reason"] = "动作声明的子任务编号与当前子任务不一致"
            self._record({
                "event": "action_blocked_subtask_switch_before_verification"
                if self.state.get("last_protocol_error", {}).get("type") == "subgoal_switch_before_verification"
                else "action_blocked_subtask_mismatch",
                "step": step,
                "reason": self.state["last_blocked_reason"],
                "active_subgoal_id": active_item.get("subgoal_id"),
                "declared_subgoal_id": intent.get("subgoal_id"),
                "active_subtask": active_item.get("description", ""),
                "declared_subtask": intent.get("subtask", ""),
                "action": text[:1200],
            })
            return False

        if (
            intent.get("progress") == "NO"
            and kind in {"INPUT", "DIRECT_MANIPULATION"}
            and (
                self.state.get("stage") in {"MUTATE", "VERIFY"}
                or self.state.get("execution_window_remaining", 0) > 0
            )
        ):
            self.state["last_blocked_reason"] = "执行阶段声明不会推进，却发出了业务修改动作"
            self._record({
                "event": "action_blocked_nonprogress",
                "step": step,
                "reason": self.state["last_blocked_reason"],
                "action": text[:1200],
                "intent": intent,
            })
            return False

        if kind == "INPUT" and self.state.get("input_status") == "CORRUPTED":
            self._record({
                "event": "business_input_blocked",
                "step": step,
                "reason": "previous_input_corrupted_requires_recovery",
                "action": text[:1200],
            })
            return False

        if kind == "INPUT" and self.state.get("recovery_required") and not self.state.get("recovery_repositioned"):
            self._record({
                "event": "business_input_blocked",
                "step": step,
                "reason": "recovery_requires_reposition_before_retry",
                "action": text[:1200],
            })
            return False

        # A new retry is now allowed after a repositioning action.  The
        # following action is again subject to the auditor, rather than being
        # treated as proof of success.
        if kind == "INPUT" and self.state.get("recovery_required"):
            self.state["recovery_required"] = False
            self.state["recovery_repositioned"] = False
            self.state["last_blocked_reason"] = ""
        self.state["last_protocol_error"] = None
        self._record({
            "event": "action_authorized",
            "step": step,
            "subgoal_id": intent.get("subgoal_id") or self.state.get("active_subgoal_id"),
            "action_class": intent.get("action_class", ""),
            "subtask": intent.get("subtask", ""),
            "purpose": intent.get("purpose", ""),
            "expected_change": intent.get("expected_change", ""),
            "progress": intent.get("progress", ""),
            "reason": intent.get("reason", ""),
            "action_kind": kind,
            "action": text[:1200],
        })
        return True

    @staticmethod
    def _count_atomic_gui_calls(text: str) -> int:
        """Count GUI calls in one returned code block.

        A single model response must contain exactly one atomic GUI action.
        Imports and sleeps are ignored; two clicks or a click plus a keypress
        are two actions and must be sent back for replanning.
        """
        return len(re.findall(
            r"\bpyautogui\.(?:click|doubleClick|rightClick|moveTo|dragTo|scroll|hscroll|"
            r"press|hotkey|keyDown|keyUp|write|typewrite|mouseDown|mouseUp)\s*\(",
            text,
            re.IGNORECASE,
        ))

    @staticmethod
    def _extract_pointer_position(text: str) -> dict[str, Any] | None:
        """Extract the coordinate the GUI action should leave under the pointer."""
        match = re.search(
            r"\bpyautogui\.(click|doubleClick|rightClick|moveTo|dragTo)\s*\(\s*"
            r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if not match:
            return None
        x_text, y_text = match.group(2), match.group(3)
        def number(value: str) -> int | float:
            result = float(value)
            return int(result) if result.is_integer() else result
        return {
            "x": number(x_text),
            "y": number(y_text),
            "source": match.group(1),
            "confidence": "action_declared_position",
        }

    @staticmethod
    def _classify_failure(result_text: str, audit_text: str = "") -> str | None:
        text = f"{result_text}\n{audit_text}".lower()
        if re.search(r"timeout|timed out|read.only|read-only|http.?500|server error", text):
            return "tool_timeout_unknown" if "timeout" in text or "timed out" in text else "tool_failure"
        if re.search(r"focus|dialog|popup|window|not visible|not found|定位", text):
            return "target_or_focus_failure"
        if re.search(r"corrupt|mismatch|wrong|incorrect|damaged|不一致|错误", text):
            return "input_corruption_or_value_mismatch"
        if audit_text:
            return "goal_not_completed"
        return None

    def _should_semantically_verify_action(self, action: Any, changed: bool) -> bool:
        """Verify every atomic GUI action when the semantic checker is enabled.

        The generic protocol requires an expected change for every action, so
        keyword-based sampling is unsafe: a zoom menu, focus change, or file
        navigation can be semantically important even when its wording does
        not contain a known keyword.
        """
        return bool(self.judge_client is not None and self.state.get("last_action_intent", {}).get("expected_change"))

    def _run_action_semantic_verifier(
        self,
        step: int,
        action: Any,
        screenshot: bytes | None,
        changed: bool,
        tool_failure: bool,
    ) -> None:
        """Check the declared expected change without selecting or executing actions."""
        if not screenshot or not self._should_semantically_verify_action(action, changed):
            return
        intent = self.state.get("last_action_intent") or {}
        prompt = (
            "你是动作结果检查器，只判断动作后的界面是否符合预期，不执行动作。\n"
            "第一行必须输出 ACTION_STATUS=CONFIRMED、ACTION_STATUS=NOT_CONFIRMED 或 ACTION_STATUS=UNCERTAIN。\n"
            "第二行输出 ACTION_REASON=简短原因。\n"
            "截图发生变化不等于预期完成；必须根据最新截图判断。\n\n"
            f"当前子任务编号：{intent.get('subgoal_id') or self.state.get('active_subgoal_id') or '未建立'}\n"
            f"动作目的：{intent.get('purpose', '')}\n"
            f"预期界面变化：{intent.get('expected_change', '')}\n"
            f"实际动作：{_action_text(action)[:1600]}\n"
            f"截图是否变化：{changed}\n"
            f"工具错误迹象：{tool_failure}\n"
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}, {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(screenshot).decode("ascii")},
        }]
        try:
            response = self.judge_client.chat.completions.create(
                model=self.judge_model,
                messages=[{"role": "user", "content": content}],
                temperature=0,
                max_tokens=min(self.judge_max_tokens, 256),
                extra_body={"thinking": {"type": "disabled"}},
            )
            raw = response.choices[0].message.content or ""
            match = re.search(r"(?:^|\n)\s*ACTION_STATUS\s*=\s*(CONFIRMED|NOT_CONFIRMED|UNCERTAIN)\b", raw, re.IGNORECASE)
            status = match.group(1).upper() if match else "UNCERTAIN"
            reason_match = re.search(r"(?:^|\n)\s*ACTION_REASON\s*=\s*(.+)", raw, re.IGNORECASE)
            reason = reason_match.group(1).strip()[:1000] if reason_match else raw[:1000]
            self.state["last_expected_change_status"] = status
            self.state["last_expected_change_reason"] = reason
            event = {
                "event": "action_semantic_verification",
                "step": step,
                "subgoal_id": intent.get("subgoal_id") or self.state.get("active_subgoal_id"),
                "purpose": intent.get("purpose", ""),
                "expected_change": intent.get("expected_change", ""),
                "status": status,
                "reason": reason,
                "screenshot_changed": changed,
                "screenshot_digest": self._screenshot_digest(screenshot),
                "action": _action_text(action)[:1200],
                "pointer_position": self._extract_pointer_position(_action_text(action)),
            }
            self._record(event)
            if status == "NOT_CONFIRMED":
                self.state["recovery_required"] = True
                self.state["last_recovery_type"] = "expected_change_not_confirmed"
                self.state["state"] = "RECOVER"
                self.state["stage"] = "RECOVER"
                self._record({
                    "event": "recovery_required",
                    "step": step,
                    "type": "expected_change_not_confirmed",
                    "source": "action_semantic_verifier",
                    "reason": reason,
                })
        except Exception as exc:
            self._record({"event": "action_semantic_verification_error", "step": step, "error": str(exc)})

    def _run_goal_auditor(
        self,
        step: int,
        action: Any,
        screenshot: bytes | None,
        changed: bool,
        tool_failure: bool,
    ) -> None:
        """Audit only candidate goal mutations, not every GUI action.

        The auditor is task-agnostic: the active goal and acceptance criteria
        come from the task contract/Judge, while the evidence is the latest
        screenshot and action result.  It never chooses coordinates or runs a
        recovery action itself.
        """
        if not self.auditor_enabled or not screenshot:
            return
        if not self.state.get("active_subgoal") and not self.state.get("pending_business_goal"):
            return
        kind = _action_kind(action)
        # LongHorizon-style completion audit: navigation/reading subtasks are
        # audited when the agent explicitly declares the current subtask
        # complete. Mutation actions remain eligible for the existing audit.
        audit_requested = bool(self.state.get("subtask_completion_requested"))
        if (
            not audit_requested
            and kind not in {"INPUT", "DIRECT_MANIPULATION"}
            and self.state.get("stage") not in {"MUTATE", "VERIFY"}
        ):
            return
        goal = self.state.get("active_subgoal") or self.state.get("pending_business_goal")
        prompt = (
            "你是独立的目标状态审计器，不执行动作，不选择坐标。\n"
            "只根据任务目标、当前动作、动作返回信息和最新截图判断：\n"
            "第一行必须输出 AUDIT_STATUS=COMPLETED、AUDIT_STATUS=NOT_COMPLETED 或 "
            "AUDIT_STATUS=UNCERTAIN；第二行输出 AUDIT_REASON=简短原因。\n"
            "只有截图或环境证据明确证明目标已完成，才能输出 COMPLETED；画面变化本身不等于完成。\n\n"
            f"任务说明：{self.task_instruction}\n"
            f"当前目标：{goal}\n"
            f"当前动作：{_action_text(action)[:2000]}\n"
            f"动作后画面是否变化：{changed}\n"
            f"工具错误迹象：{tool_failure}\n"
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}, {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(screenshot).decode("ascii")},
        }]
        try:
            response = self.judge_client.chat.completions.create(
                model=self.judge_model,
                messages=[{"role": "user", "content": content}],
                temperature=0,
                max_tokens=self.judge_max_tokens,
                extra_body={"thinking": {"type": "disabled"}},
            )
            raw = response.choices[0].message.content or ""
            match = re.search(
                r"(?:^|\n)\s*AUDIT_STATUS\s*=\s*(COMPLETED|NOT_COMPLETED|UNCERTAIN)\b",
                raw,
                re.IGNORECASE,
            )
            status = match.group(1).upper() if match else "UNCERTAIN"
            reason_match = re.search(r"(?:^|\n)\s*AUDIT_REASON\s*=\s*(.+)", raw, re.IGNORECASE)
            reason = reason_match.group(1).strip()[:1000] if reason_match else raw[:1000]
            self.state["last_audit_status"] = status
            self.state["last_audit_reason"] = reason
            audit_event = {
                "event": "goal_state_audit",
                "step": step,
                "status": status,
                "goal": goal,
                "reason": reason,
                "evidence": {"screenshot_digest": self._screenshot_digest(screenshot), "action": _action_text(action)[:1200]},
                "source": "independent_controller_auditor",
            }
            self._record(audit_event)
            if status == "COMPLETED":
                subgoal_id = self.state.get("active_subgoal_id") or f"subgoal-{len(self.state['completed_subgoals']) + 1}"
                for item in self.state["task_contract"]["subgoals"]:
                    if item.get("subgoal_id") == subgoal_id:
                        item["status"] = "completed"
                        item["completed_step"] = step
                        item["completion_evidence"] = audit_event["evidence"]
                        item.setdefault("verification_evidence", []).append(audit_event["evidence"])
                        break
                if not any(item.get("subgoal_id") == subgoal_id for item in self.state["completed_subgoals"]):
                    self.state["completed_subgoals"].append({
                        "subgoal_id": subgoal_id,
                        "goal": goal,
                        "completed_step": step,
                        "evidence": audit_event["evidence"],
                    })
                self.state["active_subgoal"] = ""
                self.state["active_subgoal_id"] = None
                self.state["pending_business_goal"] = ""
                self.state["recovery_required"] = False
                self._record({"event": "subgoal_locked_completed", "step": step, "subgoal_id": subgoal_id})
                self._activate_next_subtask(step, "独立检查确认当前子任务完成")
            elif status == "NOT_COMPLETED":
                failure_type = self._classify_failure("", reason) or "goal_not_completed"
                for item in self.state["task_contract"]["subgoals"]:
                    if item.get("subgoal_id") == self.state.get("active_subgoal_id"):
                        item["attempts"] = int(item.get("attempts", 0)) + 1
                        item.setdefault("failure_events", []).append({"step": step, "type": failure_type, "reason": reason})
                        break
                self.state["recovery_required"] = True
                self.state["last_recovery_type"] = failure_type
                self.state["state"] = "RECOVER"
                self.state["stage"] = "RECOVER"
                self.state["recovery_repositioned"] = False
                failure = {"step": step, "type": failure_type, "source": "goal_state_auditor", "reason": reason}
                self.state["failure_events"].append(failure)
                self._record({"event": "recovery_required", **failure})
            self.state["subtask_completion_requested"] = False
        except Exception as exc:
            self._record({"event": "goal_state_audit_error", "step": step, "error": str(exc)})

    def after_action(
        self,
        step: int,
        action: Any,
        screenshot: bytes | None,
        reward: Any = None,
        done: bool = False,
        info: Any = None,
    ) -> None:
        digest = self._screenshot_digest(screenshot)
        changed = self._last_screenshot_digest is not None and digest != self._last_screenshot_digest
        kind = _action_kind(action)
        action_text = _action_text(action)
        pointer_position = self._extract_pointer_position(action_text)
        result_text = json.dumps(info, ensure_ascii=False, default=str) if info is not None else ""
        failure_type = self._classify_failure(result_text)
        tool_failure = failure_type in {"tool_timeout_unknown", "tool_failure"}
        self.state["tool_failure_evidence"] = tool_failure
        self.state["recent_business_progress"] = kind in {"INPUT", "DIRECT_MANIPULATION"} and changed and not tool_failure
        self.state["recent_new_information"] = changed and kind != "INPUT"
        self.state["last_action_effect"] = {
            "step": step,
            "kind": kind,
            "pointer_position": pointer_position,
            "screenshot_changed": changed,
            "tool_failure": tool_failure,
            "failure_type": failure_type,
        }
        self.state["folded_action_history"].append({
            "step": step,
            "kind": kind,
            "action": action_text[:1200],
            "pointer_position": pointer_position,
            "changed": changed,
        })
        self.state["last_pointer_position"] = pointer_position
        self.state["folded_action_history"] = self.state["folded_action_history"][-20:]
        self.state["recent_step_record"].append({
            "step": step,
            "action_kind": kind,
            "pointer_position": pointer_position,
            "screenshot_changed": changed,
            "tool_failure": tool_failure,
        })
        self.state["recent_step_record"] = self.state["recent_step_record"][-8:]
        self.state["folded_ui_state"].update({
            "last_screenshot_digest": digest,
            "last_change_step": step if changed else self.state["folded_ui_state"].get("last_change_step"),
        })
        if failure_type:
            failure = {"step": step, "type": failure_type, "source": "environment_result", "detail": result_text[:1000]}
            self.state["failure_events"].append(failure)
            for item in self.state["task_contract"]["subgoals"]:
                if item.get("subgoal_id") == self.state.get("active_subgoal_id"):
                    item["attempts"] = int(item.get("attempts", 0)) + 1
                    item.setdefault("failure_events", []).append(failure)
                    break
            self.state["recovery_required"] = True
            self.state["last_recovery_type"] = failure_type
            self.state["state"] = "RECOVER"
            self.state["stage"] = "RECOVER"
            self.state["recovery_repositioned"] = False
            self._record({"event": "recovery_required", **failure})
        elif self.state.get("recovery_required") and kind != "INPUT":
            # A navigation/repositioning action is only an attempted recovery;
            # it does not clear the failure or count as task progress.
            self.state["recovery_repositioned"] = True
            self._record({"event": "recovery_action_attempted", "step": step, "action": _action_text(action)[:1200]})
        if kind == "INPUT":
            self.state["pending_input"] = self._extract_input_text(action)
            self.state["input_status"] = "UNCERTAIN"
            self._record({
                "event": "input_attempt",
                "step": step,
                "status": "UNCERTAIN",
                "verification": "screenshot_changed_only",
                "note": "通用层不把画面变化当作内容正确；需要任务特定或外部审计进行目标回读。",
            })
        self._record({
            "event": "action_verified",
            "step": step,
            "subgoal_id": (self.state.get("last_action_intent") or {}).get("subgoal_id") or self.state.get("active_subgoal_id"),
            "subtask": (self.state.get("last_action_intent") or {}).get("subtask", ""),
            "purpose": (self.state.get("last_action_intent") or {}).get("purpose", ""),
            "expected_change": (self.state.get("last_action_intent") or {}).get("expected_change", ""),
            "reason": (self.state.get("last_action_intent") or {}).get("reason", ""),
                "action": action_text[:1200],
            "action_kind": kind,
            "screenshot_changed": changed,
            "tool_failure": tool_failure,
            "verification_level": "screenshot_changed_only",
            "reward": reward,
            "done": done,
        })
        self._run_action_semantic_verifier(step, action, screenshot, changed, tool_failure)
        if self.state.get("execution_window_remaining", 0) > 0:
            self.state["execution_window_remaining"] -= 1
            if kind in {"INPUT", "DIRECT_MANIPULATION"}:
                self.state["execution_compliance_candidate"] = True
            if self.state["execution_window_remaining"] == 0 and not self.state.get("execution_compliance_candidate"):
                failure = {
                    "step": step,
                    "type": "execution_noncompliance",
                    "source": "host_execution_window",
                    "reason": "Judge要求业务执行，但窗口内没有直接修改动作",
                }
                self.state["failure_events"].append(failure)
                self.state["recovery_required"] = True
                self.state["last_recovery_type"] = "execution_noncompliance"
                self.state["state"] = "RECOVER"
                self.state["stage"] = "RECOVER"
                self._record({"event": "gate_ignored", **failure})
        self._run_goal_auditor(step, action, screenshot, changed, tool_failure)
        self._last_screenshot_digest = digest
        self._last_action_step = step

    @staticmethod
    def _extract_input_text(action: Any) -> str:
        text = _action_text(action)
        match = re.search(
            r"(?:typewrite|write|paste|type)\s*\(\s*(['\"])(.*?)\1",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group(2)[:2000]
        match = re.search(r"['\"]text['\"]\s*:\s*['\"](.*?)['\"]", text, re.IGNORECASE | re.DOTALL)
        return match.group(1)[:2000] if match else ""

    def close(self, score: float | None = None) -> None:
        self._record({"event": "controller_finished", "score": score, "state": self.state})
