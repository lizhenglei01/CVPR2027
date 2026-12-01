import json
import base64
import logging
import os
import time
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple, Union

from openai import OpenAI


logger = logging.getLogger("desktopenv.agent")

OPERATOR_PROMPT = """

Here are some helpful tips:
- You are operating an {PLATFORM} desktop with internet access.
- My computer password is "{CLIENT_PASSWORD}" when sudo is needed.
- The current date is {CURRENT_DATE}.
- The home directory is "{HOME_DIR}".
- Stick to the website or application already opened for the task when possible.
- Prefer Chrome over Firefox/Chromium unless the task says otherwise.
- You can act without asking for confirmation.
- If you need information only the user can provide, ask the question in plain text and do not perform a computer action in the same turn.
- If content may be off-screen, scroll or zoom out before deciding it is unavailable.
- When possible, bundle multiple GUI actions into one computer-use turn.
- Do not open a terminal, shell, or command line for this task.
- Do not install packages or use sudo.
- Read PDFs visually in the already-open PDF viewer using screenshots, scrolling, and zoom.
- After understanding the memo, return to WPS and make the required workbook edits through the visible GUI.
- If the task is infeasible because of missing apps, permissions, contradictory requirements, or other hard blockers, output exactly "[INFEASIBLE]".
- When you think you have completed the task, output exactly "[DONE]".
"""

GENERIC_OPERATOR_PROMPT = """
You are operating a {PLATFORM} desktop through a screenshot-driven GUI tool.
- Use only the visible desktop and the provided GUI action tool.
- Do not use a terminal, shell, filesystem APIs, or hidden application state.
- Choose exactly one next GUI action from the current screenshot.
- Coordinates are absolute pixels in the {SCREEN_WIDTH}x{SCREEN_HEIGHT} screenshot.
- After every action, inspect the new screenshot before choosing the next action.
- Complete the user's task and preserve the existing document structure.
- If the task is complete, output exactly [DONE]. If it is impossible, output exactly [INFEASIBLE].
"""


class Action:
    """Minimal wrapper matching the existing OpenAI CUA agent contract."""

    def __init__(self, raw_action: Union[Dict[str, Any], str], action_space: str):
        self._action_space = None
        self._action = None
        self.action_space = action_space
        self.action = raw_action

    @property
    def action(self) -> Any:
        return self._action

    @property
    def action_space(self) -> str:
        return self._action_space

    @action_space.setter
    def action_space(self, value: str) -> None:
        if value != "pyautogui":
            raise ValueError("GPTResponseAPIAgent only supports pyautogui actions")
        self._action_space = value

    @action.setter
    def action(self, value: Union[Dict[str, Any], str]) -> None:
        if value in (None, ""):
            raise ValueError("action cannot be empty")
        self._action = value

    def get_action(self) -> Any:
        return self._action


class Timer:
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.duration = time.time() - self.start


class StepError(Exception):
    pass


def encode_image(image_content: bytes) -> str:
    return base64.b64encode(image_content).decode("utf-8")


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_model_dump(item) for item in value]
    if isinstance(value, dict):
        return {key: _model_dump(item) for key, item in value.items()}
    return value


def _preview_text(text: str, limit: int = 120) -> str:
    sanitized = text.replace("\n", "\\n")
    if len(sanitized) <= limit:
        return sanitized
    return sanitized[:limit] + "..."


def _get_field(value: Any, field: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(field, default)
    return getattr(value, field, default)


def _format_prompt_date(value: Any = None) -> str:
    if value is None:
        return datetime.today().strftime("%A, %B %d, %Y")
    if isinstance(value, datetime):
        return value.strftime("%A, %B %d, %Y")
    if isinstance(value, date):
        return value.strftime("%A, %B %d, %Y")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return datetime.today().strftime("%A, %B %d, %Y")
        for parser in (datetime.fromisoformat,):
            try:
                return parser(text).strftime("%A, %B %d, %Y")
            except ValueError:
                pass
        for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(text, fmt).strftime("%A, %B %d, %Y")
            except ValueError:
                pass
        return text
    return str(value)


def _sanitize_for_log(value: Any) -> Any:
    """Strip oversized payloads like base64 screenshots before logging."""
    value = _model_dump(value)
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            if key == "image_url" and isinstance(item, str) and item.startswith("data:image/"):
                sanitized[key] = "<image>"
            else:
                sanitized[key] = _sanitize_for_log(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_for_log(item) for item in value]
    return value


class GPTResponseAPIAgent:
    def __init__(
        self,
        env,
        platform: str = "ubuntu",
        model: str = "gpt-5.4",
        max_tokens: Optional[int] = None,
        top_p: float = 0.9,
        temperature: float = 0.5,
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        max_trajectory_length: int = 100,
        a11y_tree_max_tokens: int = 10000,
        client_password: str = "",
        provider_name: str = "aws",
        screen_width: int = 1920,
        screen_height: int = 1080,
        sleep_after_execution: float = 0.0,
        reasoning_effort: str = "xhigh",
        base_url: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
    ):
        if action_space != "pyautogui":
            raise ValueError("GPTResponseAPIAgent only supports pyautogui action space")
        if observation_type != "screenshot":
            raise ValueError("GPTResponseAPIAgent currently supports screenshot observation only")

        self.env = env
        self.platform = platform
        self.model = model
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.action_space = action_space
        self.observation_type = observation_type
        self.max_trajectory_length = max_trajectory_length
        self.a11y_tree_max_tokens = a11y_tree_max_tokens
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.sleep_after_execution = sleep_after_execution
        self.reasoning_effort = reasoning_effort
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "").strip() or None
        self.api_key_env = api_key_env.strip() or "OPENAI_API_KEY"
        self.api_key = os.getenv(self.api_key_env)
        if not self.api_key:
            raise RuntimeError(f"Missing API key: set {self.api_key_env}")
        self.actor_authorization = os.getenv(
            "OSWORLD_GPT_ACTOR_AUTHORIZATION", ""
        ).strip()
        self.relay_profile = os.getenv(
            "OSWORLD_GPT_RELAY_PROFILE", "task080"
        ).strip().lower()
        self.client_password = client_password or "osworld-public-evaluation"

        # Native mode reproduces the official OpenAI computer-use path.
        # Function mode is a compatibility adapter for Responses-API relays
        # that support normal function tools but reject {"type":"computer"}.
        self.tool_mode = os.getenv(
            "OSWORLD_GPT_TOOL_MODE",
            "native",
        ).strip().lower()

        if self.tool_mode == "function":
            function_properties = {
                "action": {
                    "type": "string",
                    "enum": [
                        "click", "double_click", "move", "drag", "type",
                        "keypress", "scroll", "wait", "screenshot"
                    ],
                },
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "to_x": {"type": "integer"},
                "to_y": {"type": "integer"},
                "button": {
                    "type": "string",
                    "enum": ["left", "middle", "right"],
                },
                "text": {"type": "string"},
                "keys": {"type": "array", "items": {"type": "string"}},
                "scroll_x": {"type": "integer"},
                "scroll_y": {"type": "integer"},
                "ms": {"type": "integer"},
            }
            # Some OpenAI-compatible relays are stricter than the public
            # schema and behave poorly with partially-required tool objects.
            # Require the complete generic GUI argument set in the official
            # profile; the parser still accepts zero/default values.
            function_required = list(function_properties.keys())
            if self.relay_profile != "official":
                function_properties.update({
                    "task_phase": {
                        "type": "string",
                        "enum": ["read_sources", "inspect_workbook", "edit_workbook", "verify", "done"],
                    },
                            "task_phase": {
                                "type": "string",
                                "enum": [
                                    "read_sources",
                                    "inspect_workbook",
                                    "edit_workbook",
                                    "verify",
                                    "done"
                                ],
                                "description": (
                                    "当前任务阶段。"
                                    "read_sources=读取任务材料；"
                                    "inspect_workbook=检查工作簿；"
                                    "edit_workbook=实际修改；"
                                    "verify=检查修改结果；"
                                    "done=任务完成。"
                                )
                            },

                            "document_complete": {
                                "type": "boolean",
                                "description": (
                                    "是否已经完成对外部说明材料的必要读取。"
                                    "只有已经获得执行任务所需规则和精确参数后才能设为true。"
                                    "一旦设为true，后续应保持true。"
                                )
                            },

                            "structured_facts": {
                                "type": "string",
                                "description": (
                                    "累计的精确结构化事实，必须写成紧凑JSON字符串。"
                                    "保存从任务材料实际看到的精确数值和业务规则，"
                                    "例如岗位名称、年度配额、爬坡率、生产率、"
                                    "是否背配额、共享HC关系等。"
                                    "必须累计保留旧事实，不要每步清空。"
                                    "没有确认的事实不要猜。"
                                )
                            },

                            "exact_missing_fact": {
                                "type": "string",
                                "description": (
                                    "当前唯一明确缺失的精确事实。"
                                    "如果不需要重新查看说明材料，必须返回空字符串。"
                                    "禁止使用笼统内容，例如'还需要更多信息'。"
                                    "应类似'缺少某岗位的精确爬坡率'。"
                                )
                            },

                            "memory_note": {
                                "type": "string",
                                "description": (
                                    "当前任务的累计长期记忆。"
                                    "必须保留已经确认的说明文档业务规则、"
                                    "已经检查或修改的工作表、"
                                    "已经完成和尚未完成的内容。"
                                    "不要只描述刚刚这一步。"
                                    "控制在800字以内。"
                                )
                            },

                            "next_plan": {
                                "type": "string",
                                "description": (
                                    "下一步具体计划。"
                                    "如果说明文档已经获得足够信息，"
                                    "不要继续重复阅读，应该切回工作簿实际执行。"
                                )
                            }
                })
                function_required = [
                    "action", "task_phase", "document_complete", "structured_facts",
                    "exact_missing_fact", "memory_note", "next_plan"
                ]
            self.tools = [{
                "type": "function",
                "name": "computer_action",
                "description": "Execute exactly one next GUI action using the current screenshot.",
                "parameters": {
                    "type": "object",
                    "properties": function_properties,
                    "required": function_required,
                    "additionalProperties": False,
                },
            }]
        else:
            self.tools = [{"type": "computer"}]

        self.previous_response_id: Optional[str] = None

        # 中转兼容模式不能依赖上一轮响应编号，
        # 因此本地保存最近的GUI动作作为上下文。
        self.relay_action_history: List[str] = []

        # 中转模式长期任务记忆。
        # 不只记录鼠标键盘动作，还记录：
        # 已确认规则、已完成工作、下一步计划。
        self.relay_task_memory: str = (
            "任务刚开始。尚未确认业务规则，尚未完成任何工作表。"
        )
        self.relay_next_plan: str = (
            "先理解任务材料，然后尽快开始实际修改工作簿。"
        )
        self.relay_stagnation_count: int = 0

        # 中转模式任务状态。
        self.relay_task_phase: str = "read_sources"
        self.relay_document_complete: bool = False

        # 精确事实使用紧凑 JSON 字符串保存。
        # 例如岗位配额、爬坡率、生产率、是否背配额等。
        # 内容必须完全来自模型实际看到的任务材料。
        self.relay_structured_facts: str = "{}"

        # 如果确实还缺某个精确事实，只允许写一个明确问题。
        # 空字符串表示没有需要回源材料查询的内容。
        self.relay_exact_missing_fact: str = ""

        # 统计当前连续处于材料阅读阶段的步数。
        self.relay_source_read_steps: int = 0

        self.pending_input_items: List[Dict[str, Any]] = []
        self.pending_computer_outputs: List[Dict[str, Any]] = []
        self.current_batch_call_id: Optional[str] = None
        self.current_batch_expected_outputs = 0

    def _create_response(self, request_input: List[Dict[str, Any]], instructions: str):
        retry_count = 0
        last_error = None
        while retry_count < 5:
            try:
                client_kwargs = {"api_key": self.api_key}
                if self.base_url:
                    client_kwargs["base_url"] = self.base_url
                if self.actor_authorization:
                    client_kwargs["default_headers"] = {
                        "x-openai-actor-authorization": self.actor_authorization,
                    }
                client = OpenAI(**client_kwargs)
                logger.info(
                    "Sending %s request via %s with previous_response_id=%s and %d input item(s)",
                    self.model,
                    self.base_url or "OpenAI",
                    self.previous_response_id,
                    len(request_input),
                )
                logger.debug("Request input items: %s", _sanitize_for_log(request_input))
                request: Dict[str, Any] = {
                    "model": self.model,
                    "instructions": instructions,
                    "input": request_input,
                    "tools": self.tools,
                    "parallel_tool_calls": False,
                    "reasoning": {
                        "effort": self.reasoning_effort,
                        "summary": "concise",
                    },
                    "truncation": "auto",
                }
                if self.max_tokens is not None:
                    request["max_output_tokens"] = self.max_tokens
                if (
                    self.previous_response_id
                    and self.tool_mode != "function"
                ):
                    request["previous_response_id"] = self.previous_response_id
                response = client.responses.create(**request)
                response_error = _get_field(_get_field(response, "error", {}), "message")
                if response_error:
                    raise RuntimeError(response_error)
                if _get_field(response, "status") == "failed":
                    raise RuntimeError("Responses API request failed.")
                logger.info("Received %s computer-use response", self.model)
                logger.debug("Raw response output: %s", _sanitize_for_log(_get_field(response, "output", [])))
                return response
            except Exception as exc:
                last_error = exc
                retry_count += 1
                logger.error("OpenAI API error on GPTResponseAPIAgent call: %s", exc)
                time.sleep(min(5, retry_count * 2))
        raise RuntimeError(f"OpenAI API failed too many times: {last_error}")

    def _action_to_dict(self, action: Any) -> Dict[str, Any]:
        if isinstance(action, dict):
            action_type = action.get("type")
            action_args = {k: _model_dump(v) for k, v in action.items() if k != "type"}
            return {"type": action_type, "args": action_args}

        if hasattr(action, "model_dump"):
            raw = action.model_dump()
            action_type = raw.get("type")
            action_args = {k: _model_dump(v) for k, v in raw.items() if k != "type"}
            return {"type": action_type, "args": action_args}

        if hasattr(action, "to_dict"):
            raw = action.to_dict()
            action_type = raw.get("type")
            action_args = {k: _model_dump(v) for k, v in raw.items() if k != "type"}
            return {"type": action_type, "args": action_args}

        action_type = getattr(action, "type", None)
        action_args: Dict[str, Any] = {}
        for attr in dir(action):
            if attr.startswith("_") or attr == "type":
                continue
            try:
                action_args[attr] = _model_dump(getattr(action, attr))
            except Exception:
                continue
        return {"type": action_type, "args": action_args}

    def _convert_drag_path(self, args: Dict[str, Any]) -> Optional[str]:
        path = args.get("path")
        if not path and args.get("from") and args.get("to"):
            path = [args["from"], args["to"]]
        if not path or len(path) < 2:
            return None

        def point_xy(point: Any) -> Tuple[Any, Any]:
            if isinstance(point, (list, tuple)) and len(point) == 2:
                return point[0], point[1]
            if isinstance(point, dict):
                return point.get("x"), point.get("y")
            return getattr(point, "x", None), getattr(point, "y", None)

        first_x, first_y = point_xy(path[0])
        if first_x is None or first_y is None:
            return None

        commands = [f"import pyautogui\npyautogui.moveTo({first_x}, {first_y})"]
        for point in path[1:]:
            x, y = point_xy(point)
            if x is None or y is None:
                return None
            commands.append(f"pyautogui.dragTo({x}, {y}, duration=0.2, button='left')")
        return "\n".join(commands)

    def _typing_strategy(self, text: str) -> str:
        if text == "":
            return "empty"
        if not text.isascii():
            return "clipboard"
        if "\n" in text:
            return "multiline_ascii"
        if text.isascii():
            return "single_line_ascii"
        return "clipboard"

    def _summarize_type_payload(self, text: str) -> Dict[str, Any]:
        return {
            "strategy": self._typing_strategy(text),
            "chars": len(text),
            "lines": len(text.split("\n")) if text else 0,
            "ascii": text.isascii(),
            "trailing_newline": text.endswith("\n"),
            "preview": _preview_text(text),
        }

    def _build_multiline_ascii_type_command(self, text: str) -> str:
        commands = ["import pyautogui"]
        lines = text.split("\n")
        for index, line in enumerate(lines):
            if line:
                commands.append(f"pyautogui.typewrite({repr(line)}, interval=0.03)")
            if index < len(lines) - 1:
                commands.append("pyautogui.press('enter')")
        return "\n".join(commands)

    def _build_clipboard_paste_command(self, text: str, paste_keys: Tuple[str, ...] = ("ctrl", "v")) -> str:
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        keys = ", ".join(repr(key) for key in paste_keys)
        return (
            "import base64, time, pyautogui, pyperclip\n"
            f"_text = base64.b64decode('{encoded}').decode('utf-8')\n"
            "pyperclip.copy(_text)\n"
            "time.sleep(0.1)\n"
            f"pyautogui.hotkey({keys})\n"
            "time.sleep(0.1)"
        )

    def _convert_action_to_pyautogui(self, action_type: str, args: Dict[str, Any]) -> Optional[str]:
        if not action_type:
            return None

        key_mapping = {
            "alt": "alt",
            "arrowdown": "down",
            "arrowleft": "left",
            "arrowright": "right",
            "arrowup": "up",
            "backspace": "backspace",
            "capslock": "capslock",
            "cmd": "command",
            "command": "command",
            "ctrl": "ctrl",
            "delete": "delete",
            "end": "end",
            "enter": "enter",
            "esc": "esc",
            "home": "home",
            "insert": "insert",
            "option": "option",
            "pagedown": "pagedown",
            "pageup": "pageup",
            "shift": "shift",
            "space": "space",
            "super": "super",
            "tab": "tab",
            "win": "win",
        }

        try:
            if action_type == "click":
                x = args.get("x")
                y = args.get("y")
                button = args.get("button", "left")
                if x is None or y is None:
                    return None
                if button not in ["left", "middle", "right"]:
                    button = "left"
                return (
                    f"import pyautogui\n"
                    f"pyautogui.moveTo({x}, {y})\n"
                    f"pyautogui.click(button='{button}')"
                )

            if action_type == "double_click":
                x = args.get("x")
                y = args.get("y")
                if x is None or y is None:
                    return None
                return (
                    f"import pyautogui\n"
                    f"pyautogui.moveTo({x}, {y})\n"
                    f"pyautogui.doubleClick()"
                )

            if action_type == "move":
                x = args.get("x")
                y = args.get("y")
                if x is None or y is None:
                    return None
                return f"import pyautogui\npyautogui.moveTo({x}, {y})"

            if action_type == "drag":
                return self._convert_drag_path(args)

            if action_type == "type":
                text = args.get("text", "")
                summary = self._summarize_type_payload(text)
                logger.info("Type action payload: %s", summary)
                if text == "":
                    return "import time\ntime.sleep(0.1)"
                strategy = summary["strategy"]
                if strategy == "multiline_ascii":
                    return self._build_multiline_ascii_type_command(text)
                if strategy == "clipboard":
                    return self._build_clipboard_paste_command(text)
                return f"import pyautogui\npyautogui.typewrite({repr(text)}, interval=0.03)"

            if action_type == "keypress":
                keys = args.get("keys")
                if not keys and args.get("key"):
                    keys = [args.get("key")]
                if not keys:
                    return None
                if not isinstance(keys, (list, tuple)):
                    keys = [keys]
                mapped_keys = []
                for key in keys:
                    normalized = key_mapping.get(str(key).lower(), str(key).lower())
                    mapped_keys.append(normalized)
                keys_str = ", ".join([repr(key) for key in mapped_keys])
                return f"import pyautogui\npyautogui.hotkey({keys_str})"

            if action_type == "scroll":
                x = args.get("x")
                y = args.get("y")
                scroll_x = int(
                    args.get("scroll_x")
                    or args.get("delta_x")
                    or args.get("deltaX")
                    or 0
                )
                scroll_y = int(
                    args.get("scroll_y")
                    or args.get("delta_y")
                    or args.get("deltaY")
                    or 0
                )
                position = f", x={x}, y={y}" if x is not None and y is not None else ""
                if scroll_y:
                    return f"import pyautogui\npyautogui.scroll({scroll_y * -1}{position})"
                if scroll_x:
                    return f"import pyautogui\npyautogui.hscroll({scroll_x * -1}{position})"
                return None

            if action_type == "wait":
                secs = max(0.1, float(args.get("ms", 1000)) / 1000.0)
                return f"import time\ntime.sleep({secs})"

            if action_type == "screenshot":
                return "import time\ntime.sleep(0.1)"
        except Exception:
            logger.exception("Failed to convert GPT-5.4 computer action: %s", action_type)
            return None

        logger.warning("Unsupported GPT-5.4 computer action: %s", action_type)
        return None

    def _message_text(self, item: Any) -> str:
        content = _get_field(item, "content", [])
        if not content:
            return ""
        if isinstance(content, list):
            parts = []
            for part in content:
                part_type = _get_field(part, "type")
                if part_type == "output_text":
                    parts.append(_get_field(part, "text", ""))
            return "\n".join([part for part in parts if part])
        return str(content)

    def _reasoning_text(self, item: Any) -> str:
        summary = _get_field(item, "summary", [])
        if not summary:
            return ""
        if isinstance(summary, list):
            parts = []
            for part in summary:
                text = _get_field(part, "text", "")
                if text:
                    parts.append(text)
            return "\n".join(parts)
        return str(summary)

    def _computer_call_output_item(
        self,
        call_id: str,
        pending_checks: List[Dict[str, Any]],
        screenshot_b64: str,
    ) -> Dict[str, Any]:
        output_item = {
            "type": "computer_call_output",
            "call_id": call_id,
            "output": {
                "type": "computer_screenshot",
                "image_url": f"data:image/png;base64,{screenshot_b64}",
                "detail": "original",
            },
        }
        if pending_checks:
            output_item["acknowledged_safety_checks"] = pending_checks
        return output_item

    def _build_followup_input(
        self,
        screenshot_b64: str,
        user_response: Optional[str],
    ) -> List[Dict[str, Any]]:
        if self.pending_input_items:
            request_input = list(self.pending_input_items)
            self.pending_input_items = []
            self.pending_computer_outputs = []
            return request_input

        if self.pending_computer_outputs:
            pending = list(self.pending_computer_outputs)
            self.pending_computer_outputs = []

            if self.tool_mode == "function":
                request_input = []

                for item in pending:
                    request_input.append(
                        {
                            "type": "function_call_output",
                            "call_id": item.get("call_id", ""),
                            "output": (
                                "The requested GUI action was executed. "
                                "Inspect the latest screenshot supplied next."
                            ),
                        }
                    )

                request_input.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    "This is the latest desktop screenshot "
                                    "after the previous GUI action. Continue "
                                    "the original task."
                                ),
                            },
                            {
                                "type": "input_image",
                                "image_url": (
                                    f"data:image/png;base64,{screenshot_b64}"
                                ),
                                "detail": "original",
                            },
                        ],
                    }
                )

                return request_input

            request_input = [
                self._computer_call_output_item(
                    item.get("call_id", ""),
                    item.get("pending_checks", []),
                    screenshot_b64,
                )
                for item in pending
            ]
            return request_input

        if user_response:
            return [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": f"User response: {user_response}",
                        }
                    ],
                }
            ]

        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Continue from the latest screenshot.",
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{screenshot_b64}",
                        "detail": "original",
                    },
                ],
            }
        ]

    def predict(self, instruction: str, obs: Dict[str, Any]) -> List[Any]:
        home_dir = "C:\\Users\\user" if self.platform.lower().startswith("win") else "/home/user"
        user_response = obs.pop("user_response", None) if obs else None
        prompt_template = (
            GENERIC_OPERATOR_PROMPT
            if self.tool_mode == "function" and self.relay_profile == "official"
            else OPERATOR_PROMPT
        )
        instructions = prompt_template.format(
            CLIENT_PASSWORD=self.client_password,
            CURRENT_DATE=_format_prompt_date(getattr(self, "task_current_date", None)),
            HOME_DIR=home_dir,
            PLATFORM=self.platform,
            SCREEN_WIDTH=self.screen_width,
            SCREEN_HEIGHT=self.screen_height,
        )
        screenshot_b64 = encode_image(obs["screenshot"])

        if self.tool_mode == "function":
            if self.relay_profile == "official":
                recent = self.relay_action_history[-10:]
                history_text = (
                    "\nRecent executed actions:\n"
                    + "\n".join(f"{i + 1}. {item}" for i, item in enumerate(recent))
                    if recent else ""
                )
                request_input = [{
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": instruction + history_text,
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{screenshot_b64}",
                            "detail": "original",
                        },
                    ],
                }]
            else:
                history_text = ""

            if self.relay_action_history:
                recent = self.relay_action_history[-10:]
                history_text = (
                    "\n\n你之前已经执行过这些GUI动作：\n"
                    + "\n".join(
                        f"{i+1}. {item}"
                        for i, item in enumerate(recent)
                    )
                    + "\n请根据最新截图继续任务，不要重复已经完成的动作。"
                )

                request_input = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                instruction

                                + "\n\n【长期任务记忆】\n"
                                + self.relay_task_memory

                                + "\n\n【当前任务阶段】\n"
                                + self.relay_task_phase

                                + "\n\n【说明材料读取状态】\n"
                                + (
                                    "已完成"
                                    if self.relay_document_complete
                                    else "未完成"
                                )

                                + "\n\n【已确认的结构化精确事实】\n"
                                + self.relay_structured_facts

                                + "\n\n【当前明确缺失的精确事实】\n"
                                + (
                                    self.relay_exact_missing_fact
                                    if self.relay_exact_missing_fact
                                    else "无"
                                )

                                + "\n\n【当前下一步计划】\n"
                                + self.relay_next_plan

                                + (
                                    "\n\n【材料读取完成锁】\n"
                                    "说明材料已经标记为读取完成，"
                                    "并且当前没有明确缺失的精确事实。"
                                    "禁止重新打开或重新浏览PDF。"
                                    "继续检查或修改工作簿。"
                                    if (
                                        self.relay_document_complete
                                        and not self.relay_exact_missing_fact
                                    )
                                    else ""
                                )

                                + (
                                    "\n\n【定向回查规则】\n"
                                    "说明材料虽然已经读完，"
                                    "但当前存在一个明确缺失事实。"
                                    "只允许针对这个具体事实进行一次定向回查；"
                                    "找到后立即写入structured_facts，"
                                    "清空exact_missing_fact并返回工作簿。"
                                    if (
                                        self.relay_document_complete
                                        and self.relay_exact_missing_fact
                                    )
                                    else ""
                                )

                                + (
                                    "\n\n【阅读阶段提醒】\n"
                                    "你已经在说明材料阶段连续花费较多步骤。"
                                    "不要为了确认已经记录的规则而重复阅读。"
                                    "只读取尚未进入structured_facts的精确内容。"
                                    "一旦任务所需事实齐全，立即把"
                                    "document_complete设为true并转到工作簿。"
                                    if self.relay_source_read_steps >= 14
                                    else ""
                                )

                                + (
                                    "\n\n【重要提醒】\n"
                                    "你已经连续多步停留在文档阅读或导航阶段。"
                                    "除非还有一个明确且必要的未解决问题，"
                                    "否则不要继续重复阅读说明文档。"
                                    "请立即回到WPS工作簿，开始执行已经确认的业务规则。"
                                    if self.relay_stagnation_count >= 8
                                    else ""
                                )

                                + history_text
                            ),
                        },
                        {
                            "type": "input_image",
                            "image_url": (
                                f"data:image/png;base64,{screenshot_b64}"
                            ),
                            "detail": "original",
                        },
                    ],
                }
                ]

        elif not self.previous_response_id:
            request_input = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": instruction,
                        },
                        {
                            "type": "input_image",
                            "image_url": (
                                f"data:image/png;base64,{screenshot_b64}"
                            ),
                            "detail": "original",
                        },
                    ],
                }
            ]
        else:
            request_input = self._build_followup_input(
                screenshot_b64,
                user_response,
            )

        with Timer() as model_timer:
            response = self._create_response(request_input, instructions)

        if self.tool_mode == "function":
            self.previous_response_id = None
        else:
            self.previous_response_id = _get_field(
                response,
                "id",
            )

        self.pending_input_items = []

        raw_output = _get_field(response, "output", []) or []
        actions: List[Dict[str, Any]] = []
        responses: List[str] = []
        unsupported_action = False
        infeasible_message = False
        done_message = False
        next_pending_outputs: List[Dict[str, Any]] = []

        for item in raw_output:
            item_type = _get_field(item, "type")
            if item_type == "message":
                message_text = self._message_text(item)
                if message_text:
                    responses.append(message_text)
                    lower = message_text.lower()
                    if "[infeasible]" in lower or any(
                        token in lower
                        for token in ["infeasible", "unfeasible", "impossible", "cannot be done", "not feasible"]
                    ):
                        infeasible_message = True
                    if "[done]" in lower:
                        done_message = True
            elif item_type == "reasoning":
                reasoning_text = self._reasoning_text(item)
                if reasoning_text:
                    responses.append(reasoning_text)
            elif item_type == "function_call":
                function_name = _get_field(item, "name", "")

                if function_name != "computer_action":
                    unsupported_action = True
                    responses.append(
                        f"Unsupported function call from model: {function_name}"
                    )
                    continue

                call_id = _get_field(item, "call_id", "")

                raw_arguments = _get_field(item, "arguments", "{}")

                try:
                    if isinstance(raw_arguments, str):
                        function_args = json.loads(raw_arguments)
                    elif isinstance(raw_arguments, dict):
                        function_args = dict(raw_arguments)
                    else:
                        function_args = {}
                except Exception:
                    logger.exception(
                        "Could not parse computer_action arguments: %r",
                        raw_arguments,
                    )
                    unsupported_action = True
                    continue

                task_phase = str(
                    function_args.pop(
                        "task_phase",
                        self.relay_task_phase,
                    )
                    or self.relay_task_phase
                ).strip()

                if task_phase not in {
                    "read_sources",
                    "inspect_workbook",
                    "edit_workbook",
                    "verify",
                    "done",
                }:
                    task_phase = self.relay_task_phase

                document_complete = bool(
                    function_args.pop(
                        "document_complete",
                        self.relay_document_complete,
                    )
                )

                structured_facts = str(
                    function_args.pop(
                        "structured_facts",
                        self.relay_structured_facts,
                    )
                    or self.relay_structured_facts
                ).strip()

                exact_missing_fact = str(
                    function_args.pop(
                        "exact_missing_fact",
                        self.relay_exact_missing_fact,
                    )
                    or ""
                ).strip()

                # 文档完成状态只能从 False -> True，不允许重新变回 False。
                self.relay_document_complete = (
                    self.relay_document_complete
                    or document_complete
                )

                self.relay_task_phase = task_phase

                if structured_facts:
                    self.relay_structured_facts = structured_facts[:8000]

                self.relay_exact_missing_fact = exact_missing_fact[:1000]

                # 文档已经完成且没有明确缺失事实时，
                # 不允许状态重新退回材料阅读阶段。
                if (
                    self.relay_document_complete
                    and not self.relay_exact_missing_fact
                    and self.relay_task_phase == "read_sources"
                ):
                    self.relay_task_phase = "inspect_workbook"

                if self.relay_task_phase == "read_sources":
                    self.relay_source_read_steps += 1
                else:
                    self.relay_source_read_steps = 0

                memory_note = str(
                    function_args.pop(
                        "memory_note",
                        self.relay_task_memory,
                    )
                    or self.relay_task_memory
                ).strip()

                next_plan = str(
                    function_args.pop(
                        "next_plan",
                        self.relay_next_plan,
                    )
                    or self.relay_next_plan
                ).strip()

                if memory_note:
                    self.relay_task_memory = memory_note[:5000]

                if next_plan:
                    self.relay_next_plan = next_plan[:2000]

                action_type = str(
                    function_args.pop("action", "")
                ).strip()

                # Normalize the relay-friendly drag representation to the
                # existing converter's path representation.
                if action_type == "drag":
                    x = function_args.pop("x", None)
                    y = function_args.pop("y", None)
                    to_x = function_args.pop("to_x", None)
                    to_y = function_args.pop("to_y", None)

                    if None not in (x, y, to_x, to_y):
                        function_args["path"] = [
                            [x, y],
                            [to_x, to_y],
                        ]

                logger.info(
                    "Raw function computer action call_id=%s: type=%s args=%s",
                    call_id,
                    action_type,
                    _sanitize_for_log(function_args),
                )

                pyautogui_code = self._convert_action_to_pyautogui(
                    action_type,
                    function_args,
                )

                if pyautogui_code:
                    compact_args = {
                        k: v
                        for k, v in function_args.items()
                        if v not in (None, "", [], 0)
                    }

                    self.relay_action_history.append(
                        f"{action_type}: {compact_args}"
                    )

                    # 防止长任务无限增长
                    self.relay_action_history = (
                        self.relay_action_history[-50:]
                    )

                    plan_low = self.relay_next_plan.casefold()

                    reading_hints = (
                        "memo",
                        "pdf",
                        "document",
                        "review",
                        "read",
                        "说明文档",
                        "备忘录",
                        "阅读",
                        "继续查看",
                    )

                    if (
                        action_type in {"click", "scroll"}
                        and any(
                            hint in plan_low
                            for hint in reading_hints
                        )
                    ):
                        self.relay_stagnation_count += 1
                    else:
                        self.relay_stagnation_count = 0

                    logger.info(
                        (
                            "Relay long memory: "
                            "phase=%s doc_done=%s source_steps=%s "
                            "stagnation=%s missing=%s facts=%s "
                            "memory=%s next=%s"
                        ),
                        self.relay_task_phase,
                        self.relay_document_complete,
                        self.relay_source_read_steps,
                        self.relay_stagnation_count,
                        (
                            self.relay_exact_missing_fact[:200]
                            .replace("\n", " ")
                            or "NONE"
                        ),
                        self.relay_structured_facts[:600].replace("\n", " "),
                        self.relay_task_memory[:500].replace("\n", " "),
                        self.relay_next_plan[:300].replace("\n", " "),
                    )

                if not pyautogui_code:
                    unsupported_action = True
                    responses.append(
                        f"Unsupported computer action from model: {action_type}"
                    )
                    continue

                actions.append(
                    {
                        "action_space": "pyautogui",
                        "action_type": "computer_call",
                        "action": pyautogui_code,
                        "command": pyautogui_code,
                        "pending_checks": [],
                        "call_id": call_id,
                        "batch_index": 0,
                        "batch_size": 1,
                        "batch_last": True,
                    }
                )

                next_pending_outputs.append(
                    {
                        "call_id": call_id,
                        "pending_checks": [],
                    }
                )

            elif item_type == "computer_call":
                logger.info("Raw computer_call item: %s", _sanitize_for_log(item))
                raw_actions = _get_field(item, "actions")
                if raw_actions is None:
                    single_action = _get_field(item, "action")
                    raw_actions = [single_action] if single_action is not None else []

                call_id = _get_field(item, "call_id", "")
                pending_checks = _model_dump(_get_field(item, "pending_safety_checks", []))
                raw_actions = list(raw_actions)
                batch_size = len(raw_actions)
                call_has_supported_action = False

                for index, raw_action in enumerate(raw_actions):
                    action_info = self._action_to_dict(raw_action)
                    logger.info(
                        "Raw tool action %d/%d for call_id=%s: %s",
                        index + 1,
                        batch_size,
                        call_id,
                        _sanitize_for_log(action_info),
                    )
                    pyautogui_code = self._convert_action_to_pyautogui(
                        action_info["type"],
                        action_info["args"],
                    )
                    if not pyautogui_code:
                        unsupported_action = True
                        responses.append(
                            f"Unsupported computer action from model: {action_info['type']}"
                        )
                        continue
                    call_has_supported_action = True
                    actions.append(
                        {
                            "action_space": "pyautogui",
                            "action_type": "computer_call",
                            "action": pyautogui_code,
                            "command": pyautogui_code,
                            "pending_checks": pending_checks,
                            "call_id": call_id,
                            "batch_index": index,
                            "batch_size": batch_size,
                            "batch_last": index == batch_size - 1,
                        }
                    )
                if call_has_supported_action:
                    next_pending_outputs.append(
                        {
                            "call_id": call_id,
                            "pending_checks": pending_checks,
                        }
                    )

        response_text = "\n".join([item for item in responses if item])
        if done_message:
            actions = [{"action_type": "DONE", "raw_response": response_text}]
            unsupported_action = False
            next_pending_outputs = []
        elif infeasible_message:
            actions = [{"action_type": "FAIL", "raw_response": response_text}]
            unsupported_action = False
            next_pending_outputs = []

        state_correct = bool(actions) and not unsupported_action
        if unsupported_action:
            actions = [{"action_type": "FAIL", "raw_response": response_text}]
            next_pending_outputs = []
        self.pending_computer_outputs = next_pending_outputs

        predict_info = {
            "model_usage": {
                "model_time": model_timer.duration,
                "prompt_tokens": _get_field(_get_field(response, "usage", {}), "input_tokens", 0),
                "completion_tokens": _get_field(_get_field(response, "usage", {}), "output_tokens", 0),
            },
            "messages": _model_dump(raw_output),
            "response": response_text,
            "state_correct": state_correct,
            "infeasible_message": infeasible_message,
            "done_message": done_message,
        }

        logger.info("Model response text: %s", predict_info["response"])
        logger.info("Model returned %d action(s)", len(actions))
        logger.debug("Model raw output messages: %s", _sanitize_for_log(predict_info["messages"]))

        if not actions:
            return predict_info["response"], actions
        return predict_info, actions

    def reset(self, _logger=None):
        global logger
        logger = _logger if _logger is not None else logging.getLogger("desktopenv.agent")
        self.previous_response_id = None
        self.pending_input_items = []
        self.pending_computer_outputs = []
        self.current_batch_call_id = None
        self.current_batch_expected_outputs = 0

    def step(self, action: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        try:
            if not action:
                raise StepError("Empty action received")

            with Timer() as step_timer:
                step_action = Action(action["action"], self.action_space)
                obs, reward, terminated, info = self.env.step(
                    step_action.get_action(),
                    self.sleep_after_execution,
                )

                if action.get("batch_last"):
                    screenshot_base64 = encode_image(obs["screenshot"])
                    output_item = {
                        "type": "computer_call_output",
                        "call_id": action.get("call_id", ""),
                        "output": {
                            "type": "computer_screenshot",
                            "image_url": f"data:image/png;base64,{screenshot_base64}",
                            "detail": "original",
                        },
                    }
                    pending_checks = action.get("pending_checks") or []
                    if pending_checks:
                        output_item["acknowledged_safety_checks"] = pending_checks
                    self.pending_input_items.append(output_item)
                    self.pending_computer_outputs = []

            return obs, reward, terminated, info, {
                "step_time": step_timer.duration,
                "action": action,
            }
        except Exception as exc:
            logger.exception("GPTResponseAPIAgent step failed: %s", exc)
            raise StepError(f"Failed to execute step: {exc}")
