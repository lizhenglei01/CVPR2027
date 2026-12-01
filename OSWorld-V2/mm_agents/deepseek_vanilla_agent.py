import os
import json
import re
from json_repair import repair_json
from openai import OpenAI
from mm_agents.agent import PromptAgent


VALID_COMPUTER13_ACTIONS = {
    "CLICK",
    "DONE",
    "DOUBLE_CLICK",
    "DRAG_TO",
    "EXECUTE",
    "FAIL",
    "HOTKEY",
    "KEY_DOWN",
    "KEY_UP",
    "MOUSE_DOWN",
    "MOUSE_UP",
    "MOVE_TO",
    "PRESS",
    "RIGHT_CLICK",
    "SCROLL",
    "TYPING",
    "WAIT",
}

class DeepSeekVanillaAgent(PromptAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Enabled only by the generic task controller.  The ordinary agent
        # and all existing baselines keep their original free-form protocol.
        self.generic_action_protocol = False

        self.screen_width = 1920
        self.screen_height = 1080

        if self.action_space == "computer_13":
            # computer_13 uses the M3-style normalized coordinate protocol.
            self.system_message += """
IMPORTANT COORDINATE RULE:
For all computer_13 mouse coordinates, always use normalized integer coordinates in [0, 1000].
(0, 0) is the top-left corner of the screen.
(1000, 1000) is the bottom-right corner of the screen.
Never output raw pixel coordinates.
Return exactly one valid JSON action object for computer_13.
"""
        else:
            # The upstream OSWorld pyautogui action space uses absolute screen
            # pixels.  Do not apply the computer_13 conversion to Python code.
            self.system_message += f"""
IMPORTANT COORDINATE RULE:
For pyautogui code, use absolute screen-pixel coordinates for this {self.screen_width}x{self.screen_height} screen.
(0, 0) is the top-left corner and ({self.screen_width}, {self.screen_height}) is the bottom-right corner.
Do not convert pyautogui coordinates to a 0-1000 range.
"""

        self.deepseek_client = OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url="https://api.deepseek.com",
            timeout=90.0,
        )

    def _scale_xy(self, x, y):
        x = max(0, min(1000, float(x)))
        y = max(0, min(1000, float(y)))

        sx = int(round(x * self.screen_width / 1000.0))
        sy = int(round(y * self.screen_height / 1000.0))
        return sx, sy

    def _parse_action_json(self, text):
        raw = (text or "").strip()
        if not raw:
            return None

        try:
            return json.loads(raw)
        except Exception:
            pass

        try:
            repaired = repair_json(raw)
            return json.loads(repaired)
        except Exception:
            return None

    def _convert_action_coords(self, data):
        if not isinstance(data, dict):
            return data

        def convert_dict(d):
            if not isinstance(d, dict):
                return

            if (
                "x" in d and "y" in d
                and isinstance(d["x"], (int, float))
                and isinstance(d["y"], (int, float))
            ):
                d["x"], d["y"] = self._scale_xy(d["x"], d["y"])

            for kx, ky in [
                ("x1", "y1"),
                ("x2", "y2"),
                ("start_x", "start_y"),
                ("end_x", "end_y"),
            ]:
                if (
                    kx in d and ky in d
                    and isinstance(d[kx], (int, float))
                    and isinstance(d[ky], (int, float))
                ):
                    d[kx], d[ky] = self._scale_xy(d[kx], d[ky])

        convert_dict(data)
        convert_dict(data.get("parameters"))
        return data

    def call_llm(self, payload):
        last_content = ""

        for attempt in range(3):
            r = self.deepseek_client.chat.completions.create(
                model=self.model,
                messages=payload["messages"],
                max_tokens=max(payload["max_tokens"], 4000),
                temperature=payload["temperature"],
                top_p=payload["top_p"],
            )

            content = r.choices[0].message.content or ""
            last_content = content

            if not content.strip():
                print(
                    f"[DeepSeek] empty content, retry {attempt + 1}/3; "
                    f"finish_reason={r.choices[0].finish_reason}"
                )
                continue

            if self.generic_action_protocol and self.action_space == "pyautogui":
                envelope = self._parse_generic_action_envelope(content)
                if envelope is None:
                    print(
                        f"[DeepSeek] generic action protocol invalid, retry "
                        f"{attempt + 1}/3: {content!r}"
                    )
                    payload = dict(payload)
                    payload["messages"] = list(payload["messages"]) + [{
                        "role": "user",
                        "content": (
                        "上一条输出没有符合动作协议。请只输出一个 JSON 对象，必须包含："
                            "action_class、purpose、subtask、expected_change、progress、reason、action_code；"
                            "action_code 中只能包含一个 pyautogui 原子动作；"
                            "先填写说明，再提供动作代码。"
                        ),
                    }]
                    continue
                return self._format_generic_action_envelope(envelope)

            if getattr(self, "action_space", None) != "computer_13":
                return content

            data = self._parse_action_json(content)

            if data is None:
                print(
                    f"[DeepSeek] invalid JSON action, retry {attempt + 1}/3: "
                    f"{content!r}"
                )
                continue

            if not isinstance(data, dict):
                print(
                    f"[DeepSeek] action is not an object, retry {attempt + 1}/3: "
                    f"{content!r}"
                )
                continue

            action_type = data.get("action_type")

            if not isinstance(action_type, str):
                print(
                    f"[DeepSeek] missing action_type, retry {attempt + 1}/3: "
                    f"{content!r}"
                )
                continue

            # computer_13 uses uppercase action names
            action_type = action_type.upper()
            data["action_type"] = action_type

            if action_type not in VALID_COMPUTER13_ACTIONS:
                print(
                    f"[DeepSeek] invalid action_type={action_type!r}, "
                    f"retry {attempt + 1}/3"
                )
                continue

            data = self._convert_action_coords(data)
            return json.dumps(data, ensure_ascii=False)

        # Avoid returning malformed JSON into OSWorld parser.
        print(f"[DeepSeek] failed to produce valid action after 3 attempts: {last_content!r}")
        return '{"action_type":"WAIT"}'

    @staticmethod
    def _parse_generic_action_envelope(content):
        """Parse the pre-action intent envelope required by the generic layer."""
        raw = (content or "").strip()
        candidates = [raw]
        if "```" in raw:
            candidates.extend(repair_json(match) for match in re.findall(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL))
        for candidate in candidates:
            try:
                data = json.loads(candidate)
            except Exception:
                try:
                    data = json.loads(repair_json(candidate))
                except Exception:
                    continue
            if not isinstance(data, dict):
                continue

            def get(*keys):
                for key in keys:
                    value = data.get(key)
                    if value is not None:
                        return str(value).strip()
                return ""

            envelope = {
                "subgoal_id": get("subgoal_id", "子任务编号", "子目标编号", "SUBGOAL_ID"),
                "action_class": get("action_class", "动作性质", "ACTION_CLASS"),
                "purpose": get("purpose", "动作目的"),
                "subtask": get("subtask", "当前子任务"),
                "expected_change": get("expected_change", "预期界面变化", "预期变化"),
                "progress": get("progress", "是否推进任务", "是否推进"),
                "reason": get("reason", "推进理由", "理由"),
                "action_code": get("action_code", "动作代码", "action"),
            }
            if not all(envelope[key] for key in envelope):
                continue
            progress = envelope["progress"].lower()
            if progress.startswith(("是", "yes", "true", "能", "可以")):
                envelope["progress"] = "YES"
            elif progress.startswith(("否", "no", "false", "不能", "不可以")):
                envelope["progress"] = "NO"
            elif progress.startswith(("不确定", "uncertain", "未知")):
                envelope["progress"] = "UNCERTAIN"
            else:
                continue
            return envelope

        # DeepSeek sometimes follows the semantic protocol but emits the
        # fields as the already human-readable Chinese envelope followed by a
        # Python code block, instead of wrapping them in JSON.  Treating that
        # valid semantic form as a protocol error caused a second (and
        # occasionally third) API request for every GUI step.  Parse the
        # stable labels locally; do not ask the model to repeat the action.
        def labeled(label_patterns):
            pattern = r"(?im)^\s*(?:" + "|".join(label_patterns) + r")\s*[：:=]\s*(.+?)\s*$"
            match = re.search(pattern, raw)
            return match.group(1).strip() if match else ""

        subgoal_id = labeled(["SUBGOAL_ID", "子任务编号", "子目标编号"])
        action_class = labeled(["动作性质", "动作类型", "action_class", "ACTION_CLASS"])
        purpose = labeled(["动作目的", "purpose"])
        subtask = labeled(["当前子任务", "subtask"])
        expected_change = labeled(["预期界面变化", "预期变化", "expected_change"])
        progress = labeled(["是否推进任务", "是否推进", "progress"])
        reason = labeled(["推进理由", "理由", "reason"])
        code_match = re.search(r"```(?:python|py)?\s*(.*?)\s*```", raw, re.IGNORECASE | re.DOTALL)
        action_code = code_match.group(1).strip() if code_match else ""
        # ``reason`` is explanatory metadata rather than an execution
        # requirement.  Some valid DeepSeek responses omit that one label;
        # rejecting the whole action would create another API retry although
        # the target action is already present and parseable.
        if all((action_class, purpose, subtask, expected_change, progress, reason, action_code)):
            progress_lower = progress.lower()
            if progress_lower.startswith(("是", "yes", "true", "能", "可以")):
                progress = "YES"
            elif progress_lower.startswith(("否", "no", "false", "不能", "不可以")):
                progress = "NO"
            elif progress_lower.startswith(("不确定", "uncertain", "未知")):
                progress = "UNCERTAIN"
            else:
                progress = ""
            if progress:
                return {
                    "subgoal_id": subgoal_id,
                    "action_class": action_class,
                    "purpose": purpose,
                    "subtask": subtask,
                    "expected_change": expected_change,
                    "progress": progress,
                    "reason": reason,
                    "action_code": action_code,
                }
        return None

    @staticmethod
    def _format_generic_action_envelope(envelope):
        """Keep intent visible to the controller while exposing code to parser."""
        return (
            f"SUBGOAL_ID={envelope['subgoal_id']}\n"
            f"动作性质：{envelope['action_class']}\n"
            f"动作目的：{envelope['purpose']}\n"
            f"当前子任务：{envelope['subtask']}\n"
            f"预期界面变化：{envelope['expected_change']}\n"
            f"是否推进任务：{envelope['progress']}\n"
            f"推进理由：{envelope['reason']}\n"
            "```python\n"
            f"{envelope['action_code']}\n"
            "```"
        )
