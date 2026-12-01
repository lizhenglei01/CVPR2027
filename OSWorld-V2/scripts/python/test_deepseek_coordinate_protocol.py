"""Regression tests for DeepSeek's two OSWorld coordinate protocols."""

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("DEEPSEEK_API_KEY", "coordinate-protocol-test-key")

from mm_agents.deepseek_vanilla_agent import DeepSeekVanillaAgent


class _FakeCompletions:
    def __init__(self, content):
        self.content = content

    def create(self, **_kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content),
                    finish_reason="stop",
                )
            ]
        )


class _FakeClient:
    def __init__(self, content):
        self.chat = SimpleNamespace(completions=_FakeCompletions(content))


def _agent(action_space):
    return DeepSeekVanillaAgent(
        model="coordinate-protocol-test",
        action_space=action_space,
        observation_type="screenshot",
        max_tokens=100,
    )


def main():
    pyautogui_agent = _agent("pyautogui")
    pyautogui_agent.deepseek_client = _FakeClient(
        "```python\npyautogui.click(399, 380)\n```"
    )
    pixel_code = pyautogui_agent.call_llm({"messages": [], "max_tokens": 100, "temperature": 0.0, "top_p": 1.0})
    assert "pyautogui.click(399, 380)" in pixel_code

    computer_agent = _agent("computer_13")
    computer_agent.deepseek_client = _FakeClient(
        '{"action_type":"CLICK","x":399,"y":380}'
    )
    normalized_action = computer_agent.call_llm(
        {"messages": [], "max_tokens": 100, "temperature": 0.0, "top_p": 1.0}
    )
    assert '"x": 766' in normalized_action
    assert '"y": 410' in normalized_action

    print("DeepSeek coordinate protocol regression: PASS")


if __name__ == "__main__":
    sys.exit(main())
