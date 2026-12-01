from __future__ import annotations

from unittest.mock import patch

from desktop_env.user_simulator import LLMUserSimulator
from experiments.longhorizon_osworld.codex_relay_backend import CodexRelayBackend


def test_task007_uses_isolated_codex_relay_without_api_key(tmp_path):
    requests = []

    async def fake_request(self, **kwargs):
        requests.append((self, kwargs))
        return {"status": "completed", "text": "CS1503 only counts toward Elective VI."}

    with patch.dict("os.environ", {
        "WEBSITE_HOST_SUFFIX": "site.hku.icu",
        "OSWORLD_USER_SIM_RELAY_WORKSPACE": str(tmp_path),
        "OSWORLD_USER_SIM_PROVIDER": "codex_relay",
        "OSWORLD_USER_SIM_MODEL": "gpt-6-sol",
        "OSWORLD_USER_SIM_REASONING_EFFORT": "high",
    }), patch.object(CodexRelayBackend, "request", fake_request):
        from evaluation_examples.task_class.task_007 import Task007

        simulator = LLMUserSimulator(Task007.user_simulator)
        simulator.reset(Task007.instruction)
        answer = simulator.respond("Does CS1503 count toward Elective III?")
        simulator.close()

    backend, request = requests[0]
    assert answer == "CS1503 only counts toward Elective VI."
    assert backend.model == "gpt-6-sol"
    assert backend.reasoning_effort == "high"
    assert backend.disable_host_tools and backend.disable_apps
    assert request["role"] == "task_user_simulator"
    assert "CS1503" in request["prompt"]


def test_codex_relay_sends_reasoning_effort_on_turn(tmp_path):
    backend = CodexRelayBackend(
        workspace=tmp_path, run_id="user-simulator-test",
        model="gpt-6-sol", reasoning_effort="high",
    )
    seen = []
    backend._ensure_server = lambda timeout: None
    backend._ensure_role_thread = lambda role, timeout: "thread-1"

    def fake_protocol(method, params, timeout):
        seen.append((method, params))
        return {"turn": {"id": "turn-1"}}

    backend._request = fake_protocol
    backend._read_turn = lambda thread, turn, timeout: ("ok", True, 1.0)
    result = backend._request_sync("task_user_simulator", "Question", [], "req-1", 10)
    assert result["status"] == "completed"
    assert seen[0] == (
        "turn/start",
        {"threadId": "thread-1", "input": [{"type": "text", "text": "Question"}], "effort": "high"},
    )
