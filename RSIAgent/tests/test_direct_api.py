"""Direct transport must preserve Relay inputs without launching app-server."""

import base64
import json
from types import SimpleNamespace

import pytest

from llm import client, direct_api


class FakeCompletion:
    def __init__(self, reply="{\"ok\":true}", error=None):
        self.reply = reply
        self.error = error
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=self.reply),
            )],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4),
        )


def configure(monkeypatch, tmp_path, completion):
    params = {}

    def fake_openai(**kwargs):
        params.update(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=completion))

    monkeypatch.setenv("RSIAGENT_LLM_BACKEND", "direct_api")
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("RSIAGENT_DIRECT_API_MODEL", "test-model")
    monkeypatch.setenv("RSIAGENT_DIRECT_API_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(client, "OpenAI", fake_openai)
    return params


def test_direct_api_preserves_history_images_and_logs_only_metadata(monkeypatch, tmp_path):
    completion = FakeCompletion()
    params = configure(monkeypatch, tmp_path, completion)
    png = b"\x89PNG\r\n\x1a\nimage bytes"
    history = [client.durable_user_message("previous look", png),
               {"role": "assistant", "content": "previous reply"}]

    result = client.chat("config-model", "system prompt", "current look",
                         history=history, image=png, json_object=True)

    assert result == '{"ok":true}'
    assert params["api_key"] == "test-secret-key"
    assert params["timeout"] == 180
    assert params["max_retries"] == 0
    request = completion.requests[0]
    assert request["model"] == "test-model"
    assert request["messages"][0] == {"role": "system", "content": "system prompt"}
    for item in (request["messages"][1], request["messages"][-1]):
        url = item["content"][1]["image_url"]["url"]
        assert base64.b64decode(url.partition(",")[2]) == png
    assert "Return one valid JSON object only." in request["messages"][-1]["content"][-1]["text"]
    assert client.provider_counts()["config-model"]["direct_api"] >= 1
    metric = (tmp_path / "direct_api/metrics.jsonl").read_text()
    assert json.loads(metric)["status"] == "completed"
    assert "test-secret-key" not in metric
    assert "system prompt" not in metric


def test_direct_api_missing_credentials_fails_before_request(monkeypatch, tmp_path):
    monkeypatch.setenv("RSIAGENT_LLM_BACKEND", "direct_api")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("RSIAGENT_DIRECT_API_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("RSIAGENT_DIRECT_API_MODEL", "test-model")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        client.chat("config-model", "system", "user")


def test_direct_api_can_read_existing_local_env_file(monkeypatch, tmp_path):
    env_file = tmp_path / "credentials.env"
    env_file.write_text("OPENAI_API_KEY=file-secret\nOPENAI_BASE_URL=https://example.invalid/v1\n")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("RSIAGENT_DIRECT_API_ENV_FILE", str(env_file))
    monkeypatch.setenv("RSIAGENT_DIRECT_API_MODEL", "test-model")
    key, url, model, _timeout = direct_api._settings()
    assert (key, url, model) == ("file-secret", "https://example.invalid/v1", "test-model")


def test_gpt61_high_uses_explicit_effort_and_completion_budget(monkeypatch, tmp_path):
    completion = FakeCompletion()
    configure(monkeypatch, tmp_path, completion)
    monkeypatch.setenv("RSIAGENT_DIRECT_API_MODEL", "gpt-6.1-sol")
    monkeypatch.setenv("RSIAGENT_DIRECT_API_REASONING_EFFORT", "high")
    client.chat("config-model", "system", "user", max_tokens=128)
    request = completion.requests[0]
    assert request["model"] == "gpt-6.1-sol"
    assert request["reasoning_effort"] == "high"
    assert request["max_completion_tokens"] == 128
    assert "max_tokens" not in request


def test_direct_api_timeout_is_recoverable_and_logged(monkeypatch, tmp_path):
    completion = FakeCompletion(error=TimeoutError("socket timed out"))
    configure(monkeypatch, tmp_path, completion)
    with pytest.raises(client.LLMTransportError) as raised:
        client.chat("config-model", "system", "user")
    assert raised.value.recoverable
    assert json.loads((tmp_path / "direct_api/metrics.jsonl").read_text())["error_type"] == "TimeoutError"
    assert "test-secret-key" not in str(raised.value)


def test_api_backend_uses_configured_key_name_and_keeps_role_histories_separate(monkeypatch, tmp_path):
    completion = FakeCompletion()
    params = configure(monkeypatch, tmp_path, completion)
    monkeypatch.setenv("RSIAGENT_LLM_BACKEND", "api")
    monkeypatch.setenv("RSIAGENT_API_KEY_ENV", "CUSTOM_GATEWAY_KEY")
    monkeypatch.setenv("CUSTOM_GATEWAY_KEY", "custom-secret")
    monkeypatch.setenv("RSIAGENT_API_MODEL", "gateway-model")
    monkeypatch.setenv("RSIAGENT_API_TOKEN_PARAMETER", "max_completion_tokens")
    monkeypatch.setenv("RSIAGENT_API_REASONING_EFFORT", "high")
    actor_history = [{"role": "assistant", "content": "actor-private"}]
    verifier_history = [{"role": "assistant", "content": "verifier-private"}]

    client.chat("actor-config", "actor system", "actor turn", history=actor_history)
    client.chat("verifier-config", "verifier system", "verifier turn", history=verifier_history)

    assert params["api_key"] == "custom-secret"
    assert [req["model"] for req in completion.requests] == ["gateway-model"] * 2
    assert completion.requests[0]["max_completion_tokens"] == 10000
    assert completion.requests[0]["reasoning_effort"] == "high"
    assert "verifier-private" not in str(completion.requests[0]["messages"])
    assert "actor-private" not in str(completion.requests[1]["messages"])
    assert client.provider_counts()["actor-config"]["api"] >= 1


def test_openrouter_default_ignores_openai_gateway_environment(monkeypatch):
    completion = FakeCompletion()
    client_params = {}

    def fake_openai(**kwargs):
        client_params.update(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=completion))

    monkeypatch.delenv("RSIAGENT_LLM_BACKEND", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "gateway-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/v1")
    monkeypatch.setattr(client, "OpenAI", fake_openai)
    monkeypatch.setattr(client, "_client", None)

    client.chat("router-model", "system", "user")

    assert client_params == {"base_url": "https://openrouter.ai/api/v1", "api_key": "router-secret"}
    assert completion.requests[0]["model"] == "router-model"


def test_api_empty_text_has_bounded_retry_and_no_fake_success(monkeypatch, tmp_path):
    completion = FakeCompletion(reply="")
    configure(monkeypatch, tmp_path, completion)
    monkeypatch.setattr(client.time, "sleep", lambda _: None)

    with pytest.raises(client.LLMTransportError) as raised:
        client.chat("config-model", "system", "user")

    assert len(completion.requests) == 4
    assert raised.value.recoverable
    metric = json.loads((tmp_path / "direct_api/metrics.jsonl").read_text())
    assert metric["status"] == "error"
    assert metric["error_type"] == "_EmptyCompletionError"


def test_api_bad_request_is_fatal_without_retry(monkeypatch, tmp_path):
    error = RuntimeError("unsupported parameter")
    error.status_code = 400
    completion = FakeCompletion(error=error)
    configure(monkeypatch, tmp_path, completion)

    with pytest.raises(client.LLMTransportError) as raised:
        client.chat("config-model", "system", "user")

    assert len(completion.requests) == 1
    assert not raised.value.recoverable
    assert raised.value.status_code == 400
