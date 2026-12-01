"""CC Switch selection is shared by all roles and the sealed grader."""
import asyncio
import base64
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from config import cc_switch
from config.settings import Config
from core.grading import run_until_success
from desktop_env.evaluators import model_client
from desktop_env.evaluators.backends import BackendConfig, create_backend
from desktop_env.evaluators.metrics.llm_metrics import compare_text_with_llm
from experiments.longhorizon_osworld import codex_relay_backend as transport


REPO = Path(__file__).resolve().parents[1]
THIRD = ('model="third-model"\nmodel_reasoning_effort="medium"\n'
         'model_provider="custom"\n[model_providers.custom]\n'
         'base_url="https://third.invalid/v1"\nwire_api="responses"\n')
OFFICIAL = 'model="official-model"\nmodel_reasoning_effort="high"\n'


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr(os, 'environ', {})


def selection(tmp_path, monkeypatch, *, third=False):
    switch, codex = tmp_path / 'switch', tmp_path / 'codex'
    switch.mkdir()
    codex.mkdir()
    selected = 'third' if third else 'codex-official'
    (switch / 'settings.json').write_text(json.dumps({'currentProviderCodex': selected}))
    with sqlite3.connect(switch / 'cc-switch.db') as db:
        db.execute('CREATE TABLE providers (id, app_type, name, category, settings_config, is_current)')
        for provider, config, category in (
                ('codex-official', 'model="old-saved-model"', 'official'),
                ('third', THIRD, 'custom')):
            db.execute('INSERT INTO providers VALUES (?, ?, ?, ?, ?, ?)', (
                provider, 'codex', provider, category,
                json.dumps({'config': config, 'auth': {'OPENAI_API_KEY': 'saved-secret'}}),
                int(provider == selected)))
    (codex / 'config.toml').write_text(THIRD if third else OFFICIAL)
    (codex / 'auth.json').write_text(json.dumps(
        {'OPENAI_API_KEY': 'live-secret'} if third else
        {'auth_mode': 'chatgpt', 'tokens': {'access_token': 'login-secret'}}))
    monkeypatch.setenv('CC_SWITCH_HOME', str(switch))
    monkeypatch.setenv('CODEX_HOME', str(codex))
    return switch, codex


@pytest.mark.parametrize('third', [False, True])
def test_uses_active_config_and_never_exports_credentials(tmp_path, monkeypatch, third):
    switch, codex = selection(tmp_path, monkeypatch, third=third)
    files = [switch / 'cc-switch.db', switch / 'settings.json',
             codex / 'config.toml', codex / 'auth.json']
    before = [path.read_bytes() for path in files]
    route = cc_switch.resolve_route()
    assert route.kind == ('third_party_api' if third else 'official_chatgpt')
    assert route.model == ('third-model' if third else 'official-model')
    assert route.base_url == ('https://third.invalid/v1' if third else None)
    assert route.wire_api == 'responses'
    assert 'secret' not in json.dumps(route.metadata())
    assert before == [path.read_bytes() for path in files]


def test_official_api_authentication(tmp_path, monkeypatch):
    _, codex = selection(tmp_path, monkeypatch)
    (codex / 'auth.json').write_text(json.dumps({'OPENAI_API_KEY': 'official-secret'}))
    assert cc_switch.resolve_route().kind == 'official_api'


def test_selection_mismatch_fails_before_calls(tmp_path, monkeypatch):
    switch, _ = selection(tmp_path, monkeypatch)
    (switch / 'settings.json').write_text(json.dumps({'currentProviderCodex': 'third'}))
    with pytest.raises(ValueError, match='disagrees'):
        cc_switch.resolve_route()


@pytest.mark.parametrize('third', [False, True])
def test_unapplied_selection_fails(tmp_path, monkeypatch, third):
    _, codex = selection(tmp_path, monkeypatch, third=third)
    (codex / 'config.toml').write_text(OFFICIAL if third else THIRD)
    with pytest.raises(ValueError, match='live config|live Codex config'):
        cc_switch.resolve_route()


def test_runtime_selection_change_does_not_silently_redirect(tmp_path, monkeypatch):
    _, codex = selection(tmp_path, monkeypatch)
    cc_switch.configure_runtime(Config())
    (codex / 'config.toml').write_text(OFFICIAL.replace('official-model', 'different-model'))
    with pytest.raises(ValueError, match='changed during this run'):
        cc_switch.assert_active_route()


@pytest.mark.parametrize('third', [False, True])
def test_every_role_uses_selected_model_and_grader_ignores_old_options(tmp_path, monkeypatch, third):
    selection(tmp_path, monkeypatch, third=third)
    monkeypatch.setenv('OPENAI_API_KEY', 'obsolete-project-key')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://old.invalid/v1')
    monkeypatch.setenv('OSWORLD_EVAL_MODEL_BASE_URL', 'https://old.invalid/v1')
    cfg, metadata = cc_switch.configure_runtime(Config(verifier_model='old', vision_model='old'))
    for model in (cfg.model, cfg.verifier_model, cfg.vision_model,
                  os.environ['OSWORLD_USER_SIM_MODEL'], os.environ['OSWORLD_EVAL_MODEL_NAME']):
        assert model == metadata['model']
    assert os.environ['RSIAGENT_LLM_BACKEND'] == 'codex_relay'
    assert 'OSWORLD_EVAL_MODEL_BASE_URL' not in os.environ
    config = model_client._build_config(
        {'provider': 'openai', 'model': 'old', 'base_url': 'https://old.invalid/v1',
         'api_key': 'old-secret'}, default_provider='openai', default_model='gpt-old',
        default_api_key_env='OPENAI_API_KEY', default_max_tokens=10)
    assert (config.provider, config.model, config.base_url, config.api_key) == (
        'codex_relay', metadata['model'], None, '')
    assert config.extra['reasoning_effort'] == metadata['reasoning_effort']


@pytest.mark.parametrize('third', [False, True])
def test_selected_provider_requires_usable_auth(tmp_path, monkeypatch, third):
    _, codex = selection(tmp_path, monkeypatch, third=third)
    (codex / 'auth.json').write_text('{}')
    with pytest.raises(ValueError, match='authentication'):
        cc_switch.resolve_route()


def test_third_party_env_key_supported(tmp_path, monkeypatch):
    _, codex = selection(tmp_path, monkeypatch, third=True)
    (codex / 'auth.json').write_text('{}')
    (codex / 'config.toml').write_text(THIRD + 'env_key="CUSTOM_KEY"\n')
    monkeypatch.setenv('CUSTOM_KEY', 'custom-secret')
    assert cc_switch.resolve_route().kind == 'third_party_api'


@pytest.mark.parametrize('endpoint', ['https://user:secret@third.invalid/v1',
                                      'https://third.invalid/v1?key=secret'])
def test_credentials_in_endpoint_cannot_enter_artifacts(tmp_path, monkeypatch, endpoint):
    _, codex = selection(tmp_path, monkeypatch, third=True)
    (codex / 'config.toml').write_text(THIRD.replace('https://third.invalid/v1', endpoint))
    with pytest.raises(ValueError, match='embed credentials'):
        cc_switch.resolve_route()


def fake_transport(monkeypatch):
    instances = []
    class Relay:
        def __init__(self, **kwargs):
            self.kwargs, self.closed = kwargs, False
            instances.append(self)
        async def request(self, **kwargs):
            self.request_args = kwargs
            self.image_bytes = [path.read_bytes() for path in kwargs['image_paths']]
            return {'status': 'completed', 'text': 'YES'}
        def _close_sync(self):
            self.closed = True
    monkeypatch.setattr(transport, 'CodexRelayBackend', Relay)
    return instances


@pytest.mark.parametrize('in_loop', [False, True])
def test_sealed_grader_uses_separate_relay_and_exact_images(tmp_path, monkeypatch, in_loop):
    instances = fake_transport(monkeypatch)
    monkeypatch.setenv('OSWORLD_EVAL_RELAY_WORKSPACE', str(tmp_path / 'relay'))
    image = tmp_path / 'image.png'
    image.write_bytes(b'exact image bytes')
    backend = create_backend(BackendConfig('codex_relay', 'selected-model', '',
                                         extra={'reasoning_effort': 'medium'}))
    def call():
        return backend.generate('sealed criteria', [str(image)], system='strict rules')
    if in_loop:
        async def inside_loop():
            return call()
        result = asyncio.run(inside_loop())
    else:
        result = call()
    relay = instances[0]
    assert result == 'YES'
    assert relay.kwargs['workspace'] == tmp_path / 'relay/sealed_evaluator'
    assert relay.kwargs['disable_host_tools'] and relay.kwargs['disable_apps']
    assert relay.kwargs['model'] == 'selected-model'
    assert relay.request_args['role'] == 'sealed_evaluator'
    assert relay.request_args['prompt'] == 'strict rules\n\nsealed criteria'
    assert relay.image_bytes == [b'exact image bytes']
    assert relay.closed


def test_grader_chat_preserves_embedded_images(monkeypatch):
    instances = fake_transport(monkeypatch)
    image = b'embedded exact bytes'
    messages = [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Judge this'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' +
                                          base64.b64encode(image).decode()}}]}]
    original = json.dumps(messages)
    backend = create_backend(BackendConfig('codex_relay', 'test', ''))
    assert backend.chat(messages) == 'YES'
    assert instances[0].image_bytes == [image]
    assert json.dumps(messages) == original
    assert not instances[0].request_args['image_paths'][0].exists()


def test_metric_swallowed_403_rejects_partial_score_and_retries_only_grading(monkeypatch):
    monkeypatch.setenv('OSWORLD_EVAL_MODEL_PROVIDER', 'codex_relay')
    requests, failures = [], []
    class BalanceError(Exception):
        status_code = 403
    class Backend:
        def generate(self, *args, **kwargs):
            requests.append(1)
            if len(requests) == 1:
                raise BalanceError('INSUFFICIENT_BALANCE synthetic-secret')
            return 'YES'
    monkeypatch.setattr(model_client, 'create_backend', lambda cfg: Backend())
    attempts = []
    def evaluate():
        attempts.append(1)
        verdict = compare_text_with_llm('candidate already submitted')
        return {'score': 0.4 if verdict == 'FAIL' else 0.6}
    result = run_until_success(
        lambda: model_client.evaluate_with_model_guard(evaluate, on_failure=failures.append),
        sleep_fn=lambda _: None)
    assert result == {'score': 0.6}
    assert len(attempts) == 2
    assert failures == [{'evaluation_error': 'model_transport_failure',
                         'errors': [{'error_type': 'BalanceError', 'http_status': 403}]}]
    assert 'secret' not in json.dumps(failures)


def test_real_negative_verdict_is_accepted(monkeypatch):
    monkeypatch.setenv('OSWORLD_EVAL_MODEL_PROVIDER', 'codex_relay')
    monkeypatch.setattr(model_client, 'create_backend', lambda cfg:
                        SimpleNamespace(generate=lambda *a, **kw: 'NO'))
    assert model_client.evaluate_with_model_guard(
        lambda: compare_text_with_llm('incorrect submission')) == 'NO'


@pytest.mark.parametrize('launcher', ['launch_t007_relay_20261014.py', 'launch_t024_official.py'])
@pytest.mark.parametrize('third', [False, True])
def test_launchers_record_and_forward_current_route(tmp_path, monkeypatch, launcher, third):
    selection(tmp_path, monkeypatch, third=third)
    spec = importlib.util.spec_from_file_location('test_launcher', REPO / 'runtime_runs' / launcher)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / 'repo'
    (root / 'runtime_runs').mkdir(parents=True)
    if '007' in launcher:
        prior = root / 'runtime_runs/baseline_t049_official_gpt61_20261014_132522'
    else:
        prior = root / 'results/mam_comparisons/mam_t024_start_20261013_212224/online_mam_usersimrelay_retry1'
    prior.mkdir(parents=True)
    role = root / 'role.yaml'
    role.write_text('model: obsolete\nreasoning_effort: low\n')
    (prior / 'actor_config.yaml').write_text(
        'model: obsolete\nagentic_verifier_config: role.yaml\n'
        'escalation_agentic_verifier_config: role.yaml\n')
    monkeypatch.setattr(module, 'ROOT', root)
    monkeypatch.setattr(module, 'capacity', lambda: True)
    monkeypatch.setattr(module, 'port_group', lambda: 39100)
    monkeypatch.setattr(module, 'source_hash', lambda: 'test-source')
    captured = []
    def popen(command, **kwargs):
        captured.append((command, kwargs['env']))
        return SimpleNamespace(pid=12345)
    monkeypatch.setattr(module.subprocess, 'Popen', popen)
    monkeypatch.setattr(module.sys, 'argv', [launcher, '--arm', 'baseline'])
    module.main()
    command, env = captured[0]
    assert command[command.index('--backend') + 1] == 'cc_switch'
    assert env['RSIAGENT_LLM_BACKEND'] == 'cc_switch'
    assert json.loads(env['RSIAGENT_CC_SWITCH_ROUTE']) == cc_switch.resolve_route().metadata()
    manifest = json.loads(next((root / 'runtime_runs').glob('*ccswitch*/launch.json')).read_text())
    assert manifest['auth_type'] == ('third_party_api' if third else 'official_chatgpt')
    assert manifest['model'] == ('third-model' if third else 'official-model')
