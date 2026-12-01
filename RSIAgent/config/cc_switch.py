"""Read CC Switch's active Codex route without exporting credentials."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import sqlite3
import tomllib
from urllib.parse import urlsplit


@dataclass(frozen=True)
class CodexRoute:
    provider_id: str
    provider_name: str
    kind: str
    model: str
    reasoning_effort: str
    model_provider: str
    base_url: str | None
    wire_api: str

    def metadata(self):
        return asdict(self)


def resolve_route(*, switch_home=None, codex_home=None) -> CodexRoute:
    switch = Path(switch_home or os.environ.get('CC_SWITCH_HOME', Path.home() / '.cc-switch'))
    codex = Path(codex_home or os.environ.get('CODEX_HOME', Path.home() / '.codex'))
    settings_path = switch / 'settings.json'
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    selected = settings.get('currentProviderCodex')
    with sqlite3.connect(f'file:{switch / "cc-switch.db"}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        current = db.execute(
            "SELECT id FROM providers WHERE app_type='codex' AND is_current=1"
        ).fetchall()
        if not selected:
            if len(current) != 1:
                raise ValueError('CC Switch must select exactly one Codex provider')
            selected = current[0]['id']
        elif current and (len(current) != 1 or current[0]['id'] != selected):
            raise ValueError('CC Switch Codex selection disagrees with its database')
        row = db.execute(
            "SELECT id,name,category,settings_config FROM providers WHERE app_type='codex' AND id=?",
            (selected,),
        ).fetchone()
    if row is None:
        raise ValueError('Selected CC Switch Codex provider does not exist')
    config = tomllib.loads((codex / 'config.toml').read_text())
    auth_path = codex / 'auth.json'
    auth = json.loads(auth_path.read_text()) if auth_path.exists() else {}
    model_provider = config.get('model_provider') or 'openai'
    live_provider = config.get('model_providers', {}).get(model_provider, {})
    base_url = live_provider.get('base_url')
    if base_url:
        parsed_url = urlsplit(base_url)
        if parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment:
            raise ValueError('Provider endpoint must not embed credentials or query parameters')
    official = row['category'] == 'official' or row['id'] == 'codex-official'
    if official:
        if model_provider != 'openai' or base_url:
            raise ValueError('CC Switch selects official Codex but its live config selects a custom endpoint')
        if auth.get('auth_mode') == 'chatgpt' and auth.get('tokens'):
            kind = 'official_chatgpt'
        elif auth.get('OPENAI_API_KEY') or os.environ.get('OPENAI_API_KEY'):
            kind = 'official_api'
        else:
            raise ValueError('Official Codex authentication is unavailable')
    else:
        saved = json.loads(row['settings_config'])
        saved_config = tomllib.loads(saved.get('config') or '')
        saved_name = saved_config.get('model_provider')
        expected = saved_config.get('model_providers', {}).get(saved_name, {})
        if not base_url or base_url.rstrip('/') != str(expected.get('base_url', '')).rstrip('/'):
            raise ValueError('CC Switch third-party selection has not been applied to the live Codex config')
        env_key = live_provider.get('env_key')
        if not (auth.get('OPENAI_API_KEY') or (env_key and os.environ.get(env_key))):
            raise ValueError('Selected third-party Codex authentication is unavailable')
        kind = 'third_party_api'
    model = config.get('model')
    if not isinstance(model, str) or not model.strip():
        raise ValueError('Active Codex config must specify a model')
    return CodexRoute(row['id'], row['name'], kind, model,
                      config.get('model_reasoning_effort') or 'high', model_provider,
                      base_url, live_provider.get('wire_api') or 'responses')


def assert_active_route():
    """A running experiment must not silently switch providers after restart."""
    frozen = os.environ.get('RSIAGENT_CC_SWITCH_ROUTE')
    if frozen and json.loads(frozen) != resolve_route().metadata():
        raise ValueError('CC Switch route changed during this run; start a new run with the new selection')


def configure_runtime(cfg, *, environment=None, route=None):
    env = os.environ if environment is None else environment
    route = route or resolve_route()
    # Codex Relay already supports both ChatGPT login and CC Switch's custom
    # Responses providers. Preserve that provider's wire API and authentication;
    # do not reinterpret it as a legacy chat/completions endpoint.
    env.update({
        'RSIAGENT_LLM_BACKEND': 'codex_relay',
        'RSIAGENT_CODEX_MODEL': route.model,
        'RSIAGENT_CODEX_REASONING_EFFORT': route.reasoning_effort,
        'RSIAGENT_CC_SWITCH_ROUTE': json.dumps(route.metadata()),
        'OSWORLD_USER_SIM_PROVIDER': 'codex_relay',
        'OSWORLD_USER_SIM_MODEL': route.model,
        'OSWORLD_USER_SIM_REASONING_EFFORT': route.reasoning_effort,
        'OSWORLD_EVAL_MODEL_PROVIDER': 'codex_relay',
        'OSWORLD_EVAL_MODEL_NAME': route.model,
        'OSWORLD_EVAL_MODEL_REASONING_EFFORT': route.reasoning_effort,
        'CODEX_RELAY_DISABLE_HOST_TOOLS': '1',
        'CODEX_RELAY_DISABLE_APPS': '1',
    })
    for key in ('OSWORLD_EVAL_MODEL_API_KEY', 'OSWORLD_EVAL_MODEL_API_KEY_ENV',
                'OSWORLD_EVAL_MODEL_BASE_URL', 'OSWORLD_USER_SIM_API_KEY',
                'OSWORLD_USER_SIM_API_KEY_ENV', 'OSWORLD_USER_SIM_BASE_URL'):
        env.pop(key, None)
    values = {'model': route.model, 'reasoning_effort': route.reasoning_effort}
    for name in ('verifier_model', 'vision_model', 'escalation_model'):
        if getattr(cfg, name, '') and getattr(cfg, name) != 'self':
            values[name] = route.model
    return replace(cfg, **values), route.metadata()
