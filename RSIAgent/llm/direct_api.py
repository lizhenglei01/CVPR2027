"""Compatibility entrypoint for the unified API transport in :mod:`llm.client`."""

import os

from llm.client import _api_chat, _api_settings


def _settings():
    """Keep the settings probe used by existing direct_api integrations."""
    model = os.environ.get("RSIAGENT_DIRECT_API_MODEL", "").strip()
    return _api_settings(model)


def chat(*, model: str, system: str, user: str, history=None, image=None,
         json_object: bool = False, max_tokens: int = 10000) -> str:
    return _api_chat(model, system, user, backend="direct_api",
                     history=history, image=image, json_object=json_object,
                     max_tokens=max_tokens)
