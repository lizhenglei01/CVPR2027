"""Bridge RSIAgent chat calls to the existing local Codex app-server relay.

RSIAgent keeps ownership of role prompts, explicit conversation history, and
image observations. Codex supplies model inference through the user's local
Codex login; no OpenRouter credential is read on this path.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import hashlib
import importlib.util
import inspect
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from config.runtime_paths import resolve_osworld_root
from llm.client import _request_messages


_lock = threading.RLock()
_backend = None
_backend_class = None
_states: dict[str, dict[str, Any]] = {}


def _relay_path() -> Path:
    configured = os.environ.get("RSIAGENT_CODEX_RELAY_BACKEND", "").strip()
    candidates = [Path(configured)] if configured else []
    osworld_root = os.environ.get("OSWORLD_ROOT", "").strip()
    if osworld_root:
        candidates.append(Path(osworld_root) / "experiments/longhorizon_osworld/codex_relay_backend.py")
    try:
        candidates.append(resolve_osworld_root() / "experiments/longhorizon_osworld/codex_relay_backend.py")
    except Exception:
        pass
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise RuntimeError(
        "Codex Relay backend not found. Set RSIAGENT_CODEX_RELAY_BACKEND to "
        "the existing codex_relay_backend.py path, or set OSWORLD_ROOT."
    )


def _load_backend_class():
    global _backend_class
    if _backend_class is not None:
        return _backend_class
    path = _relay_path()
    spec = importlib.util.spec_from_file_location("_rsi_codex_relay_backend", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Codex Relay backend: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _backend_class = module.CodexRelayBackend
    return _backend_class


def _get_backend():
    global _backend
    if os.environ.get("RSIAGENT_CC_SWITCH_ROUTE"):
        from config.cc_switch import assert_active_route
        assert_active_route()
    if _backend is not None:
        return _backend
    backend_class = _load_backend_class()
    # Use the installed Codex client by default. The old extended-context
    # app-server remains an explicit CODEX_RELAY_APP_SERVER_BINARY option;
    # silently selecting it can reject models supported by the current client.
    workspace = Path(os.environ.get(
        "RSIAGENT_CODEX_RELAY_WORKSPACE",
        str(Path.home() / ".cache/rsiagent/codex-relay"),
    )).expanduser().resolve()
    run_id = os.environ.get("RSIAGENT_RUN_ID", f"rsiagent_pid_{os.getpid()}")
    backend_kwargs = {
        "workspace": workspace,
        "run_id": run_id,
        # The local Codex account does not necessarily use the model selected
        # by the RSIAgent YAML/API path. Keep the relay target explicit.
        "model": os.environ.get("RSIAGENT_CODEX_MODEL") or "gpt-6.1-sol",
        "reasoning_effort": (
            os.environ.get("RSIAGENT_CODEX_REASONING_EFFORT") or "high"
        ),
        "role_timeout_seconds": float(os.environ.get("RSIAGENT_CODEX_TIMEOUT", "3600")),
        "max_role_turns": 10000,
        "max_process_turns": 100000,
    }
    if "process_env" in inspect.signature(backend_class).parameters:
        process_env = os.environ.copy()
        frozen_route = os.environ.get("RSIAGENT_CC_SWITCH_ROUTE")
        if frozen_route:
            import json
            if json.loads(frozen_route).get("kind") == "official_chatgpt":
                # An unrelated inherited CODEX_API_KEY takes precedence over
                # saved ChatGPT login in current clients. Respect the route
                # selected by CC Switch without changing the parent environment.
                process_env.pop("CODEX_API_KEY", None)
        backend_kwargs["process_env"] = process_env
    # The sibling OSWorld checkout has two compatible relay revisions.  Older
    # revisions expose this retry policy; newer ones own it internally.
    if "wait_on_transient_errors" in inspect.signature(backend_class).parameters:
        backend_kwargs["wait_on_transient_errors"] = True
    if "reasoning_effort" not in inspect.signature(backend_class).parameters:
        backend_kwargs.pop("reasoning_effort", None)
    _backend = backend_class(**backend_kwargs)
    stream_path = os.environ.get('RSIAGENT_CODEX_STREAM_PATH')
    if stream_path:
        from llm.relay_output import attach_output_recorder
        attach_output_recorder(_backend, stream_path,
                               int(os.environ.get('RSIAGENT_CODEX_OUTPUT_CHAR_LIMIT', '0')))
    return _backend


def _run(awaitable):
    """Run the async Codex adapter safely from RSIAgent's synchronous loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)

    result: list[Any] = []
    failure: list[BaseException] = []

    def worker() -> None:
        try:
            result.append(asyncio.run(awaitable))
        except BaseException as exc:  # propagate the original adapter error
            failure.append(exc)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join()
    if failure:
        raise failure[0]
    return result[0]


def _content_parts(content: Any) -> tuple[str, list[tuple[str, bytes]]]:
    text_parts: list[str] = []
    images: list[tuple[str, bytes]] = []
    if isinstance(content, str):
        return content, images
    if not isinstance(content, list):
        return str(content or ""), images
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            text_parts.append(str(part.get("text") or ""))
            continue
        if part.get("type") != "image_url":
            continue
        image_url = part.get("image_url")
        url = image_url.get("url") if isinstance(image_url, dict) else ""
        match = re.match(r"^data:(image/[A-Za-z0-9.+-]+);base64,(.*)$", str(url), re.DOTALL)
        if match:
            try:
                images.append((match.group(1), base64.b64decode(match.group(2), validate=True)))
            except (ValueError, base64.binascii.Error):
                continue
    return "\n".join(text_parts), images


def _serialize_delta(messages: list[dict[str, Any]], image_dir: Path) -> tuple[str, list[Path]]:
    blocks: list[str] = []
    image_paths: list[Path] = []
    for index, message in enumerate(messages):
        role = str(message.get("role") or "message").upper()
        text, images = _content_parts(message.get("content"))
        # OpenAI reasoning metadata is not part of the user-visible transcript and
        # Codex maintains its own reasoning state, so it is intentionally omitted.
        blocks.append(f"[{role}]\n{text}".rstrip())
        for image_index, (mime, data) in enumerate(images, start=1):
            suffix = ".jpg" if mime == "image/jpeg" else ".png"
            image_path = image_dir / f"message_{index:04d}_image_{image_index:02d}{suffix}"
            image_path.write_bytes(data)
            image_paths.append(image_path)
            blocks.append(f"[Image attachment {len(image_paths)} belongs to message {index}]")
    return "\n\n".join(blocks), image_paths


def chat(
    *,
    model: str,
    system: str,
    user: str,
    history: list | None = None,
    image=None,
    json_object: bool = False,
) -> str:
    """Return one model reply while preserving each RSIAgent role's Codex thread."""
    messages = _request_messages(system, user, history=history, image=image)
    session_key = hashlib.sha256(
        (str(model) + "\0" + str(system)).encode("utf-8", "replace")
    ).hexdigest()[:16]
    role = f"rsi_{session_key}"

    with _lock:
        state = _states.get(session_key)
        prefix_matches = bool(
            state
            and len(messages) >= len(state["messages"])
            and messages[:len(state["messages"])] == state["messages"]
        )
        backend = _get_backend()
        if state and not prefix_matches:
            _run(backend.rotate_role_session(role))
            state = None

        delta = messages[len(state["messages"]):] if state else messages
        if not delta:
            _run(backend.rotate_role_session(role))
            state = None
            delta = messages

        try:
            with tempfile.TemporaryDirectory(prefix="rsiagent_codex_images_") as temp_name:
                prompt, image_paths = _serialize_delta(delta, Path(temp_name))
                # A restarted app-server has lost every role thread. Restore
                # the full conversation, including durable image observations,
                # rather than sending only the latest incremental message.
                recovery_dir = Path(temp_name) / "recovery"
                recovery_dir.mkdir()
                recovery_prompt, recovery_images = _serialize_delta(messages, recovery_dir)
                if json_object:
                    prompt += "\n\nReturn one valid JSON object only."
                    recovery_prompt += "\n\nReturn one valid JSON object only."
                request_kwargs = {
                    "role": role,
                    "prompt": prompt,
                    "image_paths": image_paths,
                    "timeout_seconds": float(os.environ.get("RSIAGENT_CODEX_TIMEOUT", "3600")),
                }
                # Recovery context is available in the newer relay revision.  The
                # older sibling checkout reconstructs context in its own thread
                # state and rejects these optional keyword arguments.
                request_parameters = inspect.signature(backend.request).parameters
                if "recovery_prompt" in request_parameters:
                    request_kwargs["recovery_prompt"] = recovery_prompt
                if "recovery_image_paths" in request_parameters:
                    request_kwargs["recovery_image_paths"] = recovery_images
                response = _run(backend.request(**request_kwargs))
            if response.get("status") != "completed":
                raise RuntimeError(
                    f"Codex Relay returned status {response.get('status')!r}"
                )
            text = str(response.get("text") or "").strip()
            _states[session_key] = {
                "messages": messages + [{"role": "assistant", "content": text or "(empty reply)"}],
            }
            return text
        except Exception:
            _states.pop(session_key, None)
            raise


def close() -> None:
    """Close the local app-server cleanly when an RSIAgent process exits."""
    global _backend
    with _lock:
        if _backend is not None:
            try:
                # Avoid starting asyncio.to_thread while Python is tearing down
                # its executor from the atexit hook.
                _backend._close_sync()
            except Exception:
                pass
            finally:
                _backend = None
                _states.clear()


atexit.register(close)
