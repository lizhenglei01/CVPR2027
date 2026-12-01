"""LLM transport for OpenRouter, a configured API, or Codex Relay.

RSIAgent remains a code-as-policy agent. Native Look attachments are transported as
exact image bytes and retained losslessly in the internal transcript so later turns
and recovered processes receive the same observations. Set
``RSIAGENT_LLM_BACKEND=codex_relay`` to use the local Codex login without an API key.
Use ``RSIAGENT_LLM_BACKEND=api`` for an explicit API-key transport.
``direct_api`` remains an alias for existing runs.
"""
import base64
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
import time

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI

from config.runtime_paths import resolve_env_file, resolve_osworld_root
from llm.usage import measured_request


def _api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "")
    if not k:
        src = resolve_env_file()
        try:
            with src.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("OPENROUTER_API_KEY="):
                        k = line.split("=", 1)[1].strip()
                        break
        except FileNotFoundError:
            pass
    return k


_client = None
# Phase1 branches and delegated eyes issue completions concurrently. The next
# pop must retrieve this execution thread's response, never another branch's.
_LAST_REASONING = threading.local()
_PROVIDER_COUNTS = {}              # model -> provider -> successful response count

# Internal transcript field for exact image bytes that a native-sighted agent has
# already received. The field is deliberately separate from ``content`` so existing
# text-history consumers and recovery validators keep their simple contract. ``chat``
# removes this private field and reconstructs an ordinary OpenAI multimodal message at
# the wire boundary. Transcripts therefore remain JSON-safe and lossless across turns
# and process recovery without asking the agent to summarize what it saw.
DURABLE_IMAGES_FIELD = "_rsiagent_images"


def _image_mime(data: bytes) -> str:
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    # Look preparation normally emits PNG/JPEG. Preserve the old PNG fallback for
    # an uncommon provider-supported payload whose signature is not recognized.
    return "image/png"


def _image_list(image) -> list[bytes]:
    if image is None:
        return []
    values = image if isinstance(image, list) else [image]
    out = []
    for value in values:
        if isinstance(value, str):
            # A few transport tests historically use a short string as fake bytes.
            value = value.encode("utf-8")
        if isinstance(value, (bytearray, memoryview)):
            value = bytes(value)
        if not isinstance(value, bytes):
            raise TypeError("image attachments must be bytes or a list of bytes")
        out.append(value)
    return out


def durable_user_message(content: str, image=None) -> dict:
    """Build a JSON-safe transcript message for one successfully sent user turn.

    Images are stored in full, without resizing, truncation, OCR, or interpretation.
    A digest makes the archived bytes auditable; it does not select or rank evidence.
    """
    message = {"role": "user", "content": content}
    attachments = []
    for data in _image_list(image):
        attachments.append({
            "mime_type": _image_mime(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "data": base64.b64encode(data).decode("ascii"),
        })
    if attachments:
        message[DURABLE_IMAGES_FIELD] = attachments
    return message


def has_durable_images(message: dict) -> bool:
    return bool(isinstance(message, dict)
                and message.get(DURABLE_IMAGES_FIELD))


def durable_images(message: dict) -> list[dict]:
    """Return copied, schema-valid durable attachments from an internal message."""
    values = (message.get(DURABLE_IMAGES_FIELD, [])
              if isinstance(message, dict) else [])
    out = []
    for item in values if isinstance(values, list) else []:
        if not isinstance(item, dict):
            continue
        mime = item.get("mime_type")
        data = item.get("data")
        if isinstance(mime, str) and isinstance(data, str):
            copied = {"mime_type": mime, "data": data}
            if isinstance(item.get("sha256"), str):
                copied["sha256"] = item["sha256"]
            out.append(copied)
    return out


def with_durable_images(message: dict, attachments) -> dict:
    """Copy ``message`` and attach deduplicated archived observations."""
    result = dict(message)
    merged = []
    seen = set()
    for source in (durable_images(message), list(attachments or [])):
        for item in source:
            key = item.get("sha256") or (item.get("mime_type"), item.get("data"))
            if key in seen:
                continue
            seen.add(key)
            merged.append(dict(item))
    if merged:
        result[DURABLE_IMAGES_FIELD] = merged
    else:
        result.pop(DURABLE_IMAGES_FIELD, None)
    return result


def _wire_message(message: dict) -> dict:
    """Translate one internal history message into the provider wire schema."""
    result = dict(message)
    attachments = durable_images(result)
    result.pop(DURABLE_IMAGES_FIELD, None)
    if attachments:
        text = result.get("content", "")
        if not isinstance(text, str):
            raise TypeError("durable image history requires textual user content")
        parts = [{"type": "text", "text": text}]
        for item in attachments:
            parts.append({
                "type": "image_url",
                "image_url": {
                    "url": (f"data:{item['mime_type']};base64,"
                            f"{item['data']}")
                },
            })
        result["content"] = parts
    return result


def _request_messages(system: str, user: str, history=None, image=None) -> list:
    """Construct the provider request, rehydrating every durable observation."""
    messages = [{"role": "system", "content": system}]
    if history:
        messages.extend(_wire_message(message) for message in history)
    messages.append(_wire_message(durable_user_message(user, image)))
    return messages


class LLMTransportError(RuntimeError):
    """A completion request failed before an agent reply existed.

    ``recoverable`` means an external-state change or provider recovery can make the
    exact same request valid later.  Agent runtimes pause on those failures without
    manufacturing an empty assistant message.  Non-recoverable request/configuration
    errors remain ordinary exceptions so a bad experiment cannot wait forever.
    """

    def __init__(self, model: str, cause: Exception, *, recoverable: bool,
                 status_code: int = None, detail: str = ""):
        self.model = model
        self.cause = cause
        self.recoverable = bool(recoverable)
        self.status_code = status_code
        self.detail = detail
        status = f" HTTP {status_code}" if status_code is not None else ""
        suffix = f"{status}: {detail}" if detail else status
        super().__init__(f"{model} transport failure{suffix}")


class _CompletionResponseError(ValueError):
    """A successful HTTP exchange contained an error or no completion.

    OpenRouter can send an error envelope after committing HTTP 200. Preserve
    that envelope and generation ID; its embedded code drives the same retry
    policy as ordinary HTTP errors. An unclassified empty response stays
    retryable, since it does not establish a malformed request.
    """

    def __init__(self, response):
        error = getattr(response, "error", None)
        self.body = {"id": getattr(response, "id", None),
                     "provider": getattr(response, "provider", None),
                     "error": error}
        value = error.get("code") if isinstance(error, dict) else None
        try:
            code = int(value)
        except (TypeError, ValueError):
            code = None
        self.status_code = code if code is not None and 400 <= code <= 599 else None
        super().__init__("response contained a provider error" if error
                         else "response had no choices")


class _EmptyCompletionError(ValueError):
    """The provider completed the request without usable assistant text."""


class _TruncatedCompletionError(ValueError):
    """The configured output budget was exhausted; retry needs a new budget."""


def _status_code(exc) -> int:
    """Best-effort status extraction across OpenAI SDK exception versions."""
    value = getattr(exc, "status_code", None)
    if value is None:
        value = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _recoverable_transport(exc) -> bool:
    """Whether retrying the unchanged request later can reasonably succeed."""
    status = _status_code(exc)
    if status is None:
        # Do not turn a local programming/configuration error (for example a bad SDK
        # keyword raising TypeError) into an infinite infrastructure wait. The SDK's
        # connection/API family, ordinary socket failures, and our explicit malformed
        # response sentinel are the status-less conditions retrying can repair.
        return (isinstance(exc, (_CompletionResponseError,
                                 _EmptyCompletionError,
                                 APIConnectionError, APITimeoutError, APIError,
                                 ConnectionError, TimeoutError))
                or (isinstance(exc, ValueError)
                    and str(exc) == "response had no choices"))
    if status in {401, 402, 403, 408, 409, 425, 429}:
        return True
    if 500 <= status <= 599:
        return True
    # 400/404/405/422 generally identify a bad model slug, unsupported parameter,
    # or malformed request. Pausing cannot repair the unchanged request.
    return False


def reset_provider_counts() -> None:
    """Reset per-process routing provenance before one benchmark task starts."""
    _PROVIDER_COUNTS.clear()


def provider_counts() -> dict:
    """Return a JSON-safe snapshot of providers observed in successful responses."""
    return {model: dict(counts) for model, counts in _PROVIDER_COUNTS.items()}


def pop_last_reasoning() -> str:
    """Return-and-clear the thinking channel of the last chat() call. The official
    K3 protocol: 'add the COMPLETE assistant message to the next request. Do not
    keep only content' — the loop re-attaches this to history when
    cfg.reasoning_in_history is set."""
    r = getattr(_LAST_REASONING, "value", "")
    _LAST_REASONING.value = ""
    return r


def _c() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=_api_key())
    return _client


_API_METRICS_LOCK = threading.Lock()


def _api_setting(name: str, legacy: str = "", default: str = "") -> str:
    """Read an API-only setting, with the old direct_api spelling as fallback."""
    return (os.environ.get(name) or (os.environ.get(legacy) if legacy else None)
            or default).strip()


def _api_settings(model: str) -> tuple[str, str, str, float]:
    """Resolve credentials only after the API backend was explicitly selected."""
    env_path = _api_setting(
        "RSIAGENT_API_ENV_FILE", "RSIAGENT_DIRECT_API_ENV_FILE",
        str(resolve_osworld_root() / ".env"),
    )
    file_values = {}
    try:
        for line in Path(env_path).expanduser().read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            if sep:
                file_values[name.strip()] = value.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    key_name = _api_setting("RSIAGENT_API_KEY_ENV", default="OPENAI_API_KEY")
    key = _api_setting("RSIAGENT_API_KEY") or os.environ.get(key_name) or file_values.get(key_name, "")
    base_url = (_api_setting("RSIAGENT_API_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or file_values.get("OPENAI_BASE_URL", ""))
    api_model = _api_setting("RSIAGENT_API_MODEL", "RSIAGENT_DIRECT_API_MODEL", model)
    timeout = float(_api_setting("RSIAGENT_API_TIMEOUT", "RSIAGENT_DIRECT_API_TIMEOUT", "180"))
    if not key:
        raise RuntimeError(f"api backend requires {key_name} (environment or configured env file)")
    if not base_url:
        raise RuntimeError("api backend requires RSIAGENT_API_BASE_URL or OPENAI_BASE_URL")
    if not api_model:
        raise RuntimeError("api backend requires a model")
    if timeout <= 0:
        raise ValueError("RSIAGENT_API_TIMEOUT must be positive")
    return key, base_url, api_model, timeout


def _api_metric(record: dict, backend: str) -> None:
    workspace = _api_setting("RSIAGENT_API_WORKSPACE", "RSIAGENT_DIRECT_API_WORKSPACE")
    if not workspace:
        return
    path = Path(workspace).expanduser() / backend / "metrics.jsonl"
    try:
        with _API_METRICS_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        logging.getLogger("rsiagent.llm").warning("Could not write API timing metric")


def _api_chat(model: str, system: str, user: str, *, backend: str,
              max_tokens: int, history=None, image=None,
              json_object: bool = False) -> str:
    """Use the shared transcript and error policy for an OpenAI-compatible API."""
    key, base_url, api_model, timeout = _api_settings(model)
    messages = _request_messages(system, user, history=history, image=image)
    json_mode = _api_setting("RSIAGENT_API_JSON_MODE", default="instruction")
    if json_mode not in {"instruction", "response_format"}:
        raise ValueError("RSIAGENT_API_JSON_MODE must be instruction or response_format")
    if json_object and json_mode == "instruction":
        instruction = "\n\nReturn one valid JSON object only."
        content = messages[-1]["content"]
        if isinstance(content, str):
            messages[-1]["content"] = content + instruction
        else:
            messages[-1]["content"] = [*content, {"type": "text", "text": instruction}]
    token_parameter = _api_setting("RSIAGENT_API_TOKEN_PARAMETER", default="auto")
    if token_parameter == "auto":
        token_parameter = "max_completion_tokens" if api_model.startswith("gpt-6") else "max_tokens"
    if token_parameter not in {"max_tokens", "max_completion_tokens"}:
        raise ValueError("RSIAGENT_API_TOKEN_PARAMETER must be auto, max_tokens, or max_completion_tokens")
    request = {"model": api_model, "messages": messages, token_parameter: max_tokens}
    effort = _api_setting("RSIAGENT_API_REASONING_EFFORT", "RSIAGENT_DIRECT_API_REASONING_EFFORT")
    if effort:
        request["reasoning_effort"] = effort
    if json_object and json_mode == "response_format":
        request["response_format"] = {"type": "json_object"}
    metric = {
        "model": api_model, "source_model": model, "message_count": len(messages),
        "image_count": sum(1 for msg in messages if isinstance(msg.get("content"), list)
                           for part in msg["content"] if part.get("type") == "image_url"),
        "timeout_seconds": timeout,
    }
    started = time.monotonic()
    _LAST_REASONING.value = ""
    try:
        api_client = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=0)
        for attempt in range(4):
            try:
                response = measured_request(
                    lambda: api_client.chat.completions.create(**request), model, "api")
                if getattr(response, "error", None) or not getattr(response, "choices", None):
                    raise _CompletionResponseError(response)
                choice = response.choices[0]
                content = getattr(choice.message, "content", None)
                if getattr(choice, "finish_reason", None) == "length":
                    raise _TruncatedCompletionError("response truncated at token limit")
                if not isinstance(content, str) or not content.strip():
                    raise _EmptyCompletionError("response had no text")
                usage = getattr(response, "usage", None)
                metric.update(status="completed", finish_reason=getattr(choice, "finish_reason", None),
                              input_tokens=getattr(usage, "prompt_tokens", None),
                              output_tokens=getattr(usage, "completion_tokens", None))
                counts = _PROVIDER_COUNTS.setdefault(model, {})
                counts[backend] = counts.get(backend, 0) + 1
                return content.strip()
            except Exception as exc:
                recoverable = _recoverable_transport(exc)
                if not recoverable or attempt == 3:
                    status = _status_code(exc)
                    metric.update(status="error", error_type=type(exc).__name__, http_status=status)
                    raise LLMTransportError(
                        api_model, exc, recoverable=recoverable, status_code=status,
                        detail=type(exc).__name__,
                    ) from exc
                logging.getLogger("rsiagent.llm").warning(
                    "%s API request failed (%s); retry %d", api_model,
                    type(exc).__name__, attempt + 1)
                time.sleep(2 * (attempt + 1))
    finally:
        metric["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
        _api_metric(metric, backend)


def chat(model: str, system: str, user: str,
         max_tokens: int = 10000, temperature: float = 0.0,
         reasoning_effort: str = None, history: list = None,
         image=None, reasoning_max_tokens: int = 0, top_p: float = -1.0,
         provider_order=None, provider_allow_fallbacks: bool = True,
         provider_require_parameters: bool = False,
         json_object: bool = False) -> str:
    """One chat completion. ``history`` is the growing conversation (working memory —
    dropping it was anchor's biggest bug). ``image`` (png/jpg bytes, or a LIST of
    them — v13 auto-tiling attaches an overview plus native-resolution tiles) rides
    the current call. Callers record that exact attachment with
    :func:`durable_user_message`, allowing later calls and process recovery to see the
    same pixels without an agent-authored transcription. ``reasoning_effort`` is
    passed to the provider: "none" DISABLES reasoning where the model supports that;
    effort GRADATIONS (including model-specific ``max``) are honored by some models but
    IGNORED by MiniMax-M3 (verified 2026-07-06: low==high, M3 scales reasoning with
    problem difficulty, not the knob). GLM-5.3 does not support disabling thinking, so
    its truncation recovery uses ``low``. None omits the field. ``provider_order`` is
    an optional OpenRouter route preference; when present, it is never silently dropped
    after an API error because that would change the frozen experiment mid-run."""
    backend = os.environ.get("RSIAGENT_LLM_BACKEND", "openrouter").strip().lower()
    if backend == "codex_relay":
        from llm.codex_relay import chat as codex_chat

        result = measured_request(lambda: codex_chat(
            model=model,
            system=system,
            user=user,
            history=history,
            image=image,
            json_object=json_object,
        ), model, "codex_relay")
        _LAST_REASONING.value = ""
        counts = _PROVIDER_COUNTS.setdefault(model, {})
        counts["codex_relay"] = counts.get("codex_relay", 0) + 1
        return result
    if backend in {"api", "direct_api"}:
        return _api_chat(model, system, user, backend=backend,
                         history=history, image=image, json_object=json_object,
                         max_tokens=max_tokens)
    if backend != "openrouter":
        raise ValueError(f"Unknown RSIAGENT_LLM_BACKEND: {backend!r}")
    messages = _request_messages(system, user, history=history, image=image)
    kwargs = {}
    if json_object:
        kwargs["response_format"] = {"type": "json_object"}
    if top_p is not None and top_p >= 0:
        kwargs["top_p"] = float(top_p)             # pinned explicitly (K3 report:
        #                                            "temperature = 1.0 and top-p = 1.0").
        #                                            -1 omits the field -> provider
        #                                            default, byte-identical to every
        #                                            run before 2026-08-09.
    extra_body = {}
    if reasoning_effort:
        extra_body["reasoning"] = ({"enabled": False} if reasoning_effort == "none"
                                   else {"effort": reasoning_effort})  # effort inert on M3
    elif reasoning_max_tokens:                     # v37 (: MAX reasoning, accuracy-only):
        extra_body["reasoning"] = {"max_tokens": int(reasoning_max_tokens)}
        # k3: reasoning is MANDATORY (enabled:false -> 400); depth IS tunable — this caps
        # thinking high instead of disabling. 0 = omit (GLM/M3 requests byte-identical).
    order = provider_order
    if isinstance(order, str):
        order = [part.strip() for part in order.split(",") if part.strip()]
    elif order:
        order = list(order)
    else:
        order = []
    if order:
        extra_body["provider"] = {
            "order": order,
            "allow_fallbacks": bool(provider_allow_fallbacks),
            "require_parameters": bool(provider_require_parameters),
        }
    if extra_body:
        kwargs["extra_body"] = extra_body
    log = logging.getLogger("rsiagent.llm")
    resp = None
    for attempt in range(4):                       # robust to TRANSIENT API errors (non-JSON body,
        try:                                       # 5xx, rate-limit): a flaky response must not kill a run
            resp = measured_request(
                lambda: _c().chat.completions.create(model=model, messages=messages,
                    max_tokens=max_tokens, temperature=temperature, **kwargs), model, "openrouter")
            if (getattr(resp, "error", None)
                    or not getattr(resp, "choices", None)):
                raise _CompletionResponseError(resp)
            break
        except Exception as e:                     # noqa: BLE001
            name = type(e).__name__
            if isinstance(e, _CompletionResponseError):
                error = e.body.get("error")
                metadata = error.get("metadata") if isinstance(error, dict) else None
                log.warning("%s completion response failure: id=%s provider=%s "
                            "embedded_code=%s error_type=%s", model,
                            e.body["id"], e.body["provider"], e.status_code,
                            metadata.get("error_type") if isinstance(metadata, dict) else None)
            if kwargs and not order and not isinstance(e, _CompletionResponseError):
                # A returned error/empty completion is not evidence that optional
                # fields are unsupported. Preserve the exact request on its retry.
                log.warning("%s erred with optional request fields (%s); dropping them "
                            "and retrying", model, name)
                kwargs = {}
                continue
            body = getattr(e, "body", None)        # v35.1: surface the provider's actual
            detail = f" body={str(body)[:300]}" if body else ""  # complaint — a 400's
            if attempt == 3:                       # class name alone hides the cause
                status = _status_code(e)
                recoverable = _recoverable_transport(e)
                log.warning("%s failed after retries (%s)%s; raising %s transport "
                            "failure (no agent turn created)", model, name, detail,
                            "recoverable" if recoverable else "fatal")
                raise LLMTransportError(
                    model, e, recoverable=recoverable, status_code=status,
                    detail=str(body)[:300] if body else name) from e
            log.warning("%s API error (%s)%s; retry %d after backoff", model, name, detail,
                        attempt + 1)
            time.sleep(2 * (attempt + 1))
    if resp is None or not getattr(resp, "choices", None):
        # Defensive fallback: the retry loop above should already have raised.
        cause = ValueError("response had no choices after retries")
        raise LLMTransportError(model, cause, recoverable=True,
                                detail=str(cause)) from cause
    provider = _response_provider(resp)
    model_counts = _PROVIDER_COUNTS.setdefault(model, {})
    model_counts[provider] = model_counts.get(provider, 0) + 1
    log.info("%s provider: %s", model, provider)
    u = getattr(resp, "usage", None)               # v35.1 observability: per-call token
    if u is not None:                              # usage — cross-model context-compression
        det = getattr(u, "completion_tokens_details", None)   # parity is uninspectable
        rt = getattr(det, "reasoning_tokens", None) if det else None  # without it
        log.info("%s usage: in=%s out=%s%s", model,
                 getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None),
                 f" reasoning={rt}" if rt is not None else "")
    choice = resp.choices[0]
    truncated = getattr(choice, "finish_reason", None) == "length"
    txt = choice.message.content or ""
    native_calls = getattr(choice.message, "tool_calls", None) or []
    if native_calls:
        # RSIAgent requests text JSON actions, not native provider tools. Surface this
        # protocol drift explicitly instead of misdiagnosing an empty content field
        # as an ordinary decoder dry turn. Never execute an unsolicited native call.
        names = []
        for call in native_calls:
            function = getattr(call, "function", None)
            names.append(str(getattr(function, "name", "unknown")))
        log.warning("%s returned %d unsolicited native tool call(s) (%s); "
                    "they were recorded as transport drift and not executed",
                    model, len(native_calls), ", ".join(names))
    # Keep the thinking channel, including empty-content turns, associated with
    # this caller until its own run loop appends the complete assistant message.
    _LAST_REASONING.value = getattr(choice.message, "reasoning", None) or ""
    if not txt.strip() and not truncated:          # v36.1: EMPTY-AT-STOP — the model ended
        rsn = getattr(choice.message, "reasoning", None) or ""   # its turn inside the hidden
        if rsn:                                    # channel. Log the tail for diagnosis
            log.warning("%s empty content at stop — reasoning tail: %r",   # (never execute
                        model, rsn[-300:])         # thinking; it holds rejected candidates)
    cut = txt.rfind("</think>")               # drop inlined thinking from thinking models
    if cut >= 0:
        txt = txt[cut + len("</think>"):]
    txt = txt.strip()
    mandatory_reasoning = _reasoning_cannot_disable(model)
    retry_ceiling = 131072 if mandatory_reasoning else 40000
    if truncated and max_tokens < retry_ceiling and (not txt or _looks_cut(txt)):
        # TOKEN-LIMIT TRUNCATION: the reply hit the length cap with either NO visible
        # text (hidden reasoning ate the budget) or a program CUT MID-STREAM (its JSON
        # action never closed). A same-budget retry truncates identically — retry once
        # with a larger budget and cheaper reasoning. GLM-5.3 and Kimi K3 cannot
        # disable thinking, so they retry at their supported ``low`` effort up to a
        # 131072-token recovery ceiling; reasoning-optional models preserve the
        # reasoning-off recovery. (v16 extends the
        # v8.5 empty-reply retry to non-empty cut-off programs: one run wasted ~50 turns resubmitting a
        # program severed at the same byte.)
        why = "empty reply" if not txt else "program cut mid-stream"
        retry_tokens = (min(max_tokens * 2, retry_ceiling)
                        if mandatory_reasoning else max_tokens * 2)
        retry_effort = "low" if mandatory_reasoning else "none"
        log.warning("%s truncated (%s at %d tokens) — retrying with %d + reasoning %s",
                    model, why, max_tokens, retry_tokens, retry_effort)
        return chat(model, system, user, max_tokens=retry_tokens,
                    temperature=temperature, reasoning_effort=retry_effort,
                    history=history, image=image,
                    reasoning_max_tokens=reasoning_max_tokens, top_p=top_p,
                    provider_order=order,
                    provider_allow_fallbacks=provider_allow_fallbacks,
                    provider_require_parameters=provider_require_parameters,
                    json_object=json_object)
    if truncated:
        log.warning("%s hit the token limit; output may be cut", model)
    return txt


def _is_glm53(model: str) -> bool:
    """True for the canonical GLM-5.3 slug and dated/variant descendants."""
    return model == "z-ai/glm-5.3" or model.startswith("z-ai/glm-5.3-")


def _reasoning_cannot_disable(model: str) -> bool:
    """Models in this harness whose APIs reject ``reasoning.enabled=false``."""
    return _is_glm53(model) or model == "moonshotai/kimi-k3" \
        or model.startswith("moonshotai/kimi-k3-")


def _response_provider(resp) -> str:
    """Extract OpenRouter's provider provenance without depending on SDK version."""
    value = getattr(resp, "provider", None)
    if not value:
        extra = getattr(resp, "model_extra", None)
        if isinstance(extra, dict):
            value = extra.get("provider") or extra.get("provider_name")
    if not value:
        try:
            dumped = resp.model_dump()
        except (AttributeError, TypeError):
            dumped = {}
        if isinstance(dumped, dict):
            value = dumped.get("provider") or dumped.get("provider_name")
    return str(value or "<unreported>")


def _looks_cut(txt: str) -> bool:
    """A truncated reply whose JSON action never closed — more open braces/brackets
    than close in the tail — is a program severed mid-stream, worth one bigger retry."""
    tail = txt[-6000:]
    return tail.count("{") + tail.count("[") > tail.count("}") + tail.count("]")


def json_values(text: str) -> list:
    """Every balanced top-level JSON value in ``text``, in order (tolerant of prose,
    markdown fences, and draft-then-correct replies)."""
    dec = json.JSONDecoder()
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i] in "[{":
            try:
                val, end = dec.raw_decode(text, i)
                out.append(val)
                i = end
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return out


def parse_object(text: str):
    """The LAST well-formed JSON object (the model's final answer), or None."""
    objs = [v for v in json_values(text) if isinstance(v, dict)]
    return objs[-1] if objs else None
