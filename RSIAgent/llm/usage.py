"""Opt-in request accounting; inactive for ordinary benchmark runs."""
from contextlib import contextmanager
from contextvars import ContextVar
import time

_OBSERVER = ContextVar("llm_usage_observer", default=None)
_ROLE = ContextVar("llm_usage_role", default="actor_or_verifier")
_TURN_OBSERVER = ContextVar("llm_turn_observer", default=None)


@contextmanager
def observe_turns(callback):
    token = _TURN_OBSERVER.set(callback)
    try:
        yield
    finally:
        _TURN_OBSERVER.reset(token)


def record_turn():
    callback = _TURN_OBSERVER.get()
    if callback:
        role = _ROLE.get()
        callback('actor' if role == 'actor_or_verifier' else role)


@contextmanager
def observe_requests(callback):
    token = _OBSERVER.set(callback)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


@contextmanager
def request_role(role):
    token = _ROLE.set(role)
    try:
        yield
    finally:
        _ROLE.reset(token)


def measured_request(call, model, backend):
    callback = _OBSERVER.get()
    if callback is None:
        return call()
    started = time.monotonic()
    record = {"role": _ROLE.get(), "model": model, "backend": backend,
              "status": "error", "input_tokens": None, "output_tokens": None}
    try:
        response = call()
        usage = getattr(response, "usage", None)
        record.update(status="completed",
                      input_tokens=getattr(usage, "prompt_tokens", None),
                      output_tokens=getattr(usage, "completion_tokens", None))
        return response
    finally:
        record["seconds"] = time.monotonic() - started
        callback(record)
