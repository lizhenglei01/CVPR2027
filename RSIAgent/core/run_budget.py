"""Stop Agent work at a run limit while leaving post-Agent grading reachable."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import logging
import math
import signal
import time


log = logging.getLogger("rsiagent.budget")
_ACTIVE = ContextVar("rsiagent_run_budget", default=None)


class AgentBudgetStop(BaseException):
    """Unwind role calls, including Verifier rollback, without exiting the runner."""


class AgentBudget:
    def __init__(self, deadline, rounds=None):
        self.deadline = deadline
        self.rounds = rounds
        self.turns = 0
        self.reason = None
        self.depth = 0
        self.protected = 0
        self.snapshot = None

    def request_stop(self, reason):
        self.reason = self.reason or reason
        signal.setitimer(signal.ITIMER_REAL, 0)
        if not self.protected:
            raise AgentBudgetStop(self.reason)

    def check(self):
        if self.reason:
            raise AgentBudgetStop(self.reason)
        if self.deadline is not None and time.time() >= self.deadline:
            self.request_stop("timeout")
        if self.rounds is not None and self.turns >= self.rounds:
            self.request_stop("round_limit")

    def track(self, result, history):
        if self.depth == 1:
            self.snapshot = (result, history, time.time())

    @contextmanager
    def protect(self):
        # Let a bounded guest action or rollback finish before grading its state.
        self.protected += 1
        try:
            yield
        finally:
            self.protected -= 1

    def __enter__(self):
        self.token = _ACTIVE.set(self)
        self.handlers = {s: signal.getsignal(s)
                         for s in (signal.SIGALRM, signal.SIGTERM, signal.SIGUSR1)}
        signal.signal(signal.SIGALRM, lambda *_: self.request_stop("timeout"))
        signal.signal(signal.SIGTERM, lambda *_: self.request_stop("timeout"))
        signal.signal(signal.SIGUSR1, lambda *_: self.request_stop("round_limit"))
        if self.deadline is not None:
            signal.setitimer(signal.ITIMER_REAL,
                             max(0.0, self.deadline - time.time()))
        return self

    def __exit__(self, *_):
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig, handler in self.handlers.items():
            signal.signal(sig, handler)
        _ACTIVE.reset(self.token)


def current_budget():
    return _ACTIVE.get()


def budgeted_attempt(function):
    @wraps(function)
    def run(*args, **kwargs):
        budget = current_budget()
        if budget is None:
            return function(*args, **kwargs)
        budget.depth += 1
        try:
            return function(*args, **kwargs)
        except AgentBudgetStop:
            if budget.depth != 1 or budget.snapshot is None:
                raise
            result, history, started = budget.snapshot
            result.status = budget.reason
            result.wall_secs = max(
                0.0, time.time() - started - getattr(result, "infra_pause_secs", 0.0))
            log.info("%s limit reached; Agent roles stopped; entering sealed grading",
                     budget.reason)
            return result, history
        finally:
            budget.depth -= 1
    return run


def bounded_guest_action(function):
    @wraps(function)
    def run(self, lang, code, timeout=600, cap=0, **kwargs):
        budget = current_budget()
        if budget is None:
            return function(self, lang, code, timeout=timeout, cap=cap, **kwargs)
        # VM.run_script's guest timeout fires 30 seconds before HTTP timeout.
        if budget.deadline is not None and budget.reason is None and not budget.protected:
            timeout = min(timeout, max(35, math.ceil(budget.deadline - time.time()) + 30))
        with budget.protect():
            return function(self, lang, code, timeout=timeout, cap=cap, **kwargs)
    return run


def budget_cleanup(function):
    @wraps(function)
    def run(*args, **kwargs):
        budget = current_budget()
        if budget is None:
            return function(*args, **kwargs)
        with budget.protect():
            return function(*args, **kwargs)
    return run
