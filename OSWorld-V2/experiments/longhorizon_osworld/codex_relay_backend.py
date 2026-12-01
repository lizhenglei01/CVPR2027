"""Persistent Codex app-server relay for LongHorizon role calls.

The relay owns one long-lived ``codex app-server`` process per harness run and
one independent Codex thread per role.  It is deliberately transport-only:
HOr still decides when Manager, Executor, and Auditor are called.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import selectors
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class CodexRelayError(RuntimeError):
    pass


class CodexRelayBackend:
    """Long-lived app-server connection with isolated role threads."""

    def __init__(
        self,
        *,
        workspace: Path,
        run_id: str,
        model: str | None = None,
        reasoning_effort: str | None = None,
        disable_host_tools: bool = False,
        disable_apps: bool = False,
        role_timeout_seconds: float = 300.0,
        max_role_turns: int = 8,
        max_process_turns: int = 24,
        role_aliases: dict[str, str] | None = None,
        process_env: dict[str, str] | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.run_id = run_id
        self.model = model or os.getenv("LH_HARNESS_CODEX_MODEL") or None
        self.reasoning_effort = reasoning_effort
        self.disable_host_tools = disable_host_tools
        self.disable_apps = disable_apps
        self.role_timeout_seconds = max(1.0, float(role_timeout_seconds))
        self.max_role_turns = max(1, int(max_role_turns))
        self.max_process_turns = max(1, int(max_process_turns))
        self.role_aliases = dict(role_aliases or {})
        self.process_env = dict(process_env) if process_env is not None else None
        self._process: subprocess.Popen[str] | None = None
        self._selector: selectors.BaseSelector | None = None
        self._read_buffer = b""
        self._next_id = 0
        self._threads: dict[str, str] = {}
        self._role_turn_counts: dict[str, int] = {}
        self._total_turns = 0
        self._lock = threading.Lock()
        self._metrics_path = self.workspace / "codex_relay" / "metrics.jsonl"
        self._metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_path = self.workspace / "codex_relay" / "app_server.stderr.log"
        self._protocol_path = self.workspace / "codex_relay" / "app_server.protocol.jsonl"
        self._stderr_handle = None
        self._request_stage = "idle"

    async def request(
        self,
        *,
        role: str,
        prompt: str,
        image_paths: list[Path] | None = None,
        request_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        role = self.role_aliases.get(role, role)
        effective_request_id = request_id or f"relay_{uuid.uuid4().hex[:12]}"
        # An explicit zero disables the request deadline. ``None`` retains
        # the configured role timeout for callers that do not pass a budget.
        effective_timeout = (
            self.role_timeout_seconds
            if timeout_seconds is None
            else (None if float(timeout_seconds) <= 0 else float(timeout_seconds))
        )
        try:
            # A transport timeout invalidates the current app-server stream.
            # Retry once after _request_sync resets it; the host has not
            # executed an action because no structured response was returned.
            for attempt in range(2):
                try:
                    return await asyncio.to_thread(
                        self._request_sync,
                        role,
                        prompt,
                        image_paths or [],
                        effective_request_id if attempt == 0 else f"{effective_request_id}_retry1",
                        effective_timeout,
                    )
                except CodexRelayError:
                    if attempt == 1:
                        raise
        except asyncio.CancelledError:
            # A Harness cancellation must not leave a model turn running in a
            # detached relay process.  The worker thread will observe the
            # terminated pipe and the next run gets a fresh isolated backend.
            await asyncio.to_thread(self._abort_process)
            raise

    def _request_sync(
        self,
        role: str,
        prompt: str,
        image_paths: list[Path],
        request_id: str,
        timeout_seconds: float | None,
    ) -> dict[str, Any]:
        queued_at = time.monotonic()
        with self._lock:
            started_at = time.monotonic()
            try:
                if self._process is not None and self._total_turns >= self.max_process_turns:
                    self._reset_server()
                thread_reused = (
                    role in self._threads
                    and self._role_turn_counts.get(role, 0) < self.max_role_turns
                )
                self._ensure_server(timeout_seconds)
                thread_id = self._ensure_role_thread(role, timeout_seconds)
                input_items: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
                for path in image_paths:
                    if path and path.exists():
                        input_items.append({"type": "localImage", "path": str(path), "detail": "high"})
                turn_params: dict[str, Any] = {"threadId": thread_id, "input": input_items}
                if self.reasoning_effort:
                    turn_params["effort"] = self.reasoning_effort
                turn_id = self._request("turn/start", turn_params, timeout_seconds)["turn"]["id"]
                text, completed, model_generation_ms = self._read_turn(thread_id, turn_id, timeout_seconds)
                self._total_turns += 1
                self._role_turn_counts[role] = self._role_turn_counts.get(role, 0) + 1
                finished_at = time.monotonic()
                result = {
                    "request_id": request_id,
                    "run_id": self.run_id,
                    "role": role,
                    "timeout_seconds": timeout_seconds,
                    "timeout_disabled": timeout_seconds is None,
                    "prompt_chars": len(prompt),
                    "image_count": len(image_paths),
                    "thread_reused": thread_reused,
                    "role_turn_number": self._role_turn_counts.get(role, 0),
                    "process_turn_number": self._total_turns,
                    "status": "completed" if completed else "failed",
                    "text": text,
                    "structured_action": _extract_json_object(text) if role in {"gui_executor", "executor"} else None,
                    "latency_ms": round((finished_at - started_at) * 1000, 1),
                    "queue_wait_ms": round((started_at - queued_at) * 1000, 1),
                    "model_generation_ms": model_generation_ms,
                    "transport_overhead_ms": round(max(0.0, (finished_at - started_at) * 1000 - (model_generation_ms or 0.0)), 1),
                }
                self._record(result)
                return result
            except Exception as exc:  # noqa: BLE001 - preserve relay diagnostics
                finished_at = time.monotonic()
                result = {
                    "request_id": request_id,
                    "run_id": self.run_id,
                    "role": role,
                    "timeout_seconds": timeout_seconds,
                    "timeout_disabled": timeout_seconds is None,
                    "prompt_chars": len(prompt),
                    "image_count": len(image_paths),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "stage": self._request_stage,
                    "process_returncode": self._process.poll() if self._process is not None else None,
                    "stderr_path": str(self._stderr_path),
                    "protocol_path": str(self._protocol_path),
                    "process_turn_number": self._total_turns,
                    "latency_ms": round((finished_at - started_at) * 1000, 1),
                    "queue_wait_ms": round((started_at - queued_at) * 1000, 1),
                    "model_generation_ms": None,
                }
                self._record(result)
                # Do not reuse a stream or role-thread map after a timeout,
                # EOF, or protocol error.  The next attempt gets a clean app-server.
                self._reset_server()
                raise CodexRelayError(result["error"])

    def _ensure_server(self, timeout_seconds: float | None = None) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        app_server_binary = os.environ.get("CODEX_RELAY_APP_SERVER_BINARY", "").strip()
        command = (
            [app_server_binary, "--listen", "stdio://"]
            if app_server_binary
            else ["codex", "app-server", "--listen", "stdio://"]
        )
        # Lightweight clients that only need text/image inference can opt out
        # of ChatGPT Apps MCP discovery, which otherwise makes startup depend
        # on the optional chatgpt.com MCP endpoint.
        if self.disable_apps or os.environ.get("CODEX_RELAY_DISABLE_APPS", "").strip().lower() in {"1", "true", "yes"}:
            command.extend(["-c", "features.apps=false"])
        # Harnesses that execute model-authored actions in a separate VM must
        # not let Codex run its own host-side shell, browser, or desktop tools.
        # Otherwise a role such as RSIAgent's Verifier can inspect the relay
        # host (e.g. /home/lzl) instead of the task guest (/home/user), crossing
        # the harness's observation boundary. Keep this opt-in so other relay
        # clients can retain their normal Codex tools.
        if self.disable_host_tools or os.environ.get("CODEX_RELAY_DISABLE_HOST_TOOLS", "").strip().lower() in {"1", "true", "yes"}:
            for feature in (
                "shell_tool",
                "browser_use",
                "browser_use_external",
                "browser_use_full_cdp_access",
                "computer_use",
                "in_app_browser",
                "in_app_local_automation",
            ):
                command.extend(["-c", f"features.{feature}=false"])
        self._stderr_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_handle = self._stderr_path.open("ab")
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # Persist stderr instead of piping it without a reader.  An
            # unread stderr pipe can fill and block app-server indefinitely.
            stderr=self._stderr_handle,
            text=False,
            bufsize=0,
            cwd=os.environ.get("CODEX_RELAY_CWD", "/tmp"),
            env=self.process_env if self.process_env is not None else os.environ.copy(),
        )
        self._selector = selectors.DefaultSelector()
        self._request_stage = "initialize"
        assert self._process.stdout is not None
        self._selector.register(self._process.stdout, selectors.EVENT_READ)
        self._send(
            "initialize",
            {
                "clientInfo": {"name": "lh-harness-codex-relay", "version": "1.0"},
                "capabilities": {},
            },
            request_id=1,
        )
        initialization_timeout = self.role_timeout_seconds if timeout_seconds is None else timeout_seconds
        self._wait_response(1, initialization_timeout)
        self._next_id = 1
        self._send_notification("initialized", {})

    def _ensure_role_thread(self, role: str, timeout_seconds: float | None) -> str:
        if role in self._threads and self._role_turn_counts.get(role, 0) < self.max_role_turns:
            return self._threads[role]
        # Rotate long-lived role conversations before stale context or an
        # unhealthy turn stream can accumulate. The next prompt carries the
        # current semantic state, so roles remain isolated without task rules.
        self._threads.pop(role, None)
        self._role_turn_counts.pop(role, None)
        role_boundary = {
            "gui_executor": (
                "You are a visual action planner, not a tool caller. The Harness executes your action; "
                "you do not need a GUI/MCP tool. Inspect the supplied screenshot and return exactly one "
                "JSON action object using action_type/parameters, or a compact equivalent that the relay "
                "can normalize. Never refuse merely because no GUI tool is exposed."
            ),
            "manager": "You only plan and route; do not execute GUI actions.",
            "score_predictor": (
                "You are the task planning Manager making a blind pre-run forecast. "
                "Use only the supplied original task instruction; do not inspect evaluators, hidden scores, "
                "run history, or conversation history. Return only the requested JSON."
            ),
            "gui_auditor": "You only audit the supplied visual evidence; do not execute GUI actions.",
            "subtask_scorer": (
                "You are a read-only subtask acceptance scorer. Do not execute GUI actions, "
                "do not plan future work, and score only the current Manager target from the "
                "supplied evidence and Auditor report."
            ),
            "task_supervisor": (
                "You review run evidence and propose a diagnosis for the Manager. You do not execute GUI actions. "
                "A host progress signal may say whether predicted progress occurred; it contains no numeric score "
                "or evaluator details and only triggers re-review."
            ),
            "action_verifier": (
                "You are an independent action-effect verifier. Inspect only the supplied before/after "
                "screenshots, current semantic step, and action result. Do not execute actions and do not "
                "plan future task steps. Judge both outcome and efficiency: classify quality as EFFECTIVE, "
                "REDUNDANT, LOW_PROGRESS, or FAILED. Return JSON with decision CONTINUE, COMPLETE, or "
                "UNCERTAIN, quality, and concrete fields observed_change, remaining_gap, next_strategy, "
                "avoid_repeat, and reason. A technically successful click that does not move the current "
                "goal forward is not EFFECTIVE."
            ),
            "action_advice_supervisor": (
                "You are the live GUI action supervisor. Follow the current prompt's mode. In initial review "
                "mode, check action-verifier advice against the single current Manager task and evidence. In "
                "direct correction mode, independently judge the just-executed action from before/after screenshots "
                "and give the Executor the next concrete instruction, confirm completion, or hand the unresolved "
                "step back to Manager. In direct correction mode do not request or rely on an action-verifier or "
                "preflight-guard judgment. Never execute GUI actions, change the task target, or rely on old task "
                "boundaries; return only the JSON schema requested in the current prompt."
            ),
            "action_feedback_guard": (
                "You are a pre-execution compliance gate. Compare the current task, the last action's verified "
                "correction guidance, and the Executor's proposed next action. Decide whether the proposed action "
                "addresses the stated remaining gap and avoids the explicitly discouraged behavior. Do not "
                "execute actions or invent a new task. If it is materially inconsistent, return REVISE with a "
                "short explanation that can be sent back to the Executor. If it is a reasonable response to the "
                "guidance, return ALLOW. Judge semantics and visible context, not wording similarity. Return only JSON."
            ),
            "skill_matcher": (
                "You are an independent semantic Skill matcher. Compare the bounded candidate Skills "
                "against only the current subtask, its acceptance condition, your assigned GUI role, and "
                "the supplied current screenshot. Distinguish prerequisite navigation from the actual "
                "target outcome. Do not choose a Skill merely because it shares an application, page number, "
                "or generic GUI action. It is valid to select none. Return only the requested JSON decision; "
                "do not audit task completion or propose GUI actions."
            ),
            "semantic_step_judge": (
                "You are an independent semantic-step gate. Depending on the request, judge whether a Manager "
                "current execution step is a subordinate operational refinement of its current task, or whether "
                "a newly proposed Manager subtask advances the active parent goal. Allow useful navigation, "
                "opening, zooming, locating, and local actions that advance a broader task. The stated task/goal "
                "remains authoritative; reject an unrelated/opposite target or a step that changes its target "
                "object or intended result. Do not execute GUI actions or decide task completion. Do not use "
                "wording similarity as the decision criterion."
            ),
            "final_response": "You only summarize verified results; do not execute GUI actions.",
            "task_user_simulator": (
                "You are the simulated task user, not the agent or an evaluator. "
                "Answer only from the supplied task-user knowledge and conversation. "
                "Do not inspect host files, tools, hidden task data, or grading criteria."
            ),
        }.get(role, "Follow the assigned role boundary exactly.")
        base = (
            "You are the isolated LongHorizon-Harness %s role. "
            "Do not assume or reveal any other role's conversation. "
            "%s Answer only the current request and obey the role protocol in the request. "
            "This is an inference-only relay: do not use Codex host tools, shell, browser, "
            "or desktop access. Return the requested structured action for the Harness to execute."
        ) % (role, role_boundary)
        params: dict[str, Any] = {
            "cwd": os.environ.get("CODEX_RELAY_CWD", "/tmp"),
            "approvalPolicy": "never",
            "sandbox": "read-only",
            "ephemeral": True,
            "baseInstructions": base,
        }
        if self.model:
            params["model"] = self.model
        self._request_stage = "thread/start"
        result = self._request("thread/start", params, timeout_seconds)
        thread_id = str(result["thread"]["id"])
        self._threads[role] = thread_id
        return thread_id

    def _request(self, method: str, params: dict[str, Any], timeout_seconds: float | None) -> dict[str, Any]:
        self._request_stage = method
        request_id = self._next_id = self._next_id + 1
        self._send(method, params, request_id=request_id)
        return self._wait_response(request_id, timeout_seconds)

    def _send(self, method: str, params: dict[str, Any], request_id: int | None = None) -> None:
        if self._process is None or self._process.stdin is None:
            raise CodexRelayError("Codex app-server 未启动")
        message: dict[str, Any] = {"method": method, "params": params}
        if request_id is not None:
            message["id"] = request_id
        self._log_protocol("out", message)
        self._process.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))
        self._process.stdin.flush()

    def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        self._send(method, params)

    def _read_message(self, timeout_seconds: float | None) -> dict[str, Any]:
        if self._selector is None:
            raise CodexRelayError("Codex app-server 输出通道未初始化")
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        while True:
            if b"\n" in self._read_buffer:
                line, self._read_buffer = self._read_buffer.split(b"\n", 1)
                if line.strip():
                    message = json.loads(line)
                    if isinstance(message, dict):
                        self._log_protocol("in", message)
                    return message
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("等待 Codex app-server 响应超时")
            ready = self._selector.select(None if remaining is None else max(0.1, remaining))
            if not ready:
                if remaining is None:
                    continue
                raise TimeoutError("等待 Codex app-server 响应超时")
            chunk = os.read(ready[0][0].fileobj.fileno(), 65536)
            if not chunk:
                raise CodexRelayError("Codex app-server 已退出")
            self._read_buffer += chunk

    def _wait_response(self, request_id: int, timeout_seconds: float | None) -> dict[str, Any]:
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        while True:
            remaining = None if deadline is None else max(0.1, deadline - time.monotonic())
            message = self._read_message(remaining)
            if message.get("id") != request_id:
                continue
            if "error" in message:
                raise CodexRelayError(str(message["error"]))
            return dict(message.get("result") or {})

    def _read_turn(self, thread_id: str, turn_id: str, timeout_seconds: float | None) -> tuple[str, bool, float | None]:
        self._request_stage = "turn/read"
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        chunks: list[str] = []
        turn_started_at: float | None = None
        while True:
            remaining = None if deadline is None else max(0.1, deadline - time.monotonic())
            message = self._read_message(remaining)
            params = message.get("params") or {}
            if params.get("threadId") != thread_id or params.get("turnId") not in {None, turn_id}:
                continue
            method = message.get("method")
            if method == "turn/started":
                turn_started_at = time.monotonic()
            if method == "item/agentMessage/delta":
                chunks.append(str(params.get("delta") or ""))
            elif method == "item/completed":
                item = params.get("item") or {}
                if item.get("type") == "agentMessage" and item.get("text"):
                    chunks = [str(item["text"])]
            elif method == "error":
                raise CodexRelayError(str((params.get("error") or {}).get("message") or params))
            elif method == "turn/completed":
                turn = params.get("turn") or {}
                model_ms = None if turn_started_at is None else round((time.monotonic() - turn_started_at) * 1000, 1)
                return "".join(chunks).strip(), turn.get("status") == "completed", model_ms

    def _record(self, result: dict[str, Any]) -> None:
        with self._metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    def _log_protocol(self, direction: str, message: dict[str, Any]) -> None:
        """Persist compact protocol facts for diagnosing turn/read stalls."""
        try:
            params = message.get("params") if isinstance(message.get("params"), dict) else {}
            record = {
                "ts": time.time(),
                "direction": direction,
                "stage": self._request_stage,
                "id": message.get("id"),
                "method": message.get("method"),
                "thread_id": params.get("threadId"),
                "turn_id": params.get("turnId"),
                "error": message.get("error") or params.get("error"),
                "param_keys": sorted(str(key) for key in params),
            }
            self._protocol_path.parent.mkdir(parents=True, exist_ok=True)
            with self._protocol_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    async def close(self) -> None:
        await asyncio.to_thread(self._close_sync)

    async def rotate_role_session(self, role: str, *, restart_process: bool = False) -> None:
        """Start the next request for ``role`` in a fresh session.

        Harness state stays outside the Codex thread.  The caller must put the
        current semantic step and compact action history in the next prompt.
        A full process restart is reserved for transport failures.
        """

        role = self.role_aliases.get(role, role)
        await asyncio.to_thread(self._rotate_role_session_sync, role, restart_process)

    def _rotate_role_session_sync(self, role: str, restart_process: bool) -> None:
        with self._lock:
            if restart_process:
                self._reset_server()
                return
            self._threads.pop(role, None)
            self._role_turn_counts.pop(role, None)

    def _reset_server(self) -> None:
        """Close a failed app-server stream so the next request starts cleanly."""
        process = self._process
        if self._selector is not None:
            try:
                self._selector.close()
            except Exception:
                pass
            self._selector = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
        self._process = None
        self._threads.clear()
        self._role_turn_counts.clear()
        self._total_turns = 0
        self._read_buffer = b""
        self._next_id = 0
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
            self._stderr_handle = None

    def _abort_process(self) -> None:
        """Best-effort immediate cancellation path; never waits on the relay lock."""
        self._reset_server()

    def _close_sync(self) -> None:
        with self._lock:
            self._reset_server()


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract an executor envelope from plain or fenced model output."""

    candidates = [text.strip()]
    if "```" in text:
        candidates.extend(part.strip() for part in text.split("```") if part.strip())
    for candidate in candidates:
        if candidate.startswith("json"):
            candidate = candidate[4:].lstrip()
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            start, end = candidate.find("{"), candidate.rfind("}")
            if start < 0 or end <= start:
                continue
            try:
                value = json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                continue
        normalized = _normalize_executor_action(value)
        if normalized is not None:
            return normalized
    return None


def _normalize_executor_action(value: object) -> dict[str, Any] | None:
    """Normalize Codex aliases to the OSWorld controller protocol.

    DSH normally constrains actions through its computer-tool schema. Codex
    Relay receives a free-form JSON envelope, so aliases are normalized here
    before reaching ``controller.execute_action``. Safety contracts remain
    enforced by the GUI adapter.
    """
    if not isinstance(value, dict):
        return None
    raw_action = value.get("action_type") or value.get("action") or value.get("type")
    if not isinstance(raw_action, str):
        return None
    action = raw_action.strip().lower().replace("-", "_")
    parameters = value.get("parameters")
    if not isinstance(parameters, dict):
        parameters = {key: item for key, item in value.items() if key not in {"action_type", "action", "type", "note"}}
    else:
        parameters = dict(parameters)
    note = str(value.get("note") or "Codex Relay action")
    if action in {"batch", "action_batch"}:
        raw_actions = parameters.get("actions") if isinstance(parameters, dict) else None
        if not isinstance(raw_actions, list):
            raw_actions = value.get("actions")
        if not isinstance(raw_actions, list) or not raw_actions:
            return None
        normalized_actions = []
        for item in raw_actions:
            normalized = _normalize_executor_action(item)
            if normalized is None or normalized.get("action_type") in {"BATCH", "DONE", "STOP", "REPORT"}:
                return None
            normalized_actions.append(normalized)
        return {"action_type": "BATCH", "actions": normalized_actions, "note": note}
    if action in {"sequence", "multi_action", "multi_action_sequence"}:
        # Preserve the one-host-action-per-loop contract: normalize only the
        # first item and let the next model turn choose the next item from the
        # resulting screenshot.
        sequence = parameters.get("actions") if isinstance(parameters, dict) else None
        if isinstance(sequence, list) and sequence and isinstance(sequence[0], dict):
            return _normalize_executor_action(sequence[0])
        return None
    if action in {"stop", "blocked"}:
        return {"action_type": "WAIT", "parameters": {"seconds": 1}, "note": str(value.get("reason") or value.get("status") or "Codex requested a safe wait")}
    if action in {"click", "double_click"}:
        x, y = parameters.get("x", value.get("x")), parameters.get("y", value.get("y"))
        if (x is None or y is None) and isinstance(value.get("coordinate"), (list, tuple)):
            coordinate = value["coordinate"]
            if len(coordinate) >= 2:
                x, y = coordinate[0], coordinate[1]
        if x is None or y is None:
            return None
        return {"action_type": "DOUBLE_CLICK" if action == "double_click" else "CLICK", "parameters": {**parameters, "x": x, "y": y}, "note": note}
    if action in {"right_click", "context_click"}:
        x, y = parameters.get("x", value.get("x")), parameters.get("y", value.get("y"))
        if x is None or y is None:
            return None
        return {"action_type": "RIGHT_CLICK", "parameters": {"x": x, "y": y}, "note": note}
    if action in {"drag", "drag_and_drop", "left_click_drag", "mouse_drag", "drag_to", "drag_from_to"}:
        aliases = {
            "start_x": ("start_x", "x1", "from_x"), "start_y": ("start_y", "y1", "from_y"),
            "end_x": ("end_x", "x2", "to_x"), "end_y": ("end_y", "y2", "to_y"),
        }
        drag_parameters = dict(parameters)
        for target, names in aliases.items():
            if target not in drag_parameters:
                for name in names:
                    if name in parameters:
                        drag_parameters[target] = parameters[name]
                        break
                    if name in value:
                        drag_parameters[target] = value[name]
                        break
        result: dict[str, Any] = {"action_type": "DRAG_FROM_TO", "parameters": drag_parameters, "note": note}
        if value.get("action_contract") is not None:
            result["action_contract"] = value["action_contract"]
        return result
    if action in {"scroll_pixels", "scroll_bar_drag", "scrollbar_drag"}:
        # The model specifies desired document-content movement. The GUI
        # adapter converts it to scrollbar-thumb movement from the visible
        # viewport/thumb dimensions.
        x = parameters.get(
            "start_x",
            parameters.get("x", parameters.get("thumb_x", value.get("start_x", value.get("x", value.get("thumb_x"))))),
        )
        y = parameters.get(
            "start_y",
            parameters.get("y", parameters.get("thumb_y", value.get("start_y", value.get("y", value.get("thumb_y"))))),
        )
        delta_y = parameters.get("content_scroll_delta_y_px")
        if delta_y is None:
            delta_y = parameters.get("content_delta_y_px", parameters.get("delta_y_px", parameters.get("dy_px")))
        if delta_y is None:
            delta_y = value.get("content_scroll_delta_y_px", value.get("content_delta_y_px", value.get("delta_y_px", value.get("dy_px", 0))))
        delta_x = parameters.get("content_scroll_delta_x_px")
        if delta_x is None:
            delta_x = parameters.get("content_delta_x_px", parameters.get("delta_x_px", parameters.get("dx_px")))
        if delta_x is None:
            delta_x = value.get("content_scroll_delta_x_px", value.get("content_delta_x_px", value.get("delta_x_px", value.get("dx_px", 0))))
        viewport_h = parameters.get("viewport_height_px", value.get("viewport_height_px"))
        thumb_h = parameters.get("thumb_height_px", value.get("thumb_height_px"))
        viewport_w = parameters.get("viewport_width_px", value.get("viewport_width_px"))
        thumb_w = parameters.get("thumb_width_px", value.get("thumb_width_px"))
        try:
            x_num, y_num = float(x), float(y)
            dx_num, dy_num = float(delta_x), float(delta_y)
            viewport_h_num = float(viewport_h) if viewport_h is not None else None
            thumb_h_num = float(thumb_h) if thumb_h is not None else None
            viewport_w_num = float(viewport_w) if viewport_w is not None else None
            thumb_w_num = float(thumb_w) if thumb_w is not None else None
        except (TypeError, ValueError):
            return None
        numeric_values = [x_num, y_num, dx_num, dy_num]
        numeric_values.extend(number for number in (viewport_h_num, thumb_h_num, viewport_w_num, thumb_w_num) if number is not None)
        if not all(math.isfinite(number) for number in numeric_values):
            return None
        if dx_num == 0 and dy_num == 0:
            return None
        if dy_num != 0 and (viewport_h_num is None or thumb_h_num is None):
            return None
        if dx_num != 0 and (viewport_w_num is None or thumb_w_num is None):
            return None
        return {
            "action_type": "SCROLL_PIXELS",
            "parameters": {
                "start_x": x_num,
                "start_y": y_num,
                "content_scroll_delta_x_px": dx_num,
                "content_scroll_delta_y_px": dy_num,
                "viewport_width_px": viewport_w_num,
                "thumb_width_px": thumb_w_num,
                "viewport_height_px": viewport_h_num,
                "thumb_height_px": thumb_h_num,
            },
            "note": note,
        }
    if action in {"keypress", "key", "key_press"}:
        keys = parameters.get("keys", value.get("keys"))
        key = parameters.get("key", value.get("key"))
        modifiers = parameters.get("modifiers", value.get("modifiers"))
        if isinstance(keys, list) and keys:
            return {"action_type": "HOTKEY", "parameters": {"keys": keys}, "note": note}
        if key is None:
            return None
        if isinstance(modifiers, list) and modifiers:
            return {"action_type": "HOTKEY", "parameters": {"keys": [*modifiers, key]}, "note": note}
        return {"action_type": "PRESS", "parameters": {"key": key}, "note": note}
    if action in {"mouse_move", "move", "move_to"}:
        x, y = parameters.get("x", value.get("x")), parameters.get("y", value.get("y"))
        if x is None or y is None:
            return None
        return {"action_type": "MOVE_TO", "parameters": {"x": x, "y": y}, "note": note}
    if action in {"mouse_down", "mousedown"}:
        return {"action_type": "MOUSE_DOWN", "parameters": {"button": parameters.get("button", value.get("button", "left"))}, "note": note}
    if action in {"mouse_up", "mouseup"}:
        return {"action_type": "MOUSE_UP", "parameters": {"button": parameters.get("button", value.get("button", "left"))}, "note": note}
    if action == "scroll":
        # Codex may emit browser-style wheel deltas or a direction/magnitude
        # pair. OSWorld's Python controller accepts only dx/dy and uses the
        # usual wheel convention: positive dy scrolls up, negative dy down.
        dx = parameters.get("dx", value.get("dx"))
        dy = parameters.get("dy", value.get("dy"))
        scroll_x = parameters.get("scroll_x", value.get("scroll_x"))
        scroll_y = parameters.get("scroll_y", value.get("scroll_y"))

        if dx is None and scroll_x is not None:
            dx = scroll_x
        if dy is None and scroll_y is not None:
            # scroll_y follows browser wheel semantics (positive = down),
            # opposite to pyautogui.vscroll / OSWorld's dy convention.
            dy = -float(scroll_y)

        direction = str(parameters.get("direction", value.get("direction", ""))).strip().lower()
        amount = parameters.get("amount", value.get("amount", parameters.get("delta", value.get("delta"))))
        if amount is not None and direction in {"up", "down", "left", "right"}:
            magnitude = abs(float(amount))
            if direction == "up" and dy is None:
                dy = magnitude
            elif direction == "down" and dy is None:
                dy = -magnitude
            elif direction == "left" and dx is None:
                dx = -magnitude
            elif direction == "right" and dx is None:
                dx = magnitude

        if dx is None and dy is None:
            return None
        normalized_scroll: dict[str, int] = {}
        if dx is not None:
            normalized_scroll["dx"] = int(round(float(dx)))
        if dy is not None:
            normalized_scroll["dy"] = int(round(float(dy)))
        return {"action_type": "SCROLL", "parameters": normalized_scroll, "note": note}
    mapping = {"typing": "TYPING", "type": "TYPING", "press": "PRESS", "hotkey": "HOTKEY", "scroll": "SCROLL", "wait": "WAIT", "done": "DONE", "report": "REPORT", "summary": "REPORT"}
    action_type = mapping.get(action)
    if action_type is None:
        return None
    if action_type == "TYPING" and "text" in value:
        parameters = {"text": value["text"]}
    elif action_type == "PRESS" and "key" in value:
        parameters = {"key": value["key"]}
    elif action_type == "HOTKEY" and "keys" in value:
        parameters = {"keys": value["keys"]}
    return {"action_type": action_type, "parameters": parameters, "note": note}
