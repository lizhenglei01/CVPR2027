"""Non-invasive AgentTether observation adapter for the M3 baseline.

This adapter leaves M3, OSWorld, the action adapter, and the evaluator
unchanged.  It records the same GUI tool calls/returns through AgentTether and
emits its transition-level diagnosis after the run.  It intentionally does
not inject artifact-level repair guidance; that distinction is what makes this
an AgentTether baseline rather than Ours.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import lib_run_single


class _AgentProxy:
    def __init__(self, agent, session):
        object.__setattr__(self, "_agent", agent)
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_pending", deque())

    def __getattr__(self, name):
        return getattr(self._agent, name)

    def __setattr__(self, name, value):
        if name in {"_agent", "_session", "_pending"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._agent, name, value)

    def reset(self, *args, **kwargs):
        return self._agent.reset(*args, **kwargs)

    def predict(self, instruction, obs):
        response, actions = self._agent.predict(instruction, obs)
        self._session.record_llm_response(response or "", meta={"surface": "m3"})
        for action in actions or []:
            correlation = f"m3-action-{len(self._pending) + 1}"
            self._session.record_tool_call(
                tool_name="computer",
                tool_args={"command": action},
                correlation_id=correlation,
                meta={"adapter": "osworld-pyautogui"},
            )
            self._pending.append((correlation, action))
        return response, actions


class _EnvProxy:
    def __init__(self, env, session, agent_proxy):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_agent_proxy", agent_proxy)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        if name in {"_env", "_session", "_agent_proxy"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._env, name, value)

    def step(self, action, *args, **kwargs):
        result = self._env.step(action, *args, **kwargs)
        pending = self._agent_proxy._pending.popleft() if self._agent_proxy._pending else ("", action)
        correlation, recorded_action = pending
        _obs, reward, done, info = result[:4]
        self._session.record_tool_return(
            tool_name="computer",
            output_text=json.dumps({"reward": reward, "done": done, "info": info}, default=str),
            ok=True,
            correlation_id=correlation,
            meta={"action": recorded_action},
        )
        return result

    def evaluate(self, *args, **kwargs):
        result = self._env.evaluate(*args, **kwargs)
        self._session.record_outcome_evidence(
            source="osworld_evaluator",
            resolved=False,
            summary=str(result)[:2000],
        )
        return result


def run_single_example_agent_tether(
    agent, env, example, max_steps, instruction, args, example_result_dir, scores
):
    """Run unchanged M3 while recording AgentTether transition telemetry."""
    try:
        import agent_tether
        from agent_tether.recovery.analyze import analyze_file
    except ImportError as exc:
        raise RuntimeError(
            "AgentTether baseline requires PYTHONPATH=/home/lzl/AgentTether/agent_tether"
        ) from exc

    result_dir = Path(example_result_dir)
    telemetry_dir = result_dir / "agent_tether"
    session = agent_tether.init(
        task_id=f"osworld-task-{example['id']}",
        telemetry_dir=telemetry_dir,
        run_meta={"benchmark": "osworld-v2", "task_id": example["id"], "agent": "m3"},
        auto_instrument=False,
        enable_rca=False,
        auto_report=False,
    )
    session.record_task_context({"instruction": instruction, "task_id": example["id"]})
    proxy = _AgentProxy(agent, session)
    env_proxy = _EnvProxy(env, session, proxy)
    try:
        lib_run_single.run_single_example(
            proxy, env_proxy, example, max_steps, instruction, args, str(result_dir), scores
        )
    finally:
        session.finish(generate=False)

    workbook = env.controller.get_file("/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx")
    if workbook:
        (result_dir / "final_workbook.xlsx").write_bytes(workbook)

    telemetry_path = str(session.telemetry_jsonl_path)
    analysis_path = result_dir / "agent_tether_analysis.json"
    analyze_file(telemetry_path, out_path=analysis_path, include_raw_evidence=False)
