"""Run AgentTether's transition-level analyzer on an OSWorld M3 trajectory.

This is an offline comparison artifact, not the Ours runtime.  It converts the
recorded M3 GUI actions into the black-box tool-call/return events expected by
AgentTether and lets AgentTether rank suspicious transitions without exposing
the workbook dependency graph or the PDF root cause.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_tether.recovery.analyze import analyze_telemetry


def _events(traj_path: Path, *, score: float | None) -> list[dict]:
    rows = [json.loads(line) for line in traj_path.read_text().splitlines() if line.strip()]
    events: list[dict] = [{
        "kind": "event",
        "name": "RUN_START",
        "seq": 1,
        "input": {"task_id": "080", "benchmark": "osworld-v2", "agent": "m3"},
        "ok": True,
    }]
    seq = 2
    for row in rows:
        step = int(row.get("step_num", seq))
        action = str(row.get("action", ""))
        response = str(row.get("response", ""))
        correlation = f"m3-step-{step}-{seq}"
        events.append({
            "kind": "tool_call",
            "name": "computer",
            "seq": seq,
            "step_idx": step,
            "correlation_id": correlation,
            "input": {"command": action, "phase": row.get("phase", "main")},
            "ok": True,
        })
        seq += 1
        info = row.get("info") or {}
        events.append({
            "kind": "tool_return",
            "name": "computer",
            "seq": seq,
            "step_idx": step,
            "correlation_id": correlation,
            "output_text": json.dumps({"action": action, "info": info}),
            "ok": True,
        })
        seq += 1
        if response:
            events.append({
                "kind": "llm",
                "name": "LLM_RESPONSE",
                "seq": seq,
                "step_idx": step,
                "output_text": response,
                "ok": True,
            })
            seq += 1
    if score is not None:
        events.append({
            "kind": "event",
            "name": "OUTCOME_EVIDENCE",
            "seq": seq,
            "step_idx": len(rows),
            "input": {"source": "osworld_evaluator", "score": score},
            "output_text": f"Task080 official score={score}",
            "ok": score >= 0.999999,
        })
        seq += 1
    events.append({
        "kind": "event",
        "name": "RUN_END",
        "seq": seq,
        "input": {"score": score},
        "ok": score is not None and score >= 0.999999,
    })
    return events


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--score", type=float, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze_telemetry(_events(args.trajectory, score=args.score), include_raw_evidence=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = result.get("summary", {})
    print(json.dumps({
        "output": str(args.output),
        "transition_units": summary.get("num_transition_units"),
        "graph_anomalies": summary.get("num_graph_anomalies"),
        "model_localized_transitions": summary.get("num_model_localized_transitions"),
        "failure_type": summary.get("failure_type"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
