"""Summarize reproducible Task080 M3 / AgentTether / Ours runs.

This is an offline reporting tool.  It never supplies a workbook or answer to
the runtime agent; it only reads completed result directories and compares a
saved workbook with the fault input after the run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import openpyxl


def _task_dir(result_dir: Path) -> Path:
    matches = list(result_dir.rglob("tasks/080"))
    if not matches:
        raise FileNotFoundError(f"no Task080 result directory under {result_dir}")
    return matches[0]


def _result(result_dir: Path, *, include_tether: bool = False) -> dict[str, Any]:
    task_dir = _task_dir(result_dir)
    score_path = task_dir / "result.txt"
    report_path = task_dir / "recovery_report.json"
    out: dict[str, Any] = {
        "result_dir": str(result_dir),
        "score": float(score_path.read_text().strip()) if score_path.exists() else None,
        "recovery_report": json.loads(report_path.read_text()) if report_path.exists() else None,
        "task_dir": str(task_dir),
    }
    traj = task_dir / "traj.jsonl"
    if traj.exists():
        out["trajectory_rows"] = sum(1 for line in traj.read_text().splitlines() if line.strip())
    tether = task_dir / "agent_tether_analysis.json"
    if include_tether and tether.exists():
        out["agent_tether_analysis"] = json.loads(tether.read_text())
    return out


def _values(path: Path) -> dict[tuple[str, str], Any]:
    wb = openpyxl.load_workbook(path, data_only=False)
    values: dict[tuple[str, str], Any] = {}
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if cell.value is not None:
                    values[(ws.title, cell.coordinate)] = cell.value
    return values


def _semantic_diff(source: Path, final: Path) -> list[dict[str, Any]]:
    before, after = _values(source), _values(final)
    changes = []
    for key in sorted(set(before) | set(after)):
        if before.get(key) != after.get(key):
            changes.append(
                {"sheet": key[0], "cell": key[1], "before": before.get(key), "after": after.get(key)}
            )
    return changes


def _compact(run: dict[str, Any]) -> dict[str, Any]:
    report = run.get("recovery_report") or {}
    tether = (run.get("agent_tether_analysis") or {}).get("summary", {})
    return {
        "result_dir": run["result_dir"],
        "score": run.get("score"),
        "trajectory_rows": run.get("trajectory_rows"),
        "root_cause": (report.get("root_cause") or {}).get("artifact"),
        "recovery_verified": report.get("recovery_verified"),
        "runtime_oracle_used": report.get("runtime_oracle_used"),
        "runtime_workbook_write": report.get("runtime_workbook_write"),
        "repair_actions": report.get("repair_actions"),
        "total_gui_actions": report.get("total_gui_actions"),
        "agent_tether_transition_units": tether.get("num_transition_units"),
        "agent_tether_graph_anomalies": tether.get("num_graph_anomalies"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--agent-tether", type=Path, required=True)
    parser.add_argument("--ours", type=Path, action="append", required=True)
    parser.add_argument("--gui-evaluation", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs = {
        "M3": _result(args.baseline),
        "M3+AgentTether": _result(args.agent_tether, include_tether=True),
        "M3+Ours": [_result(path) for path in args.ours],
    }
    ours_compact = [_compact(item) for item in runs["M3+Ours"]]
    final_candidates = [
        Path(item["task_dir"]) / "final_workbook.xlsx" for item in runs["M3+Ours"]
    ]
    final_candidates = [path for path in final_candidates if path.exists()]
    semantic = _semantic_diff(args.source, final_candidates[-1]) if final_candidates else []

    payload = {
        "source_workbook": str(args.source),
        "runs": {"M3": _compact(runs["M3"]), "M3+AgentTether": _compact(runs["M3+AgentTether"]), "M3+Ours": ours_compact},
        "latest_saved_ours_workbook": str(final_candidates[-1]) if final_candidates else None,
        "latest_saved_ours_semantic_diff": semantic,
        "latest_saved_ours_semantic_change_count": len(semantic),
        "ours_verified_success_count": sum(
            bool(item.get("recovery_verified")) for item in ours_compact
        ),
        "ours_trial_count": len(ours_compact),
        "ours_unverified_trials": [
            item["result_dir"] for item in ours_compact if not item.get("recovery_verified")
        ],
        "notes": [
            "Semantic diff compares cell values/formulas only; WPS may normalize styles on save.",
            "AgentTether metrics are structural telemetry unless its learned HGT dependencies are installed.",
        ],
    }
    if args.gui_evaluation and args.gui_evaluation.exists():
        payload["latest_gui_recovery_evaluation"] = json.loads(
            args.gui_evaluation.read_text()
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")

    lines = ["# Task080 M3 comparison", "", "| Run | Score | Root cause | Recovery verified | Semantic changes |", "|---|---:|---|---|---:|"]
    base = payload["runs"]["M3"]
    tether = payload["runs"]["M3+AgentTether"]
    lines += [
        f"| M3 | {base['score']} | — | — | — |",
        f"| M3+AgentTether | {tether['score']} | — | — | — |",
    ]
    for item in ours_compact:
        lines.append(
            f"| M3+Ours ({Path(item['result_dir']).name}) | {item['score']} | "
            f"{item['root_cause']} | {item['recovery_verified']} | "
            f"{len(semantic) if item['result_dir'] == ours_compact[-1]['result_dir'] else 'n/a'} |"
        )
    lines += [
        "",
        f"Verified Ours recoveries: {payload['ours_verified_success_count']}/{payload['ours_trial_count']}.",
        "The saved-workbook semantic diff is value/formula-only; formatting normalization by WPS is not counted.",
        "",
    ]
    gui_eval = payload.get("latest_gui_recovery_evaluation")
    if gui_eval:
        lines.insert(
            2,
            f"Latest saved GUI recovery: {gui_eval['recovered_count']}/{gui_eval['affected_count']} "
            f"affected artifacts recovered; residual={gui_eval['residual_count']}.",
        )
    args.out.with_suffix(".md").write_text("\n".join(lines))
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
