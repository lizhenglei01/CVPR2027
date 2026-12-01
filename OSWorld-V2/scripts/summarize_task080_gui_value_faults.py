"""Summarize real Docker/WPS GUI value-only fault recoveries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", nargs=3, metavar=("FAULT_ID", "RUN_DIR", "EVAL_JSON"), required=True)
    args = parser.parse_args()

    cases = []
    for fault_id, run_dir_text, eval_text in args.case:
        run_dir = Path(run_dir_text)
        task_dir = next(run_dir.rglob("tasks/080"))
        report = json.loads((task_dir / "recovery_report.json").read_text())
        evaluation = json.loads(Path(eval_text).read_text())
        cases.append({
            "fault_id": fault_id,
            "root_cause": report["root_cause"]["artifact"],
            "recovery_verified": report.get("recovery_verified", False),
            "runtime_oracle_used": report.get("runtime_oracle_used", False),
            "runtime_workbook_write": report.get("runtime_workbook_write", False),
            "score": report.get("official_score"),
            "gui_actions": report.get("total_gui_actions"),
            "source_change_count": evaluation["source_change_count"],
            "affected_count": evaluation["affected_count"],
            "recovered_count": evaluation["recovered_count"],
            "residual_count": evaluation["residual_count"],
            "localized_recovery_success": evaluation["localized_gui_recovery_success"],
            "run_dir": str(run_dir),
        })
    cases.sort(key=lambda item: item["fault_id"])
    payload = {
        "cases": len(cases),
        "runtime_verified": sum(item["recovery_verified"] for item in cases),
        "localized_recovery_success": sum(item["localized_recovery_success"] for item in cases),
        "all_runtime_guards_clean": all(
            not item["runtime_oracle_used"] and not item["runtime_workbook_write"] for item in cases
        ),
        "results": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# Task080 real GUI value-only recovery",
        "",
        "| Fault | Root cause | Runtime verified | Affected | Recovered | Residual | Score |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for item in cases:
        lines.append(
            f"| {item['fault_id']} | {item['root_cause']} | {item['recovery_verified']} | "
            f"{item['affected_count']} | {item['recovered_count']} | {item['residual_count']} | {item['score']} |"
        )
    lines += [
        "",
        f"Runtime verified: {payload['runtime_verified']}/{payload['cases']}",
        f"Localized recovery: {payload['localized_recovery_success']}/{payload['cases']}",
        f"Runtime guards clean: {payload['all_runtime_guards_clean']}",
        "",
    ]
    args.out.with_suffix(".md").write_text("\n".join(lines))
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
