"""Evaluate the runtime artifact analyzer on Task080 value-only faults.

The analyzer is the same code used by the Docker recovery runner.  The only
test-only shortcut is reusing one independently extracted PDF constraint set
for the suite, so the vision model is called once instead of once per fault.
Ground truth is read only after each prediction for scoring.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

from openpyxl import load_workbook

from mm_agents.recovery.task080 import (
    _read_pdf_constraints,
    analyze_task080_artifact,
)


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "task080_value_fault_suite"
PDF = ROOT / "agent_test_assets/task_080/GTM_Operating_Model_Change_Memo.pdf"
OUT = SUITE / "recovery_localization_results.json"


def main() -> int:
    api_key = os.environ["DEEPSEEK_API_KEY"]
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model = os.environ.get("DEEPSEEK_VISION_MODEL", "deepseek-v4-flash-vision-exp")
    roles = _read_pdf_constraints(PDF.read_bytes(), api_key, base_url, model)
    results = []

    for case_dir in sorted(p for p in SUITE.iterdir() if p.is_dir()):
        fault = case_dir / "fault.xlsx"
        truth_file = case_dir / "ground_truth.json"
        if not fault.exists() or not truth_file.exists():
            continue

        report = analyze_task080_artifact(
            fault.read_bytes(),
            PDF.read_bytes(),
            api_key=api_key,
            base_url=base_url,
            model=model,
            pdf_roles=roles,
        )
        truth = json.loads(truth_file.read_text(encoding="utf-8"))
        expected = truth["root_cause_artifact"]
        ranked = [candidate["artifact"] for candidate in report["candidates"]]
        rank = ranked.index(expected) + 1 if expected in ranked else None
        result = {
            "fault_id": truth["id"],
            "ground_truth": expected,
            "predicted_top1": ranked[0] if ranked else None,
            "rank": rank,
            "top1": rank == 1,
            "top3": rank is not None and rank <= 3,
            "candidate_count": len(ranked),
            "dependency_node_count": report["dependency_node_count"],
            "top_candidates": report["candidates"][:5],
        }
        results.append(result)
        print(
            f"{result['fault_id']}: top1={result['top1']} "
            f"rank={result['rank']} predicted={result['predicted_top1']}"
        )

    summary = {
        "cases": len(results),
        "top1": sum(item["top1"] for item in results),
        "top3": sum(item["top3"] for item in results),
        "results": results,
        "runtime_oracle_used": False,
        "runtime_workbook_write": False,
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"SUMMARY: top1={summary['top1']}/{summary['cases']} "
        f"top3={summary['top3']}/{summary['cases']}"
    )
    print(f"OUTPUT: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
