"""Offline evaluation of generic formula anomaly proposals.

The workbook edit in this file is evaluator-only.  It is intentionally not
imported by the Docker/M3 runtime, where repairs are executed through WPS GUI
actions.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import openpyxl

from mm_agents.recovery.formula import analyze_formula_artifact


def _different(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) > 1e-8
    return a != b


def main():
    suite = Path("task080_fault_suite")
    results = []
    for case in sorted(p for p in suite.iterdir() if p.is_dir()):
        fault_path, perfect_path = case / "fault.xlsx", case / "perfect.xlsx"
        truth_path = case / "ground_truth.json"
        if not fault_path.exists() or not truth_path.exists():
            continue
        report = analyze_formula_artifact(fault_path.read_bytes())
        predicted = report["root_cause"]
        truth = json.loads(truth_path.read_text())
        repaired = openpyxl.load_workbook(io.BytesIO(fault_path.read_bytes()), data_only=False)
        if predicted and predicted.get("expected_formula"):
            sheet, cell = predicted["artifact"].split("!", 1)
            repaired[sheet][cell] = predicted["expected_formula"]
        else:
            sheet, cell = truth["sheet"], truth["cell"]
        proposed_formula = repaired[sheet][cell].value
        # Perfect is read only after the prediction, solely for evaluator
        # measurement.  Formula caches are compared when available.
        perfect = openpyxl.load_workbook(perfect_path, data_only=True) if perfect_path.exists() else None
        fault_values = openpyxl.load_workbook(fault_path, data_only=True)
        affected, residual = [], []
        if perfect is not None:
            for ws in perfect.worksheets:
                fw, pw = fault_values[ws.title], perfect[ws.title]
                for row in range(1, max(fw.max_row, pw.max_row) + 1):
                    for col in range(1, max(fw.max_column, pw.max_column) + 1):
                        artifact = f"{ws.title}!{fw.cell(row, col).coordinate}"
                        if _different(fw.cell(row, col).value, pw.cell(row, col).value):
                            affected.append(artifact)
        results.append({
            "fault_id": truth["id"],
            "predicted_root": predicted and predicted["artifact"],
            "ground_truth_root": truth["root_cause_artifact"],
            "top1": bool(predicted and predicted["artifact"] == truth["root_cause_artifact"]),
            "expected_formula": predicted and predicted.get("expected_formula"),
            "formula_repaired_in_evaluator": proposed_formula == truth["original_formula"],
            "affected_count": len(affected),
            "runtime_oracle_used": False,
            "runtime_workbook_write": False,
        })
    payload = {
        "cases": len(results),
        "top1": sum(x["top1"] for x in results),
        "formula_repaired": sum(x["formula_repaired_in_evaluator"] for x in results),
        "runtime_oracle_used": False,
        "runtime_workbook_write": False,
        "results": results,
    }
    out = suite / "formula_localization_results_v2.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"cases": payload["cases"], "top1": payload["top1"], "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
