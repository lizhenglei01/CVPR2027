"""Offline multi-fault repair evaluation for Task080 value-only cases.

This script evaluates the same artifact analyzer used at runtime, then applies
only the predicted candidate in a temporary workbook for measurement.  The
temporary openpyxl edit is deliberately an offline evaluator operation; it is
not imported by the Docker runner.  Perfect is read only after prediction to
measure propagation and residuals.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import openpyxl

from mm_agents.recovery.task080 import analyze_task080_artifact, _read_pdf_constraints


SHEETS = ["Role_Assumptions", "Headcount_Plan", "Coverage_Model", "Summary", "Charts_Input"]


def _recalc(path: Path, temp: Path, tag: str) -> openpyxl.Workbook:
    source = temp / f"{tag}.xlsx"
    out = temp / f"out_{tag}"
    profile = temp / f"profile_{tag}"
    out.mkdir()
    if path.resolve() != source.resolve():
        shutil.copy2(path, source)
    subprocess.run(
        ["soffice", f"-env:UserInstallation=file://{profile}", "--headless", "--convert-to",
         "xlsx:Calc MS Excel 2007 XML", "--outdir", str(out), str(source)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return openpyxl.load_workbook(out / source.name, data_only=True)


def _different(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) > 1e-8
    return left != right


def _propagation(fault: openpyxl.Workbook, repaired: openpyxl.Workbook,
                 perfect: openpyxl.Workbook) -> tuple[list[str], list[str]]:
    affected, residual = [], []
    for sheet in SHEETS:
        fw, rw, pw = fault[sheet], repaired[sheet], perfect[sheet]
        for row in range(1, max(fw.max_row, rw.max_row, pw.max_row) + 1):
            for col in range(1, max(fw.max_column, rw.max_column, pw.max_column) + 1):
                artifact = f"{sheet}!{fw.cell(row, col).coordinate}"
                fv, rv, pv = fw.cell(row, col).value, rw.cell(row, col).value, pw.cell(row, col).value
                if _different(fv, pv):
                    affected.append(artifact)
                    if _different(rv, pv):
                        residual.append(artifact)
    return affected, residual


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, default=Path("task080_value_fault_suite"))
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--perfect", type=Path, required=True)
    parser.add_argument("--roles-json", type=Path,
                        help="Optional previously extracted PDF constraints; not workbook ground truth.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.roles_json:
        roles = json.loads(args.roles_json.read_text())
    else:
        roles = _read_pdf_constraints(
            args.pdf.read_bytes(),
            os.environ["DEEPSEEK_API_KEY"],
            os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            os.environ.get("DEEPSEEK_VISION_MODEL", "deepseek-v4-flash-vision-exp"),
        )
    results = []

    with tempfile.TemporaryDirectory(prefix="task080_value_suite_") as directory:
        temp = Path(directory)
        perfect = _recalc(args.perfect, temp, "perfect")
        for case in sorted(p for p in args.suite.iterdir() if p.is_dir()):
            fault_path = case / "fault.xlsx"
            truth_path = case / "ground_truth.json"
            if not fault_path.exists() or not truth_path.exists():
                continue
            report = analyze_task080_artifact(
                fault_path.read_bytes(), args.pdf.read_bytes(), api_key="", base_url="", model="",
                pdf_roles=roles,
            )
            # Prediction is complete before reading ground truth.
            predicted = report["candidates"][0]
            workbook = openpyxl.load_workbook(io.BytesIO(fault_path.read_bytes()), data_only=False)
            workbook[predicted["sheet"]][predicted["cell"]] = predicted["expected"]
            repaired_path = temp / f"{case.name}_repaired.xlsx"
            workbook.save(repaired_path)
            fault = _recalc(fault_path, temp, f"{case.name}_fault")
            repaired = _recalc(repaired_path, temp, f"{case.name}_repaired")
            affected, residual = _propagation(fault, repaired, perfect)
            truth = json.loads(truth_path.read_text())
            results.append({
                "fault_id": truth["id"],
                "predicted_root": predicted["artifact"],
                "ground_truth_root": truth["root_cause_artifact"],
                "top1": predicted["artifact"] == truth["root_cause_artifact"],
                "source_edit_count": 1,
                "affected_count": len(affected),
                "recovered_count": len(affected) - len(residual),
                "residual_count": len(residual),
                "localized_recovery": predicted["artifact"] == truth["root_cause_artifact"] and not residual,
                "affected_artifacts": affected,
                "residual_artifacts": residual,
            })

    payload = {
        "cases": len(results),
        "top1": sum(item["top1"] for item in results),
        "localized_recovery": sum(item["localized_recovery"] for item in results),
        "runtime_oracle_used": False,
        "runtime_workbook_write": False,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({k: payload[k] for k in ("cases", "top1", "localized_recovery")}, indent=2))
    print(f"OUTPUT: {args.out}")


if __name__ == "__main__":
    main()
