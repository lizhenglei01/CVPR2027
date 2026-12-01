"""After-the-fact evaluator for a saved real-GUI Task080 recovery.

The perfect workbook is accepted here only as an evaluator reference.  This
script is never imported by the runtime recovery runner and performs no
workbook writes outside temporary recalculation files.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import openpyxl


SHEETS = ["Role_Assumptions", "Headcount_Plan", "Coverage_Model", "Summary", "Charts_Input"]


def _recalc(source: Path, temp: Path, tag: str) -> Path:
    work = temp / f"{tag}.xlsx"
    out = temp / f"out_{tag}"
    profile = temp / f"profile_{tag}"
    out.mkdir()
    shutil.copy2(source, work)
    subprocess.run(
        [
            "soffice",
            f"-env:UserInstallation=file://{profile}",
            "--headless",
            "--convert-to",
            "xlsx:Calc MS Excel 2007 XML",
            "--outdir",
            str(out),
            str(work),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out / work.name


def _different(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) > 1e-8
    return left != right


def _value_changes(source: Path, final: Path) -> list[dict[str, Any]]:
    before = openpyxl.load_workbook(source, data_only=False)
    after = openpyxl.load_workbook(final, data_only=False)
    changes = []
    for sheet in before.sheetnames:
        a, b = before[sheet], after[sheet]
        for row in range(1, max(a.max_row, b.max_row) + 1):
            for col in range(1, max(a.max_column, b.max_column) + 1):
                av, bv = a.cell(row, col).value, b.cell(row, col).value
                if av != bv:
                    changes.append({"artifact": f"{sheet}!{a.cell(row, col).coordinate}", "before": av, "after": bv})
    return changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fault", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--perfect", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="task080_gui_eval_") as directory:
        temp = Path(directory)
        fault = openpyxl.load_workbook(_recalc(args.fault, temp, "fault"), data_only=True)
        final = openpyxl.load_workbook(_recalc(args.final, temp, "final"), data_only=True)
        perfect = openpyxl.load_workbook(_recalc(args.perfect, temp, "perfect"), data_only=True)
        affected, recovered, residual = [], [], []
        for sheet in SHEETS:
            fw, rw, pw = fault[sheet], final[sheet], perfect[sheet]
            for row in range(1, max(fw.max_row, rw.max_row, pw.max_row) + 1):
                for col in range(1, max(fw.max_column, rw.max_column, pw.max_column) + 1):
                    coord = f"{sheet}!{fw.cell(row, col).coordinate}"
                    fv, rv, pv = fw.cell(row, col).value, rw.cell(row, col).value, pw.cell(row, col).value
                    if _different(fv, pv):
                        affected.append(coord)
                        if _different(rv, pv):
                            residual.append(coord)
                        else:
                            recovered.append(coord)
        changes = _value_changes(args.fault, args.final)
        result = {
            "source_value_formula_changes": changes,
            "source_change_count": len(changes),
            "fault_affected_artifacts": affected,
            "affected_count": len(affected),
            "recovered_count": len(recovered),
            "residual_errors": residual,
            "residual_count": len(residual),
            "localized_gui_recovery_success": len(changes) == 1 and len(residual) == 0,
        }
        import json

        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
