"""Audit saved Task080 value-fault runs for paper-grade GUI evidence.

This is an after-the-fact, read-only evaluator.  It never edits a runtime
workbook.  The perfect workbook is used only as an evaluator reference for
residual-error accounting.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import openpyxl


SHEETS = ["Role_Assumptions", "Headcount_Plan", "Coverage_Model", "Summary", "Charts_Input"]
CASES = ("B4", "B5", "B6", "C4", "C5", "C6", "C7")


def _task_dir(run_dir: Path) -> Path:
    return next(run_dir.rglob("tasks/080"))


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _recalc(source: Path, temp: Path, tag: str) -> Path:
    work = temp / f"{tag}.xlsx"
    out = temp / f"out_{tag}"
    profile = temp / f"profile_{tag}"
    out.mkdir()
    shutil.copy2(source, work)
    subprocess.run(
        [
            "soffice", f"-env:UserInstallation=file://{profile}", "--headless",
            "--convert-to", "xlsx:Calc MS Excel 2007 XML", "--outdir", str(out), str(work),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out / work.name


def _different(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) > 1e-8
    return left != right


def _cell_changes(source: Path, final: Path) -> list[dict[str, Any]]:
    before = openpyxl.load_workbook(source, data_only=False)
    after = openpyxl.load_workbook(final, data_only=False)
    changes = []
    for sheet in before.sheetnames:
        if sheet not in after.sheetnames:
            changes.append({"artifact": f"{sheet}!<sheet>", "before": "present", "after": "missing"})
            continue
        left, right = before[sheet], after[sheet]
        for row in range(1, max(left.max_row, right.max_row) + 1):
            for col in range(1, max(left.max_column, right.max_column) + 1):
                av = left.cell(row, col).value
                bv = right.cell(row, col).value
                if av != bv:
                    changes.append({
                        "artifact": f"{sheet}!{left.cell(row, col).coordinate}",
                        "before": av,
                        "after": bv,
                    })
    return changes


def _residuals(fault: Path, final: Path, perfect: Path, temp: Path, tag: str) -> tuple[list[str], list[str]]:
    fault_wb = openpyxl.load_workbook(_recalc(fault, temp, f"{tag}_fault"), data_only=True)
    final_wb = openpyxl.load_workbook(_recalc(final, temp, f"{tag}_final"), data_only=True)
    perfect_wb = openpyxl.load_workbook(_recalc(perfect, temp, f"{tag}_perfect"), data_only=True)
    affected, residual = [], []
    for sheet in SHEETS:
        fw, rw, pw = fault_wb[sheet], final_wb[sheet], perfect_wb[sheet]
        for row in range(1, max(fw.max_row, rw.max_row, pw.max_row) + 1):
            for col in range(1, max(fw.max_column, rw.max_column, pw.max_column) + 1):
                artifact = f"{sheet}!{fw.cell(row, col).coordinate}"
                fv, rv, pv = fw.cell(row, col).value, rw.cell(row, col).value, pw.cell(row, col).value
                if _different(fv, pv):
                    affected.append(artifact)
                    if _different(rv, pv):
                        residual.append(artifact)
    return affected, residual


def _trajectory_metrics(task_dir: Path) -> dict[str, Any]:
    rows = [_load_json(Path(line)) for line in []]  # keeps type checkers honest
    rows = [json.loads(line) for line in (task_dir / "traj.jsonl").read_text().splitlines() if line.strip()]
    actions = [row for row in rows if row.get("action") and row.get("action") != "ASK_USER"]
    recovery = [row for row in actions if row.get("phase") == "recovery"]
    forbidden = []
    for row in actions:
        action = str(row.get("action", ""))
        if not action.startswith("pyautogui."):
            forbidden.append({"phase": row.get("phase"), "action": action[:500]})
        if re.search(r"openpyxl|run_bash_script|subprocess|/home/user/Desktop/.*\.xlsx", action, re.I):
            forbidden.append({"phase": row.get("phase"), "action": action[:500]})
    focus_adapters = sum("recovery focus adapter" in str(row.get("response", "")) for row in recovery)
    return {
        "total_gui_actions_from_trajectory": len(actions),
        "recovery_gui_actions": len(recovery),
        "recovery_focus_adapter_actions": focus_adapters,
        "main_before_recovery_actions": sum(row.get("phase") == "main_before_recovery" for row in actions),
        "main_after_recovery_actions": sum(row.get("phase") == "main_after_recovery" for row in actions),
        "non_pyautogui_or_file_actions": forbidden,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--perfect", type=Path, default=Path("cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", nargs=3, metavar=("CASE", "RUN_DIR", "FAULT"), required=True)
    args = parser.parse_args()

    results = []
    with tempfile.TemporaryDirectory(prefix="task080_gui_audit_") as directory:
        temp = Path(directory)
        for case, run_text, fault_text in args.case:
            if case not in CASES:
                raise ValueError(f"unsupported case: {case}")
            run_dir, fault = Path(run_text), Path(fault_text)
            task_dir = _task_dir(run_dir)
            report = _load_json(task_dir / "recovery_report.json")
            root = report["root_cause"]["artifact"]
            candidates = [item.get("artifact") for item in report.get("candidates", [])]
            rank = candidates.index(root) + 1 if root in candidates else None
            changes = _cell_changes(fault, task_dir / "final_workbook.xlsx")
            affected, residual = _residuals(fault, task_dir / "final_workbook.xlsx", args.perfect, temp, case.lower())
            trajectory = _trajectory_metrics(task_dir)
            unrelated = [item for item in changes if item["artifact"] != root]
            results.append({
                "case": case,
                "run_dir": str(run_dir),
                "fault_workbook": str(fault),
                "root_cause": root,
                "root_cause_rank": rank,
                "candidate_count": len(candidates),
                "repair_verified": bool(report.get("recovery_verified")),
                "repair_actions": trajectory["recovery_gui_actions"],
                "total_actions": trajectory["total_gui_actions_from_trajectory"],
                "unrelated_edits": unrelated,
                "unrelated_edit_count": len(unrelated),
                "source_change_count": len(changes),
                "affected_artifacts": affected,
                "affected_count": len(affected),
                "residual_errors": residual,
                "residual_error_count": len(residual),
                "runtime_oracle_used": bool(report.get("runtime_oracle_used")),
                "runtime_workbook_write": bool(report.get("runtime_workbook_write")),
                "real_gui_trajectory": bool(trajectory["recovery_gui_actions"] > 0 and not trajectory["non_pyautogui_or_file_actions"]),
                "trajectory": trajectory,
                "official_score": report.get("official_score"),
            })
    results.sort(key=lambda item: item["case"])
    payload = {
        "cases": len(results),
        "runtime_verified": sum(item["repair_verified"] for item in results),
        "real_gui_verified": sum(item["real_gui_trajectory"] for item in results),
        "top1_localization": sum(item["root_cause_rank"] == 1 for item in results),
        "all_localized": sum(item["source_change_count"] == 1 and item["unrelated_edit_count"] == 0 and item["residual_error_count"] == 0 for item in results),
        "runtime_guards_clean": all(not item["runtime_oracle_used"] and not item["runtime_workbook_write"] for item in results),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# Task080 value-only GUI audit", "",
        "| Case | Root cause | Rank | Repair GUI actions | Total actions | Unrelated edits | Residual errors | Real GUI |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in results:
        lines.append(f"| {item['case']} | {item['root_cause']} | {item['root_cause_rank']} | {item['repair_actions']} | {item['total_actions']} | {item['unrelated_edit_count']} | {item['residual_error_count']} | {item['real_gui_trajectory']} |")
    lines += ["", f"Runtime verified: {payload['runtime_verified']}/{payload['cases']}", f"Real GUI verified: {payload['real_gui_verified']}/{payload['cases']}", f"Top-1 localization: {payload['top1_localization']}/{payload['cases']}", f"Localized/no-residual: {payload['all_localized']}/{payload['cases']}", f"Runtime guards clean: {payload['runtime_guards_clean']}", ""]
    args.out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
