import json
import shutil
import subprocess
from pathlib import Path
from collections import Counter
from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"
PERFECT = ROOT / "cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"
OUTROOT = ROOT / "task080_fault_suite"
TMP = Path("/tmp/task080_fault_suite")

shutil.rmtree(OUTROOT, ignore_errors=True)
shutil.rmtree(TMP, ignore_errors=True)
OUTROOT.mkdir(parents=True)
TMP.mkdir(parents=True)

FAULTS = [
    {
        "id": "F4_wrong_role",
        "sheet": "Headcount_Plan",
        "cell": "F4",
        "replace": ("C4", "C9"),
        "type": "wrong_lookup_key",
    },
    {
        "id": "G4_wrong_criteria",
        "sheet": "Coverage_Model",
        "cell": "G4",
        "replace": ("B4", "B5"),
        "type": "wrong_sumifs_criterion",
    },
    {
        "id": "H4_wrong_operand",
        "sheet": "Coverage_Model",
        "cell": "H4",
        "replace": ("G4", "G5"),
        "type": "wrong_arithmetic_dependency",
    },
    {
        "id": "J4_wrong_denominator",
        "sheet": "Coverage_Model",
        "cell": "J4",
        "replace": ("I4", "I5"),
        "type": "wrong_denominator",
    },
    {
        "id": "B5_wrong_range",
        "sheet": "Summary",
        "cell": "B5",
        "replace": ("H4:H15", "H5:H15"),
        "type": "aggregation_range_omission",
    },
    {
        "id": "C4_wrong_group",
        "sheet": "Charts_Input",
        "cell": "C4",
        "replace": ("A4", "A5"),
        "type": "wrong_chart_grouping_key",
    },
]

CHECK_SHEETS = [
    "Headcount_Plan",
    "Coverage_Model",
    "Summary",
    "Charts_Input",
]

def recalc(src, tag):
    copy = TMP / f"{tag}.xlsx"
    shutil.copy2(src, copy)

    out = TMP / f"out_{tag}"
    profile = TMP / f"profile_{tag}"
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([
        "soffice",
        f"-env:UserInstallation=file://{profile}",
        "--headless",
        "--convert-to", "xlsx:Calc MS Excel 2007 XML",
        "--outdir", str(out),
        str(copy),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return out / f"{tag}.xlsx"

def changed(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) > 1e-8
    return a != b

# baseline
perfect_calc = load_workbook(recalc(PERFECT, "perfect"), data_only=True)

summary = []

for fault in FAULTS:
    wb = load_workbook(PERFECT, data_only=False)
    ws = wb[fault["sheet"]]

    original = ws[fault["cell"]].value
    old, new = fault["replace"]

    if old not in original:
        print(f"SKIP {fault['id']}: {old!r} not found")
        continue

    faulty = original.replace(old, new, 1)
    ws[fault["cell"]] = faulty

    case_dir = OUTROOT / fault["id"]
    case_dir.mkdir()

    fault_file = case_dir / "fault.xlsx"
    wb.save(fault_file)

    calc = load_workbook(recalc(fault_file, fault["id"]), data_only=True)

    diffs = []
    by_sheet = Counter()

    for sheet in CHECK_SHEETS:
        a = perfect_calc[sheet]
        b = calc[sheet]

        for r in range(1, max(a.max_row, b.max_row) + 1):
            for c in range(1, max(a.max_column, b.max_column) + 1):
                av = a.cell(r, c).value
                bv = b.cell(r, c).value

                if changed(av, bv):
                    artifact = f"{sheet}!{a.cell(r,c).coordinate}"
                    diffs.append({
                        "artifact": artifact,
                        "perfect": av,
                        "faulty": bv,
                    })
                    by_sheet[sheet] += 1

    meta = {
        **fault,
        "root_cause_artifact": f"{fault['sheet']}!{fault['cell']}",
        "original_formula": original,
        "faulty_formula": faulty,
        "changed_count": len(diffs),
        "changed_by_sheet": dict(by_sheet),
        "affected_artifacts": [x["artifact"] for x in diffs],
        "changes": diffs,
    }

    (case_dir / "ground_truth.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )

    summary.append(meta)

    print("\n" + "=" * 75)
    print("FAULT =", fault["id"])
    print("ROOT  =", meta["root_cause_artifact"])
    print("GOOD  =", original)
    print("BAD   =", faulty)
    print("CHANGED =", len(diffs))
    print("BY SHEET =", dict(by_sheet))

    for x in diffs[:12]:
        print(
            f"  {x['artifact']}: "
            f"{x['perfect']} -> {x['faulty']}"
        )

(OUTROOT / "suite_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\nSUITE COMPLETE =", len(summary))
print("OUTPUT =", OUTROOT)
