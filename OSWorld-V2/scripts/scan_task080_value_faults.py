import shutil
import subprocess
from pathlib import Path
from collections import Counter
from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"
PERFECT = ROOT / "cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"
TMP = Path("/tmp/task080_value_fault_scan")

shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)

CHECK_SHEETS = [
    "Role_Assumptions",
    "Headcount_Plan",
    "Coverage_Model",
    "Summary",
    "Charts_Input",
]

def recalc(src, tag):
    copy = TMP / f"work_{tag}.xlsx"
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

    return out / copy.name

def diff(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) > 1e-8
    return a != b

baseline = load_workbook(
    recalc(PERFECT, "baseline"),
    data_only=True
)

formula_wb = load_workbook(PERFECT, data_only=False)
ws = formula_wb["Role_Assumptions"]

results = []

for row in range(4, 9):
    for col in range(2, 6):
        cell = ws.cell(row, col)
        value = cell.value

        if not isinstance(value, (int, float)):
            continue

        # 轻微扰动10%，保持数值仍然合理
        faulty_value = value * 1.10

        wb = load_workbook(PERFECT, data_only=False)
        wb["Role_Assumptions"][cell.coordinate] = faulty_value

        fault_path = TMP / f"fault_{cell.coordinate}.xlsx"
        wb.save(fault_path)

        try:
            calc = load_workbook(
                recalc(fault_path, f"fault_{cell.coordinate}"),
                data_only=True
            )
        except Exception:
            continue

        changed = []
        by_sheet = Counter()

        for sheet in CHECK_SHEETS:
            a = baseline[sheet]
            b = calc[sheet]

            for r in range(1, max(a.max_row, b.max_row) + 1):
                for c in range(1, max(a.max_column, b.max_column) + 1):
                    av = a.cell(r, c).value
                    bv = b.cell(r, c).value

                    if diff(av, bv):
                        artifact = f"{sheet}!{a.cell(r,c).coordinate}"
                        changed.append(artifact)
                        by_sheet[sheet] += 1

        results.append({
            "cell": f"Role_Assumptions!{cell.coordinate}",
            "role": ws.cell(row, 1).value,
            "original": value,
            "faulty": faulty_value,
            "changed": len(changed),
            "by_sheet": dict(by_sheet),
            "examples": changed[:10],
        })

results.sort(
    key=lambda x: x["changed"],
    reverse=True
)

print("===== VALUE-ONLY FAULT CANDIDATES =====")

for i, x in enumerate(results[:20], 1):
    print("\n" + "=" * 72)
    print("RANK   =", i)
    print("CELL   =", x["cell"])
    print("ROLE   =", x["role"])
    print("VALUE  =", x["original"], "->", x["faulty"])
    print("CHANGED=", x["changed"])
    print("BY SHEET =", x["by_sheet"])
    print("EXAMPLES =", ", ".join(x["examples"]))
