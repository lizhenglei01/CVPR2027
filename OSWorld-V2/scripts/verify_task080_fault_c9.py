import shutil
import subprocess
from pathlib import Path
from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"

PERFECT = ROOT / "cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"
FAULT = ROOT / "task080_fault_cases/F4_C9/FY26_GTM_Planning_Model_F4_C9.xlsx"

TMP = Path("/tmp/task080_verify_c9")
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)

def recalc(src, name):
    src_copy = TMP / name
    shutil.copy2(src, src_copy)

    out = TMP / f"out_{name}"
    profile = TMP / f"profile_{name}"
    out.mkdir()

    subprocess.run([
        "soffice",
        f"-env:UserInstallation=file://{profile}",
        "--headless",
        "--convert-to", "xlsx:Calc MS Excel 2007 XML",
        "--outdir", str(out),
        str(src_copy),
    ], check=True)

    return out / name

p = load_workbook(recalc(PERFECT, "perfect.xlsx"), data_only=True)
f = load_workbook(recalc(FAULT, "fault.xlsx"), data_only=True)

changed = []

for sheet in ["Headcount_Plan", "Coverage_Model", "Summary", "Charts_Input"]:
    ws1 = p[sheet]
    ws2 = f[sheet]

    for row in range(1, max(ws1.max_row, ws2.max_row) + 1):
        for col in range(1, max(ws1.max_column, ws2.max_column) + 1):
            a = ws1.cell(row, col).value
            b = ws2.cell(row, col).value

            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                diff = abs(float(a) - float(b)) > 1e-8
            else:
                diff = a != b

            if diff:
                changed.append(
                    f"{sheet}!{ws1.cell(row,col).coordinate}: {a} -> {b}"
                )

print("CHANGED =", len(changed))
for x in changed:
    print(x)
