import shutil
import subprocess
from pathlib import Path
from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"

FAULT = ROOT / "task080_fault_cases/F4_C9/FY26_GTM_Planning_Model_F4_C9.xlsx"
RECOVERED = ROOT / "task080_fault_cases/F4_C9/FY26_GTM_Planning_Model_F4_C9_recovered.xlsx"
PERFECT = ROOT / "cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"

AFFECTED = [
    "Headcount_Plan!F4",
    "Coverage_Model!G4",
    "Coverage_Model!H4",
    "Coverage_Model!J4",
    "Summary!B5",
    "Summary!B7",
    "Charts_Input!C4",
    "Charts_Input!G4",
]

# 1. 检查修复前后公式到底改了几个 cell
wf = load_workbook(FAULT, data_only=False)
wr = load_workbook(RECOVERED, data_only=False)

formula_changes = []

for sheet in wf.sheetnames:
    a = wf[sheet]
    b = wr[sheet]

    for row in range(1, max(a.max_row, b.max_row) + 1):
        for col in range(1, max(a.max_column, b.max_column) + 1):
            va = a.cell(row, col).value
            vb = b.cell(row, col).value

            if va != vb:
                formula_changes.append(
                    f"{sheet}!{a.cell(row,col).coordinate}: {va} -> {vb}"
                )

print("===== LOCAL REPAIR SIZE =====")
print("CHANGED CELLS =", len(formula_changes))
for x in formula_changes:
    print(x)

# 2. LibreOffice 重算 recovered 和 perfect
TMP = Path("/tmp/task080_recovery_verify")
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)

def recalc(src, name):
    copy = TMP / name
    shutil.copy2(src, copy)

    out = TMP / f"out_{name}"
    profile = TMP / f"profile_{name}"
    out.mkdir()

    subprocess.run([
        "soffice",
        f"-env:UserInstallation=file://{profile}",
        "--headless",
        "--convert-to", "xlsx:Calc MS Excel 2007 XML",
        "--outdir", str(out),
        str(copy),
    ], check=True, stdout=subprocess.DEVNULL)

    return out / name

recovered_calc = load_workbook(
    recalc(RECOVERED, "recovered.xlsx"),
    data_only=True
)

perfect_calc = load_workbook(
    recalc(PERFECT, "perfect.xlsx"),
    data_only=True
)

print("\n===== AFFECTED ARTIFACT RECOVERY =====")

ok = 0

for artifact in AFFECTED:
    sheet, coord = artifact.split("!")
    rv = recovered_calc[sheet][coord].value
    pv = perfect_calc[sheet][coord].value

    if isinstance(rv, (int, float)) and isinstance(pv, (int, float)):
        match = abs(float(rv) - float(pv)) < 1e-8
    else:
        match = rv == pv

    print(f"{artifact}: recovered={rv} perfect={pv} match={match}")

    if match:
        ok += 1

print()
print("RECOVERED =", f"{ok}/{len(AFFECTED)}")
print("LOCALIZED_REPAIR_SUCCESS =", ok == len(AFFECTED) and len(formula_changes) == 1)
