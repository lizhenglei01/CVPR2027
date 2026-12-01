import shutil
import subprocess
from pathlib import Path
from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"

FAULT = ROOT / "task080_value_faults/C4_value_only/fault.xlsx"
RECOVERED = ROOT / "task080_value_faults/C4_value_only/recovered.xlsx"
PERFECT = ROOT / "cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"

TMP = Path("/tmp/task080_value_recovery")
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)

CHECK_SHEETS = [
    "Role_Assumptions",
    "Headcount_Plan",
    "Coverage_Model",
    "Summary",
    "Charts_Input",
]

# ============================================================
# 1. Localized repair
# PDF semantic constraint: Enterprise ramp = 55%
# ============================================================

wb = load_workbook(FAULT, data_only=False)

before = wb["Role_Assumptions"]["C4"].value
wb["Role_Assumptions"]["C4"] = 0.55
after = wb["Role_Assumptions"]["C4"].value

wb.save(RECOVERED)

print("===== LOCALIZED REPAIR =====")
print("ROOT =", "Role_Assumptions!C4")
print("BEFORE =", before)
print("AFTER  =", after)
print("OUTPUT =", RECOVERED)


# ============================================================
# 2. 确认源文件层面只改了一个 cell
# ============================================================

wf = load_workbook(FAULT, data_only=False)
wr = load_workbook(RECOVERED, data_only=False)

source_changes = []

for sheet in wf.sheetnames:
    a = wf[sheet]
    b = wr[sheet]

    max_row = max(a.max_row, b.max_row)
    max_col = max(a.max_column, b.max_column)

    for r in range(1, max_row + 1):
        for c in range(1, max_col + 1):
            va = a.cell(r, c).value
            vb = b.cell(r, c).value

            if va != vb:
                source_changes.append(
                    (
                        f"{sheet}!{a.cell(r,c).coordinate}",
                        va,
                        vb,
                    )
                )

print("\n===== SOURCE EDIT SIZE =====")
print("CHANGED CELLS =", len(source_changes))

for artifact, old, new in source_changes:
    print(artifact, ":", old, "->", new)


# ============================================================
# 3. LibreOffice recalculation
# ============================================================

def recalc(src, tag):
    work = TMP / f"work_{tag}.xlsx"
    shutil.copy2(src, work)

    out = TMP / f"out_{tag}"
    profile = TMP / f"profile_{tag}"

    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([
        "soffice",
        f"-env:UserInstallation=file://{profile}",
        "--headless",
        "--convert-to",
        "xlsx:Calc MS Excel 2007 XML",
        "--outdir",
        str(out),
        str(work),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return out / work.name


fault_calc = load_workbook(
    recalc(FAULT, "fault"),
    data_only=True,
)

recovered_calc = load_workbook(
    recalc(RECOVERED, "recovered"),
    data_only=True,
)

perfect_calc = load_workbook(
    recalc(PERFECT, "perfect"),
    data_only=True,
)


def different(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) > 1e-8
    return a != b


# ============================================================
# 4. 找出 fault 真正污染的 artifact
# Perfect 只在这里作为 evaluator oracle
# ============================================================

affected = []

for sheet in CHECK_SHEETS:
    f = fault_calc[sheet]
    p = perfect_calc[sheet]

    max_row = max(f.max_row, p.max_row)
    max_col = max(f.max_column, p.max_column)

    for r in range(1, max_row + 1):
        for c in range(1, max_col + 1):
            fv = f.cell(r, c).value
            pv = p.cell(r, c).value

            if different(fv, pv):
                affected.append(
                    (
                        sheet,
                        f.cell(r, c).coordinate,
                        fv,
                        pv,
                    )
                )

print("\n===== FAULT PROPAGATION =====")
print("AFFECTED ARTIFACTS =", len(affected))


# ============================================================
# 5. 检查全部 affected artifact 是否恢复
# ============================================================

recovered_n = 0

print("\n===== RECOVERY RESULTS =====")

for sheet, coord, faulty_value, perfect_value in affected:
    rv = recovered_calc[sheet][coord].value

    match = not different(rv, perfect_value)

    if match:
        recovered_n += 1

    print(
        f"{sheet}!{coord}: "
        f"fault={faulty_value} "
        f"recovered={rv} "
        f"target={perfect_value} "
        f"match={match}"
    )


# ============================================================
# 6. 检查修复后是否仍有任何 residual error
# ============================================================

residual = []

for sheet in CHECK_SHEETS:
    rws = recovered_calc[sheet]
    pws = perfect_calc[sheet]

    max_row = max(rws.max_row, pws.max_row)
    max_col = max(rws.max_column, pws.max_column)

    for r in range(1, max_row + 1):
        for c in range(1, max_col + 1):
            rv = rws.cell(r, c).value
            pv = pws.cell(r, c).value

            if different(rv, pv):
                residual.append(
                    f"{sheet}!{rws.cell(r,c).coordinate}"
                )

print("\n===== FINAL SUMMARY =====")
print("SOURCE EDITS =", len(source_changes))
print("FAULT AFFECTED =", len(affected))
print("RECOVERED =", f"{recovered_n}/{len(affected)}")
print("RESIDUAL ERRORS =", len(residual))
print(
    "LOCALIZED SEMANTIC RECOVERY SUCCESS =",
    len(source_changes) == 1
    and recovered_n == len(affected)
    and len(residual) == 0
)

if residual:
    print("RESIDUAL =", residual[:20])
