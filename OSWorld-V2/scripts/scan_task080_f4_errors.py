import shutil
import subprocess
from pathlib import Path
from collections import Counter
from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"
SRC = ROOT / "cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"
TMP = Path("/tmp/task080_f4_scan")
TMP.mkdir(parents=True, exist_ok=True)

KEY_SHEETS = ["Headcount_Plan", "Coverage_Model", "Summary", "Charts_Input"]

def recalc(src, tag):
    outdir = TMP / f"out_{tag}"
    profile = TMP / f"profile_{tag}"
    shutil.rmtree(outdir, ignore_errors=True)
    shutil.rmtree(profile, ignore_errors=True)
    outdir.mkdir(parents=True)

    subprocess.run([
        "soffice",
        f"-env:UserInstallation=file://{profile}",
        "--headless",
        "--convert-to", "xlsx:Calc MS Excel 2007 XML",
        "--outdir", str(outdir),
        str(src),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return outdir / src.name

def different(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) > 1e-8
    return a != b

# Baseline
base_src = TMP / "baseline.xlsx"
shutil.copy2(SRC, base_src)
base_calc = recalc(base_src, "baseline")
base = load_workbook(base_calc, data_only=True)

formula_wb = load_workbook(SRC, data_only=False)
ws = formula_wb["Headcount_Plan"]

original_formula = ws["F4"].value
print("ORIGINAL F4 FORMULA =", original_formula)
print("ORIGINAL ROLE C4   =", ws["C4"].value)
print()

for row in range(5, 15):
    role = ws[f"C{row}"].value
    if role in (None, ""):
        continue

    wb = load_workbook(SRC, data_only=False)
    f = wb["Headcount_Plan"]["F4"].value

    candidate_formula = f.replace("C4", f"C{row}", 1)
    wb["Headcount_Plan"]["F4"] = candidate_formula

    candidate_src = TMP / f"candidate_C{row}.xlsx"
    wb.save(candidate_src)

    try:
        candidate_calc = recalc(candidate_src, f"C{row}")
        cand = load_workbook(candidate_calc, data_only=True)
    except Exception as e:
        print(f"C{row}: RECALC FAILED: {e}")
        continue

    base_f4 = base["Headcount_Plan"]["F4"].value
    cand_f4 = cand["Headcount_Plan"]["F4"].value

    # 只保留仍然得到正常数值的“隐蔽错误”
    if not isinstance(cand_f4, (int, float)):
        print(f"C{row}: role={role!r} -> invalid F4={cand_f4!r}")
        continue

    changed = []
    by_sheet = Counter()

    for sheet in KEY_SHEETS:
        bws = base[sheet]
        cws = cand[sheet]

        max_row = max(bws.max_row, cws.max_row)
        max_col = max(bws.max_column, cws.max_column)

        for r in range(1, max_row + 1):
            for c in range(1, max_col + 1):
                bv = bws.cell(r, c).value
                cv = cws.cell(r, c).value

                if different(bv, cv):
                    coord = bws.cell(r, c).coordinate
                    changed.append((sheet, coord, bv, cv))
                    by_sheet[sheet] += 1

    print("=" * 75)
    print(f"CANDIDATE: C4 -> C{row}")
    print("ROLE      :", role)
    print("FORMULA   :", candidate_formula)
    print("F4        :", base_f4, "->", cand_f4)
    print("CHANGED   :", len(changed))
    print("BY SHEET  :", dict(by_sheet))

    for sheet, coord, before, after in changed[:12]:
        print(f"  {sheet}!{coord}: {before} -> {after}")
