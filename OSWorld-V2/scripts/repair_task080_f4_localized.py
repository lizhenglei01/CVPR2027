from pathlib import Path
from openpyxl import load_workbook
from openpyxl.formula.translate import Translator

ROOT = Path.home() / "OSWorld-V2"

SRC = ROOT / "task080_fault_cases/F4_C9/FY26_GTM_Planning_Model_F4_C9.xlsx"
OUT = ROOT / "task080_fault_cases/F4_C9/FY26_GTM_Planning_Model_F4_C9_recovered.xlsx"

wb = load_workbook(SRC, data_only=False)
ws = wb["Headcount_Plan"]

faulty = ws["F4"].value

# F5 属于同一公式模板，向上平移一行得到 F4 的候选修复公式
reference = ws["F5"].value
repaired = Translator(reference, origin="F5").translate_formula("F4")

ws["F4"] = repaired
wb.save(OUT)

print("ROOT CAUSE = Headcount_Plan!F4")
print("FAULTY     =", faulty)
print("REFERENCE  =", reference)
print("REPAIRED   =", repaired)
print("OUTPUT     =", OUT)
