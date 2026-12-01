import json
import re
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries, get_column_letter

ROOT = Path.home() / "OSWorld-V2"
XLSX = ROOT / "cache/osworld_v2_assets/task_080/FY26_GTM_Planning_Model_Perfect_v2.xlsx"
OUT = ROOT / "task080_artifact_graph.json"

wb = load_workbook(XLSX, data_only=False)

CELL_REF = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+)(?::(\$?[A-Z]{1,3}\$?\d+))?"
)

def clean_ref(s):
    return s.replace("$", "")

def expand_ref(sheet, a, b=None):
    a = clean_ref(a)
    if not b:
        return [f"{sheet}!{a}"]
    b = clean_ref(b)
    min_col, min_row, max_col, max_row = range_boundaries(f"{a}:{b}")
    refs = []
    for row in range(min_row, max_row + 1):
        for col in range(min_col, max_col + 1):
            refs.append(f"{sheet}!{get_column_letter(col)}{row}")
    return refs

edges = []
formula_cells = 0

for ws in wb.worksheets:
    for row in ws.iter_rows():
        for cell in row:
            formula = cell.value
            if not isinstance(formula, str) or not formula.startswith("="):
                continue

            formula_cells += 1
            target = f"{ws.title}!{cell.coordinate}"

            for m in CELL_REF.finditer(formula):
                quoted_sheet, plain_sheet, a, b = m.groups()
                src_sheet = (quoted_sheet or plain_sheet or ws.title).strip()

                if src_sheet not in wb.sheetnames:
                    continue

                for source in expand_ref(src_sheet, a, b):
                    if source != target:
                        edges.append({
                            "source": source,
                            "target": target,
                            "relation": "formula_depends_on"
                        })

# 去重
seen = set()
unique = []
for e in edges:
    key = (e["source"], e["target"], e["relation"])
    if key not in seen:
        seen.add(key)
        unique.append(e)

payload = {
    "workbook": XLSX.name,
    "usage": "ORACLE_GROUND_TRUTH_ONLY_NOT_AGENT_INPUT",
    "formula_cells": formula_cells,
    "num_edges": len(unique),
    "edges": unique,
}

OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

print("FORMULA_CELLS =", formula_cells)
print("DEPENDENCY_EDGES =", len(unique))
print("OUTPUT =", OUT)
print("\nExamples:")
for e in unique[:30]:
    print(e["source"], "->", e["target"])
