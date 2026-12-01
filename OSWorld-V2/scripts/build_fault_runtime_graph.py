import json
import re
from pathlib import Path
from collections import defaultdict, deque
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries, get_column_letter

ROOT = Path.home() / "OSWorld-V2"
XLSX = ROOT / "task080_fault_cases/F4_C9/FY26_GTM_Planning_Model_F4_C9.xlsx"
OUT = ROOT / "task080_fault_cases/F4_C9/runtime_artifact_graph.json"

wb = load_workbook(XLSX, data_only=False)

CELL_REF = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+)(?::(\$?[A-Z]{1,3}\$?\d+))?"
)

def clean(x):
    return x.replace("$", "")

def expand(sheet, a, b=None):
    a = clean(a)
    if not b:
        return [f"{sheet}!{a}"]

    b = clean(b)
    min_col, min_row, max_col, max_row = range_boundaries(f"{a}:{b}")

    return [
        f"{sheet}!{get_column_letter(c)}{r}"
        for r in range(min_row, max_row + 1)
        for c in range(min_col, max_col + 1)
    ]

edges = []
formulas = {}

for ws in wb.worksheets:
    for row in ws.iter_rows():
        for cell in row:
            value = cell.value

            if not isinstance(value, str) or not value.startswith("="):
                continue

            target = f"{ws.title}!{cell.coordinate}"
            formulas[target] = value

            for m in CELL_REF.finditer(value):
                quoted_sheet, plain_sheet, a, b = m.groups()
                src_sheet = (quoted_sheet or plain_sheet or ws.title).strip()

                if src_sheet not in wb.sheetnames:
                    continue

                for source in expand(src_sheet, a, b):
                    if source != target:
                        edges.append({
                            "source": source,
                            "target": target,
                            "relation": "formula_depends_on"
                        })

# 去重
unique = []
seen = set()

for e in edges:
    k = (e["source"], e["target"])
    if k not in seen:
        seen.add(k)
        unique.append(e)

payload = {
    "source": XLSX.name,
    "uses_perfect_workbook": False,
    "formula_cells": len(formulas),
    "num_edges": len(unique),
    "formulas": formulas,
    "edges": unique,
}

OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

# 检查 F4 的结构下游
adj = defaultdict(set)
for e in unique:
    adj[e["source"]].add(e["target"])

start = "Headcount_Plan!F4"
seen = set()
q = deque([start])

while q:
    cur = q.popleft()
    for nxt in adj[cur]:
        if nxt not in seen:
            seen.add(nxt)
            q.append(nxt)

print("RUNTIME GRAPH BUILT")
print("FORMULAS =", len(formulas))
print("EDGES =", len(unique))
print("F4 FORMULA =", formulas.get(start))
print("F4 STRUCTURAL DOWNSTREAM =", len(seen))
print("OUTPUT =", OUT)
