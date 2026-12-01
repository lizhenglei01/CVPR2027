import json
import re
from collections import Counter, defaultdict, deque
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string

ROOT = Path.home() / "OSWorld-V2"
XLSX = ROOT / "task080_fault_cases/F4_C9/FY26_GTM_Planning_Model_F4_C9.xlsx"
GRAPH = ROOT / "task080_fault_cases/F4_C9/runtime_artifact_graph.json"

wb = load_workbook(XLSX, data_only=False)
graph = json.load(open(GRAPH))

REF_RE = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+)"
    r"(?::(\$?[A-Z]{1,3}\$?\d+))?"
)

CELL_RE = re.compile(r"(\$?)([A-Z]{1,3})(\$?)(\d+)")

def normalize_ref(ref, base_row, base_col):
    m = CELL_RE.fullmatch(ref)
    if not m:
        return ref

    abs_col, col, abs_row, row = m.groups()
    col_idx = column_index_from_string(col)
    row = int(row)

    if abs_col:
        c = f"CABS{col_idx}"
    else:
        c = f"C[{col_idx-base_col:+d}]"

    if abs_row:
        r = f"RABS{row}"
    else:
        r = f"R[{row-base_row:+d}]"

    return r + c

def formula_signature(ws, cell):
    formula = cell.value

    def repl(m):
        qsheet, psheet, a, b = m.groups()
        sheet = qsheet or psheet

        # 外部 sheet 名保留
        prefix = f"{sheet}!" if sheet else ""

        aa = normalize_ref(a, cell.row, cell.column)

        if b:
            bb = normalize_ref(b, cell.row, cell.column)
            return prefix + aa + ":" + bb

        return prefix + aa

    return REF_RE.sub(repl, formula)

# downstream graph
adj = defaultdict(set)
for e in graph["edges"]:
    adj[e["source"]].add(e["target"])

def downstream(start):
    seen = set()
    q = deque([start])
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, set()):
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen

groups = defaultdict(list)

for ws in wb.worksheets:
    for row in ws.iter_rows():
        for cell in row:
            if isinstance(cell.value, str) and cell.value.startswith("="):
                sig = formula_signature(ws, cell)
                groups[(ws.title, cell.column)].append((cell, sig))

candidates = []

for (sheet, col), items in groups.items():
    if len(items) < 4:
        continue

    counts = Counter(sig for _, sig in items)
    majority_sig, majority_n = counts.most_common(1)[0]

    # 至少60%的同行公式遵循同一种结构，才视作模板
    if majority_n / len(items) < 0.60:
        continue

    for cell, sig in items:
        if sig == majority_sig:
            continue

        artifact = f"{sheet}!{cell.coordinate}"
        ds = downstream(artifact)

        candidates.append({
            "artifact": artifact,
            "formula": cell.value,
            "signature": sig,
            "majority_signature": majority_sig,
            "group_size": len(items),
            "majority_count": majority_n,
            "downstream": len(ds),
        })

candidates.sort(
    key=lambda x: (x["downstream"], x["majority_count"]),
    reverse=True
)

print("===== RUNTIME ROOT-CAUSE CANDIDATES =====")

for i, x in enumerate(candidates[:20], 1):
    print()
    print(f"RANK {i}: {x['artifact']}")
    print("FORMULA    =", x["formula"])
    print("DOWNSTREAM =", x["downstream"])
    print(
        "TEMPLATE   =",
        f"{x['majority_count']}/{x['group_size']} neighboring formulas agree"
    )
    print("THIS SIG   =", x["signature"])
    print("NORMAL SIG =", x["majority_signature"])
