import json
import re
from collections import defaultdict, Counter, deque
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string

ROOT = Path.home() / "OSWorld-V2"
XLSX = ROOT / "task080_fault_cases/F4_C9/FY26_GTM_Planning_Model_F4_C9.xlsx"
GRAPH = ROOT / "task080_fault_cases/F4_C9/runtime_artifact_graph.json"

SYMPTOM = "Summary!B7"

wb = load_workbook(XLSX, data_only=False)
g = json.load(open(GRAPH))

# ---------- dependency graph ----------
rev = defaultdict(set)

for e in g["edges"]:
    rev[e["target"]].add(e["source"])

# 从晚期 symptom 反向 BFS
distance = {SYMPTOM: 0}
q = deque([SYMPTOM])

while q:
    cur = q.popleft()
    for prev in rev.get(cur, []):
        if prev not in distance:
            distance[prev] = distance[cur] + 1
            q.append(prev)

ancestors = set(distance) - {SYMPTOM}

# ---------- formula-template anomaly ----------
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

    c = f"CABS{col_idx}" if abs_col else f"C[{col_idx-base_col:+d}]"
    r = f"RABS{row}" if abs_row else f"R[{row-base_row:+d}]"

    return r + c

def signature(cell):
    formula = cell.value

    def repl(m):
        qsheet, psheet, a, b = m.groups()
        sheet = qsheet or psheet
        prefix = f"{sheet}!" if sheet else ""

        aa = normalize_ref(a, cell.row, cell.column)

        if b:
            bb = normalize_ref(b, cell.row, cell.column)
            return prefix + aa + ":" + bb

        return prefix + aa

    return REF_RE.sub(repl, formula)

groups = defaultdict(list)
cells = {}

for ws in wb.worksheets:
    for row in ws.iter_rows():
        for cell in row:
            if isinstance(cell.value, str) and cell.value.startswith("="):
                artifact = f"{ws.title}!{cell.coordinate}"
                sig = signature(cell)
                groups[(ws.title, cell.column)].append((artifact, sig))
                cells[artifact] = (cell.value, sig)

candidates = []

for artifact in ancestors:
    if artifact not in cells:
        continue

    sheet, coord = artifact.split("!", 1)
    cell = wb[sheet][coord]

    items = groups[(sheet, cell.column)]

    if len(items) < 4:
        continue

    counts = Counter(sig for _, sig in items)
    majority_sig, majority_n = counts.most_common(1)[0]

    ratio = majority_n / len(items)
    formula, sig = cells[artifact]

    if ratio >= 0.60 and sig != majority_sig:
        candidates.append({
            "artifact": artifact,
            "distance": distance[artifact],
            "formula": formula,
            "support": f"{majority_n}/{len(items)}",
            "signature": sig,
            "normal_signature": majority_sig,
        })

candidates.sort(key=lambda x: (x["distance"], -int(x["support"].split("/")[0])))

print("SYMPTOM =", SYMPTOM)
print("UPSTREAM ARTIFACTS =", len(ancestors))
print()
print("===== DELAYED ROOT-CAUSE CANDIDATES =====")

for i, x in enumerate(candidates, 1):
    print(f"\nRANK {i}: {x['artifact']}")
    print("DISTANCE =", x["distance"])
    print("FORMULA  =", x["formula"])
    print("TEMPLATE =", x["support"])
    print("THIS SIG =", x["signature"])
    print("NORMAL   =", x["normal_signature"])
