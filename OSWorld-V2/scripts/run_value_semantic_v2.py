import os, re, json, base64
from pathlib import Path
from collections import defaultdict, deque
from openai import OpenAI
from json_repair import repair_json
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries, get_column_letter

ROOT = Path.home() / "OSWorld-V2"
XLSX = ROOT / "task080_value_faults/C4_value_only/fault.xlsx"
IMG = ROOT / "task080_pdf_pages/approved_role_assumptions.png"
SYMPTOM = "Summary!B7"

wb = load_workbook(XLSX, data_only=False)

REF_RE = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+)"
    r"(?::(\$?[A-Z]{1,3}\$?\d+))?"
)

VLOOKUP_RE = re.compile(
    r"VLOOKUP\(\s*"
    r"(?P<lookup>(?:(?:'[^']+'|[A-Za-z0-9_ ]+)!)?\$?[A-Z]{1,3}\$?\d+)"
    r"\s*,\s*"
    r"(?:(?:'(?P<qsheet>[^']+)'|(?P<sheet>[A-Za-z0-9_ ]+))!)"
    r"(?P<table>\$?[A-Z]{1,3}\$?\d+:\$?[A-Z]{1,3}\$?\d+)"
    r"\s*,\s*(?P<index>\d+)"
    r"\s*,\s*(?:FALSE|0)\s*\)",
    re.I,
)

def clean(x):
    return x.replace("$", "")

def same(a, b):
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    return a == b

def expand(sheet, a, b):
    a, b = clean(a), clean(b)
    c1, r1, c2, r2 = range_boundaries(f"{a}:{b}")
    return [
        f"{sheet}!{get_column_letter(c)}{r}"
        for r in range(r1, r2 + 1)
        for c in range(c1, c2 + 1)
    ]

rev = defaultdict(set)

for ws in wb.worksheets:
    for row in ws.iter_rows():
        for cell in row:
            f = cell.value
            if not isinstance(f, str) or not f.startswith("="):
                continue

            target = f"{ws.title}!{cell.coordinate}"

            # 精确 VLOOKUP
            for m in VLOOKUP_RE.finditer(f):
                lookup = clean(m.group("lookup"))
                if "!" in lookup:
                    ls, lc = lookup.rsplit("!", 1)
                    ls = ls.strip("'")
                else:
                    ls, lc = ws.title, lookup

                rev[target].add(f"{ls}!{lc}")
                lookup_value = wb[ls][lc].value

                ts = (m.group("qsheet") or m.group("sheet")).strip()
                table = clean(m.group("table"))
                c1, r1, c2, r2 = range_boundaries(table)
                idx = int(m.group("index"))
                result_col = c1 + idx - 1

                for r in range(r1, r2 + 1):
                    if same(wb[ts].cell(r, c1).value, lookup_value):
                        rev[target].add(
                            f"{ts}!{get_column_letter(c1)}{r}"
                        )
                        rev[target].add(
                            f"{ts}!{get_column_letter(result_col)}{r}"
                        )
                        break

            # 避免再次把整个 VLOOKUP table 当依赖
            masked = VLOOKUP_RE.sub("", f)

            for m in REF_RE.finditer(masked):
                qs, ps, a, b = m.groups()
                ss = (qs or ps or ws.title).strip()

                if ss not in wb.sheetnames:
                    continue

                sources = expand(ss, a, b) if b else [f"{ss}!{clean(a)}"]

                for src in sources:
                    if src != target:
                        rev[target].add(src)

# 从晚期症状反向追踪
distance = {SYMPTOM: 0}
q = deque([SYMPTOM])

while q:
    cur = q.popleft()
    for src in rev.get(cur, []):
        if src not in distance:
            distance[src] = distance[cur] + 1
            q.append(src)

print("SYMPTOM =", SYMPTOM)
print("UPSTREAM =", len(distance) - 1)

# DeepSeek Vision读取PDF
b64 = base64.b64encode(IMG.read_bytes()).decode()

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

resp = client.chat.completions.create(
    model="deepseek-v4-flash-vision-exp",
    messages=[{
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": """
Read the five rows under Approved role assumptions.
Return JSON only:
{"roles":[
{"role":"...", "annual_quota":0, "ramp":0.0,
 "productivity":1.0, "quota_carrying":"Yes"}
]}
Convert percentages to decimals.
Copy all numbers exactly.
"""
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}
            }
        ]
    }],
    max_tokens=1500,
)

data = json.loads(repair_json(resp.choices[0].message.content))

ws = wb["Role_Assumptions"]

rows = {
    str(ws[f"A{r}"].value).strip().casefold(): r
    for r in range(4, 9)
}

cols = {
    "annual_quota": "B",
    "ramp": "C",
    "productivity": "D",
    "quota_carrying": "E",
}

candidates = []

for rule in data["roles"]:
    role = rule["role"].strip()
    r = rows.get(role.casefold())

    if r is None:
        continue

    for field, col in cols.items():
        artifact = f"Role_Assumptions!{col}{r}"

        # 关键：不是晚期症状真实上游的参数直接忽略
        if artifact not in distance:
            continue

        actual = ws[f"{col}{r}"].value
        expected = rule[field]

        if field == "quota_carrying":
            match = str(actual).strip().casefold() == str(expected).strip().casefold()
        else:
            try:
                match = abs(float(actual) - float(expected)) < 1e-8
            except:
                match = actual == expected

        if not match:
            candidates.append({
                "artifact": artifact,
                "role": role,
                "field": field,
                "actual": actual,
                "expected": expected,
                "distance": distance[artifact],
            })

print("\n===== SEMANTIC ROOT CAUSE =====")

for i, x in enumerate(candidates, 1):
    print(f"RANK {i}: {x['artifact']}")
    print(" ROLE     =", x["role"])
    print(" FIELD    =", x["field"])
    print(" WORKBOOK =", x["actual"])
    print(" PDF      =", x["expected"])
    print(" DISTANCE =", x["distance"])

if candidates:
    print("\nROOT PREDICTION =", candidates[0]["artifact"])
else:
    print("\nNO MISMATCH")
