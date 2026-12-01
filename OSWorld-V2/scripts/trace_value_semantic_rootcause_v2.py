import os
import re
import json
import base64
from pathlib import Path
from collections import defaultdict, deque

from openai import OpenAI
from json_repair import repair_json
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries, get_column_letter

ROOT = Path.home() / "OSWorld-V2"

XLSX = ROOT / "task080_value_faults/C4_value_only/fault.xlsx"
PDF_PAGE = ROOT / "task080_pdf_pages/approved_role_assumptions.png"

SYMPTOM = "Summary!B7"

# ============================================================
# 1. 从当前错误 workbook 建 artifact dependency graph
# ============================================================

wb = load_workbook(XLSX, data_only=False)

REF_RE = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+)"
    r"(?::(\$?[A-Z]{1,3}\$?\d+))?"
)

def clean_ref(x):
    return x.replace("$", "")

def expand_ref(sheet, a, b=None):
    a = clean_ref(a)

    if not b:
        return [f"{sheet}!{a}"]

    b = clean_ref(b)

    min_col, min_row, max_col, max_row = range_boundaries(f"{a}:{b}")

    return [
        f"{sheet}!{get_column_letter(c)}{r}"
        for r in range(min_row, max_row + 1)
        for c in range(min_col, max_col + 1)
    ]

# target -> sources
rev = defaultdict(set)

for ws in wb.worksheets:
    for row in ws.iter_rows():
        for cell in row:
            formula = cell.value

            if not isinstance(formula, str) or not formula.startswith("="):
                continue

            target = f"{ws.title}!{cell.coordinate}"

            for m in REF_RE.finditer(formula):
                qsheet, psheet, a, b = m.groups()

                src_sheet = (qsheet or psheet or ws.title).strip()

                if src_sheet not in wb.sheetnames:
                    continue

                for source in expand_ref(src_sheet, a, b):
                    if source != target:
                        rev[target].add(source)

# 从晚期症状反向找全部上游 artifact
distance = {SYMPTOM: 0}
q = deque([SYMPTOM])

while q:
    cur = q.popleft()

    for src in rev.get(cur, []):
        if src not in distance:
            distance[src] = distance[cur] + 1
            q.append(src)

ancestors = set(distance) - {SYMPTOM}

print("===== DEPENDENCY TRACE =====")
print("SYMPTOM =", SYMPTOM)
print("UPSTREAM ARTIFACTS =", len(ancestors))


# ============================================================
# 2. DeepSeek Vision 从 PDF 页面读取 Approved role assumptions
# ============================================================

image_b64 = base64.b64encode(PDF_PAGE.read_bytes()).decode()

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=os.environ.get(
        "DEEPSEEK_BASE_URL",
        "https://api.deepseek.com"
    ),
)

prompt = """
Read the section titled "Approved role assumptions" from this business memo.

Return ONLY JSON in exactly this structure:

{
  "approved_role_assumptions": [
    {
      "role": "...",
      "annual_quota": 1400000,
      "ramp": 0.55,
      "productivity": 1.0,
      "quota_carrying": "Yes"
    }
  ]
}

Rules:
- Extract only values explicitly visible in the memo.
- Convert percentages to decimals: 55% -> 0.55.
- Do not infer or correct anything.
- Include all roles listed under Approved role assumptions.
"""

resp = client.chat.completions.create(
    model=os.environ.get(
        "DEEPSEEK_VISION_MODEL",
        "deepseek-v4-flash-vision-exp"
    ),
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt,
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_b64}"
                    },
                },
            ],
        }
    ],
    max_tokens=2000,
)

content = resp.choices[0].message.content

if not isinstance(content, str):
    content = str(content)

data = json.loads(repair_json(content))
rules = data["approved_role_assumptions"]

print("\n===== PDF SEMANTIC CONSTRAINTS =====")

for x in rules:
    print(
        x["role"],
        "| quota =", x["annual_quota"],
        "| ramp =", x["ramp"],
        "| productivity =", x["productivity"],
        "| quota-carrying =", x["quota_carrying"],
    )


# ============================================================
# 3. 将 PDF 约束映射到 Role_Assumptions artifact
# ============================================================

ws = wb["Role_Assumptions"]

# 当前 Task080 workbook schema
field_columns = {
    "annual_quota": "B",
    "ramp": "C",
    "productivity": "D",
    "quota_carrying": "E",
}

role_rows = {}

for r in range(4, 9):
    role = ws[f"A{r}"].value

    if role is not None:
        role_rows[str(role).strip().casefold()] = r


def numeric_equal(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-8
    except Exception:
        return False


mismatches = []

for rule in rules:
    role = str(rule["role"]).strip()
    row = role_rows.get(role.casefold())

    if row is None:
        continue

    for field, col in field_columns.items():
        artifact = f"Role_Assumptions!{col}{row}"

        # 只考虑真正能传播到晚期症状的 artifact
        if artifact not in ancestors:
            continue

        actual = ws[f"{col}{row}"].value
        expected = rule[field]

        if field == "quota_carrying":
            match = (
                str(actual).strip().casefold()
                == str(expected).strip().casefold()
            )
        else:
            match = numeric_equal(actual, expected)

        if not match:
            try:
                score = abs(float(actual) - float(expected)) / (
                    abs(float(expected)) + 1e-12
                )
            except Exception:
                score = 1.0

            mismatches.append({
                "artifact": artifact,
                "role": role,
                "field": field,
                "actual": actual,
                "expected": expected,
                "distance": distance[artifact],
                "score": score,
            })


# ============================================================
# 4. Root-cause ranking
# ============================================================

mismatches.sort(
    key=lambda x: (-x["score"], x["distance"])
)

print("\n===== SEMANTIC ROOT-CAUSE CANDIDATES =====")

if not mismatches:
    print("NO SEMANTIC MISMATCH FOUND")
else:
    for i, x in enumerate(mismatches, 1):
        print(f"\nRANK {i}: {x['artifact']}")
        print("ROLE     =", x["role"])
        print("FIELD    =", x["field"])
        print("WORKBOOK =", x["actual"])
        print("PDF      =", x["expected"])
        print("DISTANCE =", x["distance"])

    print()
    print("ROOT PREDICTION =", mismatches[0]["artifact"])
