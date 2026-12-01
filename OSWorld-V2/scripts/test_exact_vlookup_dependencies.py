import re
from pathlib import Path
from collections import defaultdict, deque

from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries, get_column_letter

ROOT = Path.home() / "OSWorld-V2"
XLSX = ROOT / "task080_value_faults/C4_value_only/fault.xlsx"

SYMPTOM = "Summary!B7"

wb = load_workbook(XLSX, data_only=False)

# ------------------------------------------------------------
# 普通单元格 / range 引用
# ------------------------------------------------------------

REF_RE = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+)"
    r"(?::(\$?[A-Z]{1,3}\$?\d+))?"
)

# ------------------------------------------------------------
# 单独解析 VLOOKUP
# lookup cell, table sheet/range, return column
# ------------------------------------------------------------

VLOOKUP_RE = re.compile(
    r"VLOOKUP\(\s*"
    r"(?P<lookup>(?:(?:'[^']+'|[A-Za-z0-9_ ]+)!)?\$?[A-Z]{1,3}\$?\d+)"
    r"\s*,\s*"
    r"(?:(?:'(?P<qsheet>[^']+)'|(?P<sheet>[A-Za-z0-9_ ]+))!)"
    r"(?P<table>\$?[A-Z]{1,3}\$?\d+:\$?[A-Z]{1,3}\$?\d+)"
    r"\s*,\s*(?P<index>\d+)"
    r"\s*,\s*(?:FALSE|0)\s*\)",
    re.IGNORECASE,
)

def clean(x):
    return x.replace("$", "")

def parse_single_ref(token, current_sheet):
    token = token.strip()

    if "!" in token:
        sheet, coord = token.rsplit("!", 1)
        sheet = sheet.strip("'")
    else:
        sheet = current_sheet
        coord = token

    return sheet, clean(coord)

def expand_range(sheet, a, b):
    a = clean(a)
    b = clean(b)

    min_col, min_row, max_col, max_row = range_boundaries(f"{a}:{b}")

    return [
        f"{sheet}!{get_column_letter(c)}{r}"
        for r in range(min_row, max_row + 1)
        for c in range(min_col, max_col + 1)
    ]

def same_value(a, b):
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    return a == b

# target -> exact source artifacts
rev = defaultdict(set)

for ws in wb.worksheets:
    for row in ws.iter_rows():
        for cell in row:

            formula = cell.value

            if not isinstance(formula, str) or not formula.startswith("="):
                continue

            target = f"{ws.title}!{cell.coordinate}"

            # =================================================
            # 1. 精确处理 VLOOKUP
            # =================================================

            masked = formula

            for m in VLOOKUP_RE.finditer(formula):

                lookup_token = m.group("lookup")

                lookup_sheet, lookup_coord = parse_single_ref(
                    lookup_token,
                    ws.title
                )

                lookup_artifact = f"{lookup_sheet}!{lookup_coord}"
                rev[target].add(lookup_artifact)

                lookup_value = wb[lookup_sheet][lookup_coord].value

                table_sheet = (
                    m.group("qsheet")
                    or m.group("sheet")
                ).strip()

                table_range = clean(m.group("table"))

                min_col, min_row, max_col, max_row = range_boundaries(
                    table_range
                )

                return_index = int(m.group("index"))
                return_col = min_col + return_index - 1

                matched_row = None

                # FALSE exact-match：找当前真正匹配的那一行
                for r in range(min_row, max_row + 1):

                    key_value = wb[table_sheet].cell(
                        r,
                        min_col
                    ).value

                    if same_value(key_value, lookup_value):
                        matched_row = r
                        break

                if matched_row is not None:

                    key_artifact = (
                        f"{table_sheet}!"
                        f"{get_column_letter(min_col)}{matched_row}"
                    )

                    result_artifact = (
                        f"{table_sheet}!"
                        f"{get_column_letter(return_col)}{matched_row}"
                    )

                    rev[target].add(key_artifact)
                    rev[target].add(result_artifact)

                    print(
                        f"VLOOKUP {target}: "
                        f"{lookup_value!r} -> {result_artifact}"
                    )

                else:
                    # 无法解析时才退回到 key/result 两列，
                    # 仍然不扩展整张 A:E 表
                    for r in range(min_row, max_row + 1):

                        rev[target].add(
                            f"{table_sheet}!"
                            f"{get_column_letter(min_col)}{r}"
                        )

                        rev[target].add(
                            f"{table_sheet}!"
                            f"{get_column_letter(return_col)}{r}"
                        )

            # 把 VLOOKUP 整段移除，避免普通 parser
            # 再次把 A4:E8 整块错误扩展开
            masked = VLOOKUP_RE.sub("", masked)

            # =================================================
            # 2. 处理剩余普通引用
            # =================================================

            for m in REF_RE.finditer(masked):

                qsheet, psheet, a, b = m.groups()

                src_sheet = (
                    qsheet or psheet or ws.title
                ).strip()

                if src_sheet not in wb.sheetnames:
                    continue

                if b:
                    sources = expand_range(
                        src_sheet,
                        a,
                        b
                    )
                else:
                    sources = [
                        f"{src_sheet}!{clean(a)}"
                    ]

                for source in sources:
                    if source != target:
                        rev[target].add(source)

# ============================================================
# 从晚期 Summary!B7 反向遍历
# ============================================================

distance = {SYMPTOM: 0}
q = deque([SYMPTOM])

while q:
    cur = q.popleft()

    for src in rev.get(cur, set()):
        if src not in distance:
            distance[src] = distance[cur] + 1
            q.append(src)

print("\n" + "=" * 72)
print("SYMPTOM =", SYMPTOM)
print("UPSTREAM =", len(distance) - 1)

print("\n===== ROLE_ASSUMPTIONS ACTUAL UPSTREAM =====")

role_upstream = [
    x for x in distance
    if x.startswith("Role_Assumptions!")
]

for artifact in sorted(
    role_upstream,
    key=lambda x: (distance[x], x)
):
    _, coord = artifact.split("!", 1)

    print(
        f"{artifact:<28}",
        "VALUE =", wb["Role_Assumptions"][coord].value,
        "DISTANCE =", distance[artifact]
    )

print("\n===== CHECK =====")

for artifact in [
    "Role_Assumptions!B8",
    "Role_Assumptions!C4",
    "Role_Assumptions!C5",
    "Role_Assumptions!C6",
    "Role_Assumptions!C7",
    "Role_Assumptions!C8",
]:
    print(
        artifact,
        "UPSTREAM =", artifact in distance
    )
