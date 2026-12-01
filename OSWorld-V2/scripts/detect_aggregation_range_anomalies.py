import re
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries

ROOT = Path.home() / "OSWorld-V2"
SUITE = ROOT / "task080_fault_suite"

RANGE_RE = re.compile(
    r"(?:'([^']+)'|([A-Za-z0-9_ ]+))!"
    r"\$?([A-Z]{1,3})\$?(\d+):\$?([A-Z]{1,3})\$?(\d+)"
)

def column_data_extent(ws, col_letter):
    vals = []
    for r in range(1, ws.max_row + 1):
        v = ws[f"{col_letter}{r}"].value
        if v is not None:
            vals.append(r)
    if not vals:
        return None
    return min(vals), max(vals)

for case_dir in sorted(SUITE.iterdir()):
    fault = case_dir / "fault.xlsx"
    if not fault.exists():
        continue

    wb = load_workbook(fault, data_only=False)

    print("\n" + "=" * 76)
    print("CASE =", case_dir.name)

    candidates = []

    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                formula = cell.value

                if not isinstance(formula, str) or not formula.startswith("="):
                    continue

                if not any(fn in formula.upper() for fn in ["SUM(", "SUMIFS(", "AVERAGE("]):
                    continue

                for m in RANGE_RE.finditer(formula):
                    qsheet, psheet, c1, r1, c2, r2 = m.groups()
                    src_sheet = (qsheet or psheet).strip()

                    if src_sheet not in wb.sheetnames:
                        continue

                    r1, r2 = int(r1), int(r2)

                    # 这里只分析单列聚合范围
                    if c1 != c2:
                        continue

                    src = wb[src_sheet]
                    extent = column_data_extent(src, c1)

                    if not extent:
                        continue

                    first, last = extent

                    # Task spreadsheet 常见：前几行是标题/表头。
                    # 找出引用范围附近最近连续数据块的起点。
                    data_rows = [
                        r for r in range(1, src.max_row + 1)
                        if src[f"{c1}{r}"].value is not None
                    ]

                    if not data_rows:
                        continue

                    # 寻找包含当前引用区域的连续非空区段
                    blocks = []
                    start = prev = data_rows[0]

                    for r in data_rows[1:]:
                        if r == prev + 1:
                            prev = r
                        else:
                            blocks.append((start, prev))
                            start = prev = r
                    blocks.append((start, prev))

                    relevant = None
                    for a, b in blocks:
                        if a <= r1 <= b or a <= r2 <= b:
                            relevant = (a, b)

                    if not relevant:
                        continue

                    block_start, block_end = relevant

                    # 只报告“差1行”的可疑边界，避免大量噪声
                    suspicious = (
                        r1 == block_start + 1
                        or r2 == block_end - 1
                    )

                    if suspicious:
                        artifact = f"{ws.title}!{cell.coordinate}"
                        candidates.append({
                            "artifact": artifact,
                            "formula": formula,
                            "range": f"{src_sheet}!{c1}{r1}:{c2}{r2}",
                            "source_block": f"{src_sheet}!{c1}{block_start}:{c2}{block_end}",
                        })

    if not candidates:
        print("NO RANGE ANOMALIES")
    else:
        for i, c in enumerate(candidates, 1):
            print(f"#{i} {c['artifact']}")
            print(" FORMULA =", c["formula"])
            print(" RANGE   =", c["range"])
            print(" BLOCK   =", c["source_block"])
