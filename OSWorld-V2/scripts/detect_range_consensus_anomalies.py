import re
from pathlib import Path
from collections import Counter, defaultdict
from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"
SUITE = ROOT / "task080_fault_suite"

RANGE_RE = re.compile(
    r"(?:'([^']+)'|([A-Za-z0-9_ ]+))!"
    r"\$?[A-Z]{1,3}\$?(\d+):\$?[A-Z]{1,3}\$?(\d+)"
)

for case_dir in sorted(SUITE.iterdir()):
    fault = case_dir / "fault.xlsx"
    if not fault.exists():
        continue

    wb = load_workbook(fault, data_only=False)

    refs = []
    boundary_counts = defaultdict(Counter)

    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                formula = cell.value
                if not isinstance(formula, str) or not formula.startswith("="):
                    continue

                artifact = f"{ws.title}!{cell.coordinate}"

                for m in RANGE_RE.finditer(formula):
                    qsheet, psheet, r1, r2 = m.groups()
                    src_sheet = (qsheet or psheet).strip()
                    r1, r2 = int(r1), int(r2)

                    refs.append((artifact, formula, src_sheet, r1, r2))
                    boundary_counts[src_sheet][(r1, r2)] += 1

    print("\n" + "=" * 78)
    print("CASE =", case_dir.name)

    found = []

    for artifact, formula, src_sheet, r1, r2 in refs:
        counts = boundary_counts[src_sheet]
        if not counts:
            continue

        (normal_r1, normal_r2), support = counts.most_common(1)[0]
        total = sum(counts.values())

        # 至少 70% 的 range 使用同一边界，才定义为稳定共识
        if support / total < 0.70:
            continue

        if (r1, r2) == (normal_r1, normal_r2):
            continue

        # 只看轻微边界漂移，符合“漏一行/多一行”的隐蔽错误
        delta = abs(r1 - normal_r1) + abs(r2 - normal_r2)

        if delta <= 2:
            found.append({
                "artifact": artifact,
                "formula": formula,
                "source": src_sheet,
                "actual": (r1, r2),
                "normal": (normal_r1, normal_r2),
                "support": support,
                "total": total,
            })

    # 同一个公式可能有多个 range，去重 artifact
    seen = set()
    unique = []

    for x in found:
        if x["artifact"] not in seen:
            seen.add(x["artifact"])
            unique.append(x)

    if not unique:
        print("NO RANGE-CONSENSUS ANOMALIES")
    else:
        for i, x in enumerate(unique, 1):
            print(f"#{i} {x['artifact']}")
            print(" FORMULA =", x["formula"])
            print(" SOURCE  =", x["source"])
            print(" ACTUAL  =", x["actual"])
            print(" NORMAL  =", x["normal"])
            print(" SUPPORT =", f"{x['support']}/{x['total']}")
