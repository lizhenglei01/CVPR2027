import json
import math
import re
from pathlib import Path
from collections import Counter, defaultdict, deque

from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string
from openpyxl.utils.cell import range_boundaries, get_column_letter

ROOT = Path.home() / "OSWorld-V2"
SUITE = ROOT / "task080_fault_suite"
OUT = SUITE / "localization_results.json"

REF_RE = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_ ]+))!)?"
    r"(\$?[A-Z]{1,3}\$?\d+)"
    r"(?::(\$?[A-Z]{1,3}\$?\d+))?"
)
CELL_RE = re.compile(r"(\$?)([A-Z]{1,3})(\$?)(\d+)")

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

def formula_signature(cell):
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

def analyze_fault(xlsx):
    wb = load_workbook(xlsx, data_only=False)

    # ---------------------------------------------------------
    # 1. 只从当前故障 workbook 建 dependency graph
    # ---------------------------------------------------------
    adj = defaultdict(set)
    formulas = {}
    groups = defaultdict(list)

    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                value = cell.value

                if not isinstance(value, str) or not value.startswith("="):
                    continue

                artifact = f"{ws.title}!{cell.coordinate}"
                formulas[artifact] = value

                sig = formula_signature(cell)
                groups[(ws.title, cell.column)].append((artifact, sig))

                for m in REF_RE.finditer(value):
                    qsheet, psheet, a, b = m.groups()
                    src_sheet = (qsheet or psheet or ws.title).strip()

                    if src_sheet not in wb.sheetnames:
                        continue

                    for source in expand_ref(src_sheet, a, b):
                        if source != artifact:
                            adj[source].add(artifact)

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

    # ---------------------------------------------------------
    # 2. 找同行公式模板中的异常点
    # ---------------------------------------------------------
    candidates = []

    for (sheet, col), items in groups.items():
        if len(items) < 4:
            continue

        counts = Counter(sig for _, sig in items)
        majority_sig, majority_n = counts.most_common(1)[0]
        ratio = majority_n / len(items)

        if ratio < 0.60:
            continue

        for artifact, sig in items:
            if sig == majority_sig:
                continue

            ds = downstream(artifact)

            # 不是人工GT权重，只用于候选排序：
            # 模板一致性越强、传播范围越大，优先级越高
            score = ratio * (1.0 + math.log1p(len(ds)))

            candidates.append({
                "artifact": artifact,
                "formula": formulas[artifact],
                "template_support": f"{majority_n}/{len(items)}",
                "template_ratio": ratio,
                "downstream": len(ds),
                "score": score,
                "signature": sig,
                "normal_signature": majority_sig,
            })

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return candidates

results = []

case_dirs = sorted(
    p for p in SUITE.iterdir()
    if p.is_dir() and (p / "fault.xlsx").exists()
)

for case_dir in case_dirs:
    fault_file = case_dir / "fault.xlsx"

    # 预测阶段到这里为止完全不读 ground truth
    candidates = analyze_fault(fault_file)

    # ---------------------------------------------------------
    # 3. 这里只用于评估排名，不参与预测
    # ---------------------------------------------------------
    gt = json.loads(
        (case_dir / "ground_truth.json").read_text()
    )
    root = gt["root_cause_artifact"]

    rank = None
    for i, candidate in enumerate(candidates, 1):
        if candidate["artifact"] == root:
            rank = i
            break

    result = {
        "fault_id": gt["id"],
        "fault_type": gt["type"],
        "ground_truth": root,
        "rank": rank,
        "top1": bool(rank == 1),
        "top3": bool(rank is not None and rank <= 3),
        "num_candidates": len(candidates),
        "predicted_top1": candidates[0]["artifact"] if candidates else None,
        "top_candidates": candidates[:5],
    }
    results.append(result)

    print("\n" + "=" * 78)
    print("FAULT =", gt["id"])
    print("TYPE  =", gt["type"])
    print("GT    =", root)
    print("RANK  =", rank if rank is not None else "NOT FOUND")
    print("PRED  =", result["predicted_top1"])
    print("CANDIDATES =", len(candidates))

    for i, c in enumerate(candidates[:5], 1):
        print(
            f"  #{i} {c['artifact']:<28} "
            f"downstream={c['downstream']:<3} "
            f"template={c['template_support']}"
        )

n = len(results)
top1 = sum(r["top1"] for r in results)
top3 = sum(r["top3"] for r in results)
found = sum(r["rank"] is not None for r in results)

print("\n" + "=" * 78)
print("===== SUITE SUMMARY =====")
print("CASES =", n)
print("FOUND =", f"{found}/{n}")
print("TOP-1 =", f"{top1}/{n}", f"({top1/n:.1%})")
print("TOP-3 =", f"{top3}/{n}", f"({top3/n:.1%})")

OUT.write_text(
    json.dumps(results, indent=2, ensure_ascii=False)
)
print("OUTPUT =", OUT)
