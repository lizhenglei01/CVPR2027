import json
import re
from pathlib import Path
from collections import Counter, defaultdict

from openpyxl import load_workbook

ROOT = Path.home() / "OSWorld-V2"
SUITE = ROOT / "task080_fault_suite"

FORMULA_RESULTS = json.load(
    open(SUITE / "localization_results.json")
)

formula_by_id = {
    x["fault_id"]: x for x in FORMULA_RESULTS
}

RANGE_RE = re.compile(
    r"(?:'([^']+)'|([A-Za-z0-9_ ]+))!"
    r"\$?[A-Z]{1,3}\$?(\d+):\$?[A-Z]{1,3}\$?(\d+)"
)

def range_consensus_candidate(xlsx):
    wb = load_workbook(xlsx, data_only=False)

    refs = []
    counts = defaultdict(Counter)

    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                f = cell.value
                if not isinstance(f, str) or not f.startswith("="):
                    continue

                artifact = f"{ws.title}!{cell.coordinate}"

                for m in RANGE_RE.finditer(f):
                    qsheet, psheet, r1, r2 = m.groups()
                    src = (qsheet or psheet).strip()
                    r1, r2 = int(r1), int(r2)

                    refs.append((artifact, src, r1, r2))
                    counts[src][(r1, r2)] += 1

    candidates = []

    for artifact, src, r1, r2 in refs:
        c = counts[src]
        (nr1, nr2), support = c.most_common(1)[0]
        total = sum(c.values())

        if support / total < 0.70:
            continue

        if (r1, r2) == (nr1, nr2):
            continue

        delta = abs(r1 - nr1) + abs(r2 - nr2)

        if delta <= 2:
            candidates.append(
                (artifact, support / total)
            )

    # artifact 去重
    best = {}
    for artifact, score in candidates:
        best[artifact] = max(best.get(artifact, 0), score)

    return sorted(
        best.items(),
        key=lambda x: x[1],
        reverse=True
    )

results = []

for case_dir in sorted(p for p in SUITE.iterdir() if p.is_dir()):
    gt_file = case_dir / "ground_truth.json"
    fault_file = case_dir / "fault.xlsx"

    if not gt_file.exists() or not fault_file.exists():
        continue

    gt = json.loads(gt_file.read_text())
    fault_id = gt["id"]
    root = gt["root_cause_artifact"]

    old = formula_by_id[fault_id]

    # detector 1：formula-template
    prediction = old["predicted_top1"]
    source = "formula_template"

    # detector 2：range consensus fallback
    if prediction is None:
        rc = range_consensus_candidate(fault_file)

        if rc:
            prediction = rc[0][0]
            source = "range_consensus"
        else:
            source = "none"

    correct = prediction == root

    results.append(correct)

    print("\n" + "=" * 72)
    print("FAULT =", fault_id)
    print("GT    =", root)
    print("PRED  =", prediction)
    print("SOURCE=", source)
    print("CORRECT =", correct)

n = len(results)
ok = sum(results)

print("\n" + "=" * 72)
print("UNIFIED V1")
print("TOP-1 =", f"{ok}/{n}", f"({ok/n:.1%})")
