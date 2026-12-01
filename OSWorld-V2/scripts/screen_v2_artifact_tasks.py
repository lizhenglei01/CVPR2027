from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_ROOT = ROOT / "evaluation_examples" / "task_class"

SPREADSHEET = {".xlsx", ".xls", ".csv", ".ods"}
REFERENCE = {
    ".pdf", ".docx", ".txt", ".json",
    ".jpg", ".jpeg", ".png", ".html", ".md"
}

KEYWORDS = {
    "according to": 3,
    "based on": 3,
    "reference": 2,
    "memo": 3,
    "report": 2,
    "summary": 3,
    "spreadsheet": 2,
    "workbook": 3,
    "calculate": 2,
    "update": 2,
    "correct": 2,
    "reconcile": 3,
    "data": 1,
    "extract": 1,
}


def literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def collect_setup_strings(class_node):
    strings = []

    for node in class_node.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "setup":
            for child in ast.walk(node):
                if isinstance(child, ast.Constant) and isinstance(child.value, str):
                    strings.append(child.value)

    return strings


def get_assignment(class_node, name):
    for node in class_node.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return literal(node.value)

        if isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name:
                return literal(node.value)

    return None


records = []

files = sorted(TASK_ROOT.glob("task_*.py"))

print("V2 TASK FILE COUNT =", len(files))
print()

for path in files:
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except Exception:
        continue

    classes = [
        n for n in tree.body
        if isinstance(n, ast.ClassDef)
        and n.name.startswith("Task")
    ]

    if not classes:
        continue

    cls = classes[0]

    task_id = str(
        get_assignment(cls, "id")
        or re.search(r"task_(\d+)", path.name).group(1)
    ).zfill(3)

    instruction = str(
        get_assignment(cls, "instruction") or ""
    ).strip()

    related_apps = get_assignment(cls, "related_apps") or []

    setup_strings = collect_setup_strings(cls)

    asset_names = []

    for text in setup_strings:
        for match in re.findall(
            r'[^/\s"\']+\.(?:xlsx|xls|csv|ods|pdf|docx|txt|json|jpg|jpeg|png|html|md)',
            text,
            re.I,
        ):
            asset_names.append(Path(match).name)

    asset_names = sorted(set(asset_names))
    exts = {Path(x).suffix.lower() for x in asset_names}

    score = 0
    reasons = []

    has_sheet = bool(exts & SPREADSHEET)
    has_ref = bool(exts & REFERENCE)

    if has_sheet:
        score += 5
        reasons.append("有表格")

    if has_ref:
        score += 3
        reasons.append("有外部资料")

    if has_sheet and has_ref:
        score += 8
        reasons.append("跨文件+表格")

    if len(asset_names) >= 2:
        score += 2
        reasons.append(f"{len(asset_names)}个输入文件")

    text = instruction.casefold()

    for word, weight in KEYWORDS.items():
        if word in text:
            score += weight
            reasons.append(word)

    apps_text = " ".join(map(str, related_apps)).casefold()

    if "calc" in apps_text:
        score += 2

    if any(x in apps_text for x in ("pdf", "writer", "chrome", "image")):
        score += 2

    if task_id == "080":
        score -= 100

    records.append({
        "id": task_id,
        "score": score,
        "instruction": instruction,
        "related_apps": related_apps,
        "assets": asset_names,
        "path": str(path.relative_to(ROOT)),
        "reasons": reasons,
    })


records.sort(
    key=lambda x: (-x["score"], x["id"])
)

print("===== OSWorld V2 文件级恢复候选 =====\n")

for rank, r in enumerate(records[:25], 1):
    print(
        f"RANK {rank:02d}  "
        f"Task {r['id']}  SCORE={r['score']}"
    )
    print("  Apps:", r["related_apps"])
    print("  原因:", " | ".join(r["reasons"]))
    print(
        "  输入:",
        ", ".join(r["assets"]) if r["assets"] else "(无明显文件)"
    )
    print("  指令:", r["instruction"][:420])
    print("  文件:", r["path"])
    print()
