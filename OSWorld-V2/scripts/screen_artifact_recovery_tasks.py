from __future__ import annotations

import json
import re
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

CONFIG_ROOTS = [
    ROOT / "evaluation_examples",
]

ASSET_ROOTS = [
    ROOT / "cache" / "osworld_v2_assets",
    ROOT / "agent_test_assets",
]

SPREADSHEET = {".xlsx", ".xls", ".csv", ".ods"}
REFERENCE = {".pdf", ".docx", ".txt", ".json", ".html", ".md"}
REPORT = {".docx", ".pptx", ".pdf", ".xlsx"}

GOOD_WORDS = [
    "according to",
    "based on",
    "memo",
    "reference",
    "update",
    "correct",
    "fix",
    "reconcile",
    "summary",
    "report",
    "formula",
    "chart",
    "assumption",
    "planning",
    "model",
    "spreadsheet",
    "workbook",
    "data",
]

def all_strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from all_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from all_strings(v)
    elif isinstance(obj, str):
        yield obj

def task_id_from(path, data):
    for key in ("id", "task_id", "example_id"):
        v = data.get(key) if isinstance(data, dict) else None
        if v is not None:
            m = re.search(r"\d+", str(v))
            if m:
                return m.group().zfill(3)

    for part in reversed(path.parts):
        m = re.search(r"(?:task[_-]?)?(\d{2,3})", part, re.I)
        if m:
            return m.group(1).zfill(3)

    return None

def local_assets(tid):
    found = set()

    for root in ASSET_ROOTS:
        d = root / f"task_{tid}"
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file():
                    found.add(p.name)

    return sorted(found)

def config_files(data):
    found = set()

    for s in all_strings(data):
        for m in re.finditer(
            r"[^/\s\"']+\.(?:xlsx|xls|csv|ods|pdf|docx|pptx|txt|json|html|md)",
            s,
            re.I,
        ):
            found.add(Path(m.group(0)).name)

    return sorted(found)

records = {}

for root in CONFIG_ROOTS:
    if not root.exists():
        continue

    for path in root.rglob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        if not isinstance(data, dict):
            continue

        instruction = str(data.get("instruction", "")).strip()
        if not instruction:
            continue

        tid = task_id_from(path, data)
        if not tid:
            continue

        files = sorted(set(config_files(data) + local_assets(tid)))
        exts = {Path(x).suffix.lower() for x in files}

        score = 0
        reasons = []

        has_sheet = bool(exts & SPREADSHEET)
        has_reference = bool(exts & REFERENCE)

        if has_sheet:
            score += 5
            reasons.append("有表格")

        if has_reference:
            score += 3
            reasons.append("有外部参考文件")

        if has_sheet and has_reference:
            score += 7
            reasons.append("跨文件→表格")

        if len(files) >= 2:
            score += 2
            reasons.append(f"{len(files)}个文件")

        lower = instruction.casefold()
        hits = [w for w in GOOD_WORDS if w in lower]

        score += min(len(hits), 6)

        if hits:
            reasons.append("关键词:" + ",".join(hits[:5]))

        # 优先选择与Task080不同但仍适合当前Excel依赖图的任务
        if ".xlsx" in exts and ".pdf" in exts:
            score += 4
            reasons.append("PDF+Excel")

        if tid == "080":
            score -= 100

        old = records.get(tid)
        rec = {
            "id": tid,
            "score": score,
            "files": files,
            "instruction": instruction.replace("\n", " "),
            "config": str(path.relative_to(ROOT)),
            "reasons": reasons,
        }

        if old is None or score > old["score"]:
            records[tid] = rec

ranked = sorted(
    records.values(),
    key=lambda x: (-x["score"], x["id"]),
)

print("===== 最适合文件级恢复的OSWorld候选 =====\n")

for rank, r in enumerate(ranked[:30], 1):
    print(
        f"RANK {rank:02d}  Task {r['id']}  SCORE={r['score']}"
    )
    print("  原因:", " | ".join(r["reasons"]))
    print("  文件:", ", ".join(r["files"]) if r["files"] else "(未发现本地文件)")
    print("  指令:", r["instruction"][:320])
    print("  配置:", r["config"])
    print()
