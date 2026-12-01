#!/usr/bin/env python3
"""Score a saved Task080 workbook without starting a VM or calling an API."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation_examples.task_class.task_080 import _score_submission_workbook  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("candidate", type=Path)
    p.add_argument("--source", type=Path, default=ROOT / "cache/080/task080_FY26_GTM_Planning_Model_Broken.xlsx")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = _score_submission_workbook(str(args.candidate), source_path=str(args.source))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": result["score"], "raw_components": result["raw_components"],
                      "unchanged_from_source": result["unchanged_from_source"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
