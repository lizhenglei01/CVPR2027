from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mm_agents.recovery.document_facts import (
    extract_document_facts,
)


PDF = (
    ROOT
    / "agent_test_assets"
    / "task_080"
    / "GTM_Operating_Model_Change_Memo.pdf"
)


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY")

    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set"
        )

    facts = extract_document_facts(
        PDF.read_bytes(),
        api_key=api_key,
        base_url="https://api.deepseek.com",
        model="deepseek-v4-flash-vision-exp",
    )

    print("FACT COUNT =", len(facts))
    print()
    print("===== 通用PDF事实 =====")

    for i, fact in enumerate(facts, 1):
        print(
            f"{i:02d} "
            f"entity={fact['entity']!r} | "
            f"field={fact['field']!r} | "
            f"value={fact['value']!r} | "
            f"normalized={fact['normalized_value']!r} | "
            f"unit={fact['unit']}"
        )

    # 只用于离线检查，不参与运行时推理
    possible = [
        x for x in facts
        if "enterprise" in x["entity"].casefold()
        and "ramp" in x["field"].casefold()
    ]

    print()
    print("===== Task080离线验收 =====")

    if possible:
        print(
            "Enterprise ramp candidate =",
            possible[0]["normalized_value"]
        )
    else:
        print("Enterprise ramp candidate = NOT FOUND")


if __name__ == "__main__":
    main()
