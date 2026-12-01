from pathlib import Path
import sys

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mm_agents.recovery.symptom_discovery import (
    discover_spreadsheet_symptoms,
)


def main():
    if len(sys.argv) > 1:
        xlsx = Path(sys.argv[1])
    else:
        xlsx = (
            ROOT
            / "agent_test_assets"
            / "task_080"
            / "FY26_GTM_Planning_Model_Broken.xlsx"
        )

    print("WORKBOOK =", xlsx)

    wb = load_workbook(xlsx, data_only=False)

    candidates = discover_spreadsheet_symptoms(
        wb,
        limit=30,
        per_sheet_limit=10,
    )

    print()
    print("===== 自动发现的症状入口候选 =====")

    for item in candidates:
        print(
            f"RANK {item['rank']:02d}  "
            f"{item['artifact']:<28} "
            f"score={item['score']:<7} "
            f"up={item['upstream_count']:<3} "
            f"down={item['downstream_count']:<3} "
            f"sink={item['is_sink']}"
        )

    print()
    print("===== Task080旧人工入口检查（仅用于离线验证，不参与排序） =====")

    hit = next(
        (x for x in candidates if x["artifact"] == "Summary!B7"),
        None,
    )

    if hit:
        print("Summary!B7 AUTO RANK =", hit["rank"])
    else:
        print("Summary!B7 NOT IN TOP", len(candidates))


if __name__ == "__main__":
    main()
