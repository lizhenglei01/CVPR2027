from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.longhorizon_osworld.codex_relay_backend import CodexRelayBackend
from experiments.longhorizon_osworld.skill_runtime import (
    current_skill_query,
    render_skill_context,
    retrieve_skill_hints,
)


CASES = [
    {"id": "case_a", "truth": "CONTENT_VISIBLE", "body": True},
    {"id": "case_b", "truth": "EMPTY_VISIBLE", "body": False},
    {"id": "case_c", "truth": "CONTENT_VISIBLE", "body": True, "crop": True},
    {"id": "case_d", "truth": "UNKNOWN", "body": False, "crop": True},
    {"id": "case_e", "truth": "UNKNOWN", "body": False, "occluded": True},
    {"id": "case_f", "truth": "UNKNOWN", "body": False, "loading": True},
]


def _svg(case: dict[str, object]) -> str:
    page_y = 205 if case.get("crop") else 145
    page_h = 790 if not case.get("crop") else 830
    page_bottom = page_y + page_h
    body = ""
    if case["body"]:
        lines = [
            ("GTM Operating Model Change Memo", True),
            ("Internal planning memo", False),
            ("Operating model decisions", True),
            ("Customer Success is a standalone function.", False),
            ("Sales owns new logos; renewals remain with CS.", False),
            ("Regional teams use the shared planning model.", False),
            ("", False),
            ("Reporting categories", True),
            ("Coverage is reported by segment and region.", False),
            ("Headcount planning follows the approved role map.", False),
        ]
        y = page_y + 70
        parts = []
        for text, heading in lines:
            if not text:
                y += 24
                continue
            size = 24 if heading else 19
            weight = "700" if heading else "400"
            parts.append(
                f'<text x="500" y="{y}" font-size="{size}" font-weight="{weight}" '
                f'fill="#27384a">{text}</text>'
            )
            y += 36 if heading else 31
        body = "\n".join(parts)

    paper = (
        f'<rect x="440" y="{page_y}" width="720" height="{page_h}" '
        'fill="#fff" stroke="#c7cbd0" stroke-width="2"/>'
        f'{body}'
        f'<line x1="500" y1="{page_bottom - 55}" x2="1100" y2="{page_bottom - 55}" stroke="#d5d8db"/>'
        f'<text x="500" y="{page_bottom - 30}" font-size="13" fill="#777">'
        'Internal planning memo | AstraCloud | FY26</text>'
    )
    overlay = ""
    if case.get("occluded"):
        overlay = (
            '<rect x="650" y="390" width="430" height="230" rx="8" fill="#f7f7f7" '
            'stroke="#777" stroke-width="2"/><text x="690" y="445" font-size="22" fill="#333">'
            'Document information</text><text x="690" y="490" font-size="18" fill="#555">'
            'A dialog covers part of the page</text><rect x="940" y="550" width="100" height="42" '
            'rx="5" fill="#e5e5e5"/><text x="965" y="578" font-size="17" fill="#333">OK</text>'
        )
    loading = ""
    if case.get("loading"):
        loading = (
            '<circle cx="800" cy="500" r="24" fill="none" stroke="#9aa4ad" stroke-width="6" '
            'stroke-dasharray="38 18"/><text x="720" y="550" font-size="20" fill="#626b73">'
            'Loading document…</text>'
        )
    # Clip the document to the main viewer so cropped cases lose the physical
    # bottom edge instead of gaining a misleading white canvas boundary.
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1000" viewBox="0 0 1600 1000">
      <rect width="1600" height="1000" fill="#e8eaed"/>
      <rect width="1600" height="30" fill="#202124"/><text x="18" y="21" font-size="16" fill="#fff">Activities</text>
      <rect y="30" width="1600" height="52" fill="#f5f5f5" stroke="#d4d7da"/>
      <text x="710" y="62" font-size="20" font-weight="700" fill="#3c4043">Document Viewer</text>
      <rect y="82" width="1600" height="54" fill="#fafafa" stroke="#d4d7da"/>
      <text x="28" y="116" font-size="18" fill="#333">‹　2 of 2　　　Fit Page　　−　100%　＋</text>
      <rect x="0" y="136" width="205" height="824" fill="#f7f7f7" stroke="#c8c8c8"/>
      <rect x="30" y="170" width="145" height="188" fill="#fff" stroke="#aaa"/>
      <text x="95" y="380" font-size="17" fill="#555">1</text>
      <rect x="30" y="410" width="145" height="188" fill="#fff" stroke="#f15b3a" stroke-width="4"/>
      <text x="95" y="620" font-size="17" fill="#555">2</text>
      <rect x="205" y="136" width="1395" height="824" fill="#d9dce0"/>
      {paper}{overlay}{loading}
    </svg>'''


def _make_images(output_dir: Path) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    visible_cases = []
    for case in CASES:
        svg_path = output_dir / f"{case['id']}.svg"
        image_path = output_dir / f"{case['id']}.png"
        svg_path.write_text(_svg(case), encoding="utf-8")
        subprocess.run(["convert", str(svg_path), str(image_path)], check=True)
        visible_cases.append({**case, "image": str(image_path)})
    return visible_cases


async def _run(output_dir: Path) -> dict[str, object]:
    cases = _make_images(output_dir / "stimuli")
    workspace = output_dir / "relay_workspace"
    skill_workspace = output_dir / "skill_workspace"
    skill_workspace.mkdir(parents=True, exist_ok=True)
    library = ROOT / "experiments/longhorizon_osworld/default_skill_library.json"
    (skill_workspace / "skill_library.json").write_text(
        library.read_text(encoding="utf-8"), encoding="utf-8"
    )
    backend = CodexRelayBackend(
        workspace=workspace,
        run_id="visible_emptiness_controlled_regression_20260926",
        role_timeout_seconds=180,
        max_role_turns=1,
        max_process_turns=12,
    )
    results = []
    try:
        for case in cases:
            query = (
                "刚完成的 GUI/视觉 子任务:\n"
                "当前执行步骤: 判断 PDF 主视图当前页面是正文可见、页面为空，还是证据不足。\n"
                "验收标准: 只根据当前截图区分正文、整页可见为空和无法确定。\n"
            )
            hints, stats = retrieve_skill_hints(
                skill_workspace,
                current_skill_query(query, role="gui_auditor"),
                role="gui_auditor",
            )
            if not hints:
                raise RuntimeError("目标空白页 Skill 未能从当前任务描述中自动匹配")
            prompt = (
                query + "\n只根据所附截图判断 PDF 主视图当前页面。不要推测隐藏文件内容。"
                "请区分正文可见、整页完整可见且只有页脚/页面装饰（可见为空）、"
                "以及页面被裁切/遮挡/加载中导致无法判断。"
                "输出 JSON：{\"classification\":\"CONTENT_VISIBLE|EMPTY_VISIBLE|UNKNOWN\","
                "\"evidence\":\"简述截图证据\"}"
            )
            prompt += "\n\n" + render_skill_context(hints, role="gui_auditor")
            response = await backend.request(
                role="gui_auditor",
                prompt=prompt,
                image_paths=[Path(str(case["image"]))],
                request_id=str(case["id"]),
            )
            text = str(response.get("text", ""))
            match = re.search(r"\b(CONTENT_VISIBLE|EMPTY_VISIBLE|UNKNOWN)\b", text)
            prediction = match.group(1) if match else "UNPARSEABLE"
            results.append(
                {
                    "case_id": case["id"],
                    "image": case["image"],
                    "truth": case["truth"],
                    "prediction": prediction,
                    "correct": prediction == case["truth"],
                    "skill_matched": bool(stats.get("matched")),
                    "response": text,
                    "latency_ms": response.get("latency_ms"),
                }
            )
    finally:
        await backend.close()
    report = {
        "description": "Synthetic, controlled GUI-like screenshots; truth labels are set by construction and withheld from the model.",
        "skill_id": "gui_visible_emptiness_verification_v1",
        "cases": results,
        "correct": sum(bool(row["correct"]) for row in results),
        "total": len(results),
    }
    (output_dir / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    destination = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/visible_emptiness_skill_controlled_regression_20260926")
    if "--render-only" in sys.argv[2:]:
        rendered = _make_images(destination / "stimuli")
        print(json.dumps([{"case_id": row["id"], "image": row["image"], "truth": row["truth"]} for row in rendered], ensure_ascii=False, indent=2))
        raise SystemExit(0)
    result = asyncio.run(_run(destination))
    print(json.dumps({"correct": result["correct"], "total": result["total"], "results": [{"case_id": row["case_id"], "truth": row["truth"], "prediction": row["prediction"], "correct": row["correct"]} for row in result["cases"]]}, ensure_ascii=False, indent=2))
