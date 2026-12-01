#!/usr/bin/env python3
"""离线测试视觉模型能否在弹窗局部图中严格定位按钮边界。"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
from pathlib import Path
from PIL import Image
from urllib.request import Request, urlopen


CASES = [
    {
        "name": "System Check",
        "image": Path("/media/lzl/Windows-SSD/Windows/WINDOWS/image/longhorizon_osworld_probe/runs/task049_skill_reuse_trace_20260921/workspace/action_evidence/mcp_window_crop_3a69db4d-c39f-4b27-b273-02eed70d5806_native.png"),
        "button": "Close",
        "truth": [613, 286, 691, 326],
    },
    {
        "name": "System Check 2",
        "image": Path("/media/lzl/Windows-SSD/Windows/WINDOWS/image/longhorizon_osworld_probe/runs/task049_skill_reuse_trace_20260921/workspace/action_evidence/mcp_window_crop_571a6a3c-65ac-4119-a703-52623d6a7fac_native.png"),
        "button": "Close",
        "truth": [613, 286, 691, 326],
    },
    {
        "name": "Zoom dialog",
        "image": Path("/media/lzl/Windows-SSD/Windows/WINDOWS/image/longhorizon_osworld_probe/runs/skill_reuse_task049_60x6_20260921/workspace/action_evidence/mcp_window_crop_421b8fd1-751c-407c-9398-8aab558c82c3_native.png"),
        "button": "Cancel（关闭当前对话框）",
        "truth": [89, 225, 168, 259],
    },
    {
        "name": "Zoom dialog 2",
        "image": Path("/media/lzl/Windows-SSD/Windows/WINDOWS/image/longhorizon_osworld_probe/runs/skill_reuse_task049_60x6_20260921/workspace/action_evidence/mcp_window_crop_7622d14b-6f00-43fa-a426-873936a50d17_native.png"),
        "button": "Cancel（关闭当前对话框）",
        "truth": [89, 225, 168, 259],
    },
]


def ask(url: str, model: str, key: str, case: dict) -> tuple[str, dict]:
    image = base64.b64encode(case["image"].read_bytes()).decode("ascii")
    width, height = Image.open(case["image"]).size
    prompt = f"""你只做视觉定位，不执行任何动作。
图片是一张弹窗局部截图。请严格框出按钮“{case['button']}”本身的可点击矩形边界。
边界必须紧贴按钮外框，不能包含按钮外面的空白区域、标题、相邻按钮或弹窗主体。
原始图片尺寸严格是宽={width}、高={height}像素。坐标必须使用这张原始图片的像素坐标，左上角为(0,0)，不能使用模型界面缩放后的显示坐标；输出必须满足 0<=x1<x2<={width} 且 0<=y1<y2<={height}。
只返回一行 JSON，不要解释：
{{"found":true,"bbox":[x1,y1,x2,y2],"center":[x,y],"confidence":0.0}}
如果看不清，返回 found=false；不能猜一个大范围。"""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
        ]}],
        "temperature": 0,
        "max_tokens": 256,
        "thinking": {"type": "disabled"},
    }
    req = Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urlopen(req, timeout=60) as response:
        data = json.load(response)
    message = data.get("choices", [{}])[0].get("message", {})
    raw = message.get("content") or message.get("reasoning_content") or ""
    return str(raw), data.get("usage", {})


def parse(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return {"parse_error": raw}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"parse_error": raw}


def iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / max(1, area_a + area_b - inter)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4-flash-vision-exp")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    args = parser.parse_args()
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY 未设置")
    results = []
    for case in CASES:
        if not case["image"].is_file():
            results.append({"name": case["name"], "error": f"图片不存在: {case['image']}"})
            continue
        try:
            raw, usage = ask(args.base_url, args.model, key, case)
            parsed = parse(raw)
            bbox = parsed.get("bbox") if isinstance(parsed.get("bbox"), list) else None
            results.append({"name": case["name"], "image": str(case["image"]), "button": case["button"], "truth": case["truth"], "response": parsed, "raw": raw, "iou": iou(bbox, case["truth"]) if bbox and len(bbox) == 4 else None, "usage": usage})
        except Exception as exc:
            results.append({"name": case["name"], "error": repr(exc)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"model": args.model, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in results:
        print(json.dumps({"name": item.get("name"), "response": item.get("response"), "iou": item.get("iou"), "error": item.get("error")}, ensure_ascii=False))
    print(f"结果已保存：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
