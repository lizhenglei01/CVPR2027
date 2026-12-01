#!/usr/bin/env python3
"""将离线按钮定位结果画回原始弹窗截图。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    for index, item in enumerate(data.get("results", []), start=1):
        response = item.get("response") or {}
        bbox = response.get("bbox")
        image_path = item.get("image")
        if not (bbox and len(bbox) == 4 and image_path):
            continue
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=4)
        cx, cy = response.get("center", [(x1 + x2) // 2, (y1 + y2) // 2])
        cx, cy = int(round(cx)), int(round(cy))
        draw.line((cx - 10, cy, cx + 10, cy), fill=(255, 0, 0), width=3)
        draw.line((cx, cy - 10, cx, cy + 10), fill=(255, 0, 0), width=3)
        label = f"{item.get('name', 'button')} bbox={bbox} center=({cx},{cy})"
        draw.rectangle((4, 4, min(image.width - 4, 10 + len(label) * 6), 20), fill=(255, 255, 255))
        draw.text((7, 7), label, fill=(255, 0, 0), font=font)
        output = args.out_dir / f"{index:02d}_{item.get('name', 'popup').lower().replace(' ', '_')}_bbox.png"
        image.save(output)
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
