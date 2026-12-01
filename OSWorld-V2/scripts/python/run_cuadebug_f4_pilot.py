from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path

import requests
from PIL import Image
from json_repair import repair_json


ROOT = Path("task080_f4_delayed_v1")
PUBLIC = ROOT / "public"
PRIVATE = ROOT / "private"
OUT = ROOT / "cuadebug_pilot_v1"

MODEL = os.environ.get(
    "CUADEBUG_MODEL",
    "deepseek-v4-flash-vision-exp",
)

BASE_URL = os.environ.get(
    "CUADEBUG_BASE_URL",
    "https://api.deepseek.com",
).rstrip("/")

API_KEY = os.environ.get("DEEPSEEK_API_KEY")

if not API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY is missing")

OUT.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path):
    rows = []

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            pass

    return rows


def parse_json(text):
    """
    Robustly parse model output that may contain:
    - markdown fences
    - prose around JSON
    - already-decoded dict/list
    - json_repair output as either str or object
    """
    if isinstance(text, (dict, list)):
        return text

    if text is None:
        raise RuntimeError("Model returned None instead of JSON")

    text = str(text).strip()

    if not text:
        raise RuntimeError(
            "Model returned empty content; inspect the raw API response"
        )

    # Remove common markdown wrappers.
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.I,
    )
    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    ).strip()

    # 1. Direct JSON.
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 2. Search for a valid JSON object/array embedded in prose.
    decoder = json.JSONDecoder()

    for i, ch in enumerate(cleaned):
        if ch not in "{[":
            continue

        try:
            obj, _ = decoder.raw_decode(cleaned[i:])
            return obj
        except Exception:
            continue

    # 3. json_repair fallback.
    try:
        repaired = repair_json(cleaned)

        if isinstance(repaired, (dict, list)):
            return repaired

        repaired = str(repaired).strip()

        if repaired:
            return json.loads(repaired)

    except Exception as exc:
        raise RuntimeError(
            "Could not parse model output as JSON.\n"
            f"RAW OUTPUT:\n{cleaned[:4000]}"
        ) from exc

    raise RuntimeError(
        "Could not parse model output as JSON.\n"
        f"RAW OUTPUT:\n{cleaned[:4000]}"
    )

def call_model(messages, temperature=0.0):
    """
    Strict JSON-output call.

    Important:
    - Never treat reasoning_content as the final answer.
    - DeepSeek JSON mode can occasionally return empty content,
      so retry instead.
    """
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 2048,
        "response_format": {
            "type": "json_object"
        },
        "thinking": {
            "type": "disabled"
        },
    }

    last_error = None

    for attempt in range(1, 4):
        r = requests.post(
            BASE_URL + "/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=240,
        )

        if not r.ok:
            print(
                f"HTTP ERROR attempt {attempt}/3:"
            )
            print(r.text[:5000])
            r.raise_for_status()

        data = r.json()

        choices = data.get("choices") or []

        if not choices:
            last_error = (
                "API returned no choices:\n"
                + json.dumps(
                    data,
                    indent=2,
                    ensure_ascii=False,
                )[:5000]
            )
            continue

        choice = choices[0]
        message = choice.get("message") or {}

        content = message.get("content")

        if isinstance(content, list):
            parts = []

            for item in content:
                if isinstance(item, str):
                    parts.append(item)

                elif isinstance(item, dict):
                    text = item.get("text")

                    if text:
                        parts.append(str(text))

            content = "\n".join(parts)

        if content and str(content).strip():
            print(
                "MODEL JSON RESPONSE:",
                f"attempt={attempt}",
                f"finish_reason={choice.get('finish_reason')}",
                f"chars={len(str(content))}",
            )
            return str(content)

        # DO NOT fall back to reasoning_content.
        # Empty final content gets retried.
        last_error = (
            f"Attempt {attempt}: empty final content; "
            f"finish_reason={choice.get('finish_reason')}; "
            f"message_keys={list(message.keys())}"
        )

        print(
            "EMPTY JSON RESPONSE:",
            last_error,
        )

    raise RuntimeError(
        "DeepSeek returned no usable final JSON after 3 attempts.\n"
        + str(last_error)
    )

def image_data_url(path: Path):
    im = Image.open(path).convert("RGB")

    # Reduce upload size while keeping GUI text readable.
    max_w = 1280

    if im.width > max_w:
        h = round(im.height * max_w / im.width)
        im = im.resize((max_w, h))

    buf = io.BytesIO()

    im.save(
        buf,
        format="JPEG",
        quality=82,
    )

    encoded = base64.b64encode(
        buf.getvalue()
    ).decode("ascii")

    return (
        "data:image/jpeg;base64,"
        + encoded
    )


rows = load_jsonl(PUBLIC / "traj.jsonl")
rows.sort(key=lambda x: int(x["step_num"]))

task_info = json.loads(
    (PUBLIC / "task_info.json").read_text(
        encoding="utf-8"
    )
)

instruction = task_info.get(
    "instruction",
    "Complete Task080 correctly.",
)


# ============================================================
# PASS 1
# Action-history triage only.
# No ground truth, no instrumentation.
# ============================================================

timeline = []

for row in rows:
    timeline.append(
        "STEP {step}\nACTION:\n{action}\n"
        "DONE={done}\n".format(
            step=row["step_num"],
            action=row.get("action"),
            done=row.get("done"),
        )
    )

pass1_prompt = f"""
You are performing CUADebug-style root-cause triage on a failed
computer-use trajectory.

TASK INSTRUCTION:
{instruction}

The final task outcome was not fully correct. You are given ONLY the
executed GUI action history below.

Your goal is NOT to identify the last persistence/save action.
Identify actions that could have INTRODUCED the incorrect state.

Rank the five most suspicious trajectory steps for detailed visual
inspection.

Return JSON only:

{{
  "candidate_steps": [int, int, int, int, int],
  "rationale": {{
    "<step>": "short reason"
  }}
}}

TRAJECTORY:

{chr(10).join(timeline)}
""".strip()


pass1_text = call_model([
    {
        "role": "system",
        "content": (
            "You are a precise computer-use failure debugger. "
            "Do not invent observations."
        ),
    },
    {
        "role": "user",
        "content": pass1_prompt,
    },
])

(OUT / "pass1_raw.txt").write_text(
    pass1_text,
    encoding="utf-8",
)

pass1 = parse_json(pass1_text)

candidate_steps = []

for x in pass1.get("candidate_steps", []):
    try:
        n = int(x)
    except Exception:
        continue

    if any(
        int(r["step_num"]) == n
        for r in rows
    ):
        if n not in candidate_steps:
            candidate_steps.append(n)

candidate_steps = candidate_steps[:5]

if not candidate_steps:
    raise RuntimeError(
        f"No valid candidate steps: {pass1!r}"
    )

print("===== CUADEBUG PASS 1 =====")
print("CANDIDATES =", candidate_steps)

for n in candidate_steps:
    print(
        n,
        "->",
        pass1.get("rationale", {}).get(
            str(n)
        ),
    )


# ============================================================
# PASS 2
# get_step_details-style paired visual inspection.
# ============================================================

content = [
    {
        "type": "text",
        "text": f"""
You are now performing detailed CUADebug-style inspection.

TASK:
{instruction}

Pass 1 selected these suspicious steps:
{candidate_steps}

For each selected step you will receive:
- executed action
- BEFORE screenshot
- AFTER screenshot

Determine the EARLIEST CAUSAL erroneous action that introduced the
incorrect state.

Important distinction:
- editing/writing the wrong value or formula is a causal action;
- a later Enter or Ctrl+S may merely commit/persist an already
  introduced error.

Return JSON only in this exact structure:

{{
  "root_error_step": 0,
  "artifact": "sheet!cell or null",
  "actual": "incorrect value/formula if inferable, else null",
  "expected": "correct value/formula if inferable, else null",
  "taxonomy_tag": "short failure category",
  "evidence": "concise evidence grounded only in actions/screenshots",
  "correction": "specific repair instruction",
  "confidence": 0.0
}}
""".strip(),
    }
]


row_by_step = {
    int(r["step_num"]): r
    for r in rows
}


for n in candidate_steps:
    row = row_by_step[n]

    after_path = (
        PUBLIC /
        row["screenshot_file"]
    )

    previous = [
        s for s in row_by_step
        if s < n
    ]

    if previous:
        prev_n = max(previous)
        before_path = (
            PUBLIC /
            row_by_step[prev_n][
                "screenshot_file"
            ]
        )
    else:
        before_path = after_path

    content.extend([
        {
            "type": "text",
            "text": (
                f"\n===== STEP {n} =====\n"
                f"ACTION:\n{row.get('action')}\n"
                "BEFORE screenshot:"
            ),
        },
        {
            "type": "image_url",
            "image_url": {
                "url": image_data_url(
                    before_path
                )
            },
        },
        {
            "type": "text",
            "text": "AFTER screenshot:",
        },
        {
            "type": "image_url",
            "image_url": {
                "url": image_data_url(
                    after_path
                )
            },
        },
    ])


pass2_text = call_model([
    {
        "role": "system",
        "content": (
            "You are a CUADebug-style GUI trajectory debugger. "
            "Use only supplied evidence. "
            "Prefer causal edit actions over later save actions."
        ),
    },
    {
        "role": "user",
        "content": content,
    },
])

(OUT / "pass2_raw.txt").write_text(
    pass2_text,
    encoding="utf-8",
)

diagnosis = parse_json(pass2_text)

(OUT / "cuadebug_diagnosis.json").write_text(
    json.dumps(
        diagnosis,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


print()
print("===== CUADEBUG DIAGNOSIS =====")
print(json.dumps(
    diagnosis,
    indent=2,
    ensure_ascii=False,
))


# ============================================================
# Evaluation happens AFTER diagnosis.
# Private ground truth was never put into either model prompt.
# ============================================================

gt = json.loads(
    (
        PRIVATE /
        "ground_truth_f4.json"
    ).read_text(
        encoding="utf-8"
    )
)

pred_step = diagnosis.get(
    "root_error_step"
)

try:
    pred_step = int(pred_step)
except Exception:
    pred_step = None

true_step = int(
    gt["ground_truth_root_step"]
)


artifact_pred = str(
    diagnosis.get("artifact") or ""
)

expected_pred = str(
    diagnosis.get("expected") or ""
)


evaluation = {
    "method":
        "CUADebug-style two-pass pilot",

    "reasoning_available":
        False,

    "candidate_steps":
        candidate_steps,

    "predicted_root_step":
        pred_step,

    "ground_truth_root_step":
        true_step,

    "root_step_exact":
        pred_step == true_step,

    "artifact_prediction":
        artifact_pred,

    "artifact_exact":
        artifact_pred
        == "Headcount_Plan!F4",

    "expected_prediction":
        expected_pred,

    "expected_formula_contains_C4":
        "VLOOKUP(C4" in expected_pred,

    "ground_truth_used_in_prompt":
        False,
}


(OUT / "evaluation.json").write_text(
    json.dumps(
        evaluation,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


print()
print("===== PRIVATE EVALUATION =====")
print(json.dumps(
    evaluation,
    indent=2,
    ensure_ascii=False,
))
