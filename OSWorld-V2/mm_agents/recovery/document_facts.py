from __future__ import annotations

import base64
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from json_repair import repair_json
from openai import OpenAI


def render_pdf(pdf_bytes: bytes, directory: Path) -> List[Path]:
    pdf_path = directory / "document.pdf"
    pdf_path.write_bytes(pdf_bytes)

    prefix = directory / "page"
    result = subprocess.run(
        ["pdftoppm", "-png", "-r", "150", str(pdf_path), str(prefix)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"pdftoppm failed: {result.stderr[-500:]}"
        )

    return sorted(directory.glob("page-*.png"))


def extract_document_facts(
    document_bytes: bytes,
    *,
    api_key: str,
    base_url: str,
    model: str,
) -> List[Dict[str, Any]]:
    """
    从文档中提取显式事实，不知道Task080、不知道role/ramp/quota。

    每条事实统一成：
      entity            谁/什么对象
      field             哪个属性
      value             原始可见值
      normalized_value  归一化值
      kind              numeric/text
      unit              percent/currency/count/text/other
      evidence          简短原文语义
    """

    with tempfile.TemporaryDirectory(
        prefix="artifact_document_facts_"
    ) as raw_dir:
        pages = render_pdf(
            document_bytes,
            Path(raw_dir),
        )

        if not pages:
            raise RuntimeError("No rendered PDF pages")

        content: List[Dict[str, Any]] = [{
            "type": "text",
            "text": """
Read the supplied document and extract explicit factual constraints that
could be checked against another file.

Do not assume any particular task, spreadsheet, worksheet, schema, role,
or field names.

Return JSON only:

{
  "facts": [
    {
      "entity": "object/person/category this fact belongs to",
      "field": "property or attribute name",
      "value": "visible value as written",
      "normalized_value": 0.0,
      "kind": "numeric",
      "unit": "percent",
      "evidence": "short description of the explicit document fact"
    }
  ]
}

Rules:
- Extract only explicitly visible facts.
- Return at most 40 atomic facts.
- Prioritize numeric, percentage, categorical, mapping, and table-like facts
  that could directly match a field in another artifact.
- Skip background prose, explanations, and broad policy statements unless
  they define a concrete checkable value or category.
- Do not infer missing values.
- For percentages, normalized_value must be decimal form:
  55% -> 0.55.
- For currency or counts, normalized_value should be numeric when possible.
- For text/categorical values, normalized_value may be the same text.
- Preserve meaningful entity names and field names from the document.
- Ignore decorative prose that cannot constrain another artifact.
""",
        }]

        for page in pages:
            encoded = base64.b64encode(
                page.read_bytes()
            ).decode("ascii")

            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{encoded}"
                },
            })

        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=180,
            max_retries=3,
        )

        raw = ""
        last_response = None

        for attempt in range(3):
            response = client.chat.completions.create(
                model=model,
                messages=[{
                    "role": "user",
                    "content": content,
                }],
                max_tokens=5000,
                response_format={"type": "json_object"},
                extra_body={
                    "thinking": {"type": "disabled"}
                },
            )

            last_response = response
            raw = response.choices[0].message.content or ""

            if raw.strip():
                break

            print(
                f"[document_facts] empty model response "
                f"attempt={attempt + 1}/3"
            )

        if not raw.strip():
            try:
                debug = last_response.model_dump_json(indent=2)
            except Exception:
                debug = repr(last_response)

            Path("/tmp/document_facts_last_response.txt").write_text(
                debug,
                encoding="utf-8",
            )

            raise RuntimeError(
                "Document fact extractor received empty model output "
                "after 3 attempts. Raw response saved to "
                "/tmp/document_facts_last_response.txt"
            )

        try:
            parsed = json.loads(repair_json(raw))
        except Exception as exc:
            Path("/tmp/document_facts_raw.txt").write_text(
                raw,
                encoding="utf-8",
            )
            raise RuntimeError(
                "Document fact extractor returned non-JSON content; "
                "saved to /tmp/document_facts_raw.txt"
            ) from exc

        facts = parsed.get("facts", [])

        if not isinstance(facts, list):
            raise ValueError(
                "Generic document extractor did not return facts[]"
            )

        cleaned: List[Dict[str, Any]] = []

        for fact in facts:
            if not isinstance(fact, dict):
                continue

            entity = str(
                fact.get("entity", "")
            ).strip()

            field = str(
                fact.get("field", "")
            ).strip()

            if not field:
                continue

            cleaned.append({
                "entity": entity,
                "field": field,
                "value": fact.get("value"),
                "normalized_value": fact.get(
                    "normalized_value",
                    fact.get("value"),
                ),
                "kind": str(
                    fact.get("kind", "text")
                ).strip().lower(),
                "unit": str(
                    fact.get("unit", "other")
                ).strip().lower(),
                "evidence": str(
                    fact.get("evidence", "")
                ).strip(),
            })

        return cleaned
