"""Low-cost evidence checks used only by the MAM controller.

This module does not decide whether a field is correct.  It only finds a
verifier PASS whose negative field claim has no visible supporting source.
The Actor is then asked to inspect the relevant material before MAM considers
Memory or Skill evolution.
"""

from __future__ import annotations

import re


_NEGATIVE_FIELD_PATTERNS = (
    re.compile(r"(?:marks|mark)\s+(?P<field>[\w /_-]{2,80}?)\s+as\s+not\s+(?:provided|found|attached)", re.I),
    re.compile(r"(?P<field>[\w /_-]{2,80})\s+(?:is|are|was|were)\s+not\s+provided", re.I),
    re.compile(r"(?P<field>[\w /_-]{2,80})\s+(?:is|are|was|were)\s+not\s+found", re.I),
    re.compile(r"(?P<field>[\w /_-]{2,80})\s+(?:is|are|was|were)\s+missing", re.I),
    re.compile(r"(?:no|without)\s+(?P<field>[\w /_-]{2,80})\s+(?:was|were|is|are)\s+(?:provided|found|attached)", re.I),
)

_NON_FIELD_NEGATIONS = (
    "no material discrepancy",
    "no discrepancy",
    "no issue",
    "no error",
)


def _clean_field(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip(" .,:;()-")
    return value[:120]


class FieldEvidenceChecker:
    """Detect unsupported negative field claims in an original PASS report."""

    def inspect(self, event: dict) -> dict:
        result = {
            "request_evidence": False,
            "signals": [],
            "fields": [],
            "source": "original_verifier_findings",
        }
        if event.get("kind") != "verification" or event.get("verdict") != "pass":
            return result
        text = str(event.get("findings") or "")
        if not text:
            return result
        lowered = text.lower()
        for phrase in _NON_FIELD_NEGATIONS:
            lowered = lowered.replace(phrase, " ")
        for pattern in _NEGATIVE_FIELD_PATTERNS:
            for match in pattern.finditer(lowered):
                field = _clean_field(match.group("field"))
                quote = text[match.start():match.end()].strip()
                if not field or len(field) < 2:
                    continue
                result["fields"].append({"field": field, "claim_quote": quote})
        if result["fields"]:
            result["request_evidence"] = True
            result["signals"].append("negative_field_claim_requires_source")
            result["reason"] = (
                "Verifier PASS contains a negative field claim without a separately "
                "anchored supporting source; request a targeted material check."
            )
        return result
