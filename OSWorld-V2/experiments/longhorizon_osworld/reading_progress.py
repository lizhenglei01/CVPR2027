"""Durable, task-agnostic evidence notes for GUI content inspection.

The ledger complements, rather than replaces, the semantic-step cursor and
visual candidate coverage ledger. Model-reported observations remain
provisional until independently reviewed against their visual evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping


def _text(value: object, limit: int = 2000) -> str:
    return str(value or "").strip()[:limit]


def _stable_id(*parts: object) -> str:
    raw = "\x1f".join(_text(part, 4000) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def scope_for_step(step_id: str, goal: str) -> str:
    step_id = _text(step_id, 200)
    if step_id and step_id.casefold() != "unknown":
        return step_id
    goal = _text(goal)
    return f"goal-{_stable_id(goal)}" if goal else "unscoped"


def step_context_from_prompt(prompt: str) -> tuple[str, str]:
    """Recover the active step and goal from the task context, if present."""
    raw = str(prompt or "")
    patterns = (
        r"(?im)^\s*持久语义步骤 ID\s*[:：]\s*([^\s]+)",
        r"(?im)^\s*(?:本轮小步骤 ID|当前小步骤 ID)\s*[:：]\s*([^\s]+)",
        r"(?im)^\s*当前步骤ID\s*[:：]\s*([^\s]+)",
        r"(?im)^\s*当前步骤ID\s*[:：]\s*(S\d+)\b",
    )
    step_id = ""
    for pattern in patterns:
        match = re.search(pattern, raw)
        if match:
            step_id = match.group(1).strip()
            break
    goal_patterns = (
        r"(?im)^\s*(?:本轮小步骤|当前步骤)\s*[:：]\s*(.+)$",
        r"(?im)^\s*当前执行步骤\s*[:：]\s*(.+)$",
        r"(?im)^\s*当前语义步骤目标\s*[:：]\s*(.+)$",
    )
    goal = ""
    for pattern in goal_patterns:
        match = re.search(pattern, raw)
        if match:
            goal = match.group(1).strip()
            break
    return step_id, goal


class ReadingProgressLedger:
    """Append-only observations grouped by active semantic goal."""

    SCHEMA_VERSION = 1
    MAX_SCOPES = 40
    MAX_OBSERVATIONS = 300

    def __init__(self, data: Mapping[str, Any] | None = None) -> None:
        raw = dict(data or {})
        scopes = raw.get("scopes")
        self.scopes: dict[str, dict[str, Any]] = (
            {str(key): dict(value) for key, value in scopes.items() if isinstance(value, dict)}
            if isinstance(scopes, dict) else {}
        )

    @classmethod
    def load(cls, path: Path) -> "ReadingProgressLedger":
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            value = {}
        return cls(value if isinstance(value, dict) else {})

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.SCHEMA_VERSION, "scopes": self.scopes}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass

    def _get_scope(self, scope_id: str, goal: str) -> dict[str, Any]:
        scope_id = _text(scope_id, 200) or scope_for_step("", goal)
        scope = self.scopes.setdefault(scope_id, {
            "scope_id": scope_id,
            "goal": _text(goal),
            "observations": [],
            "reviews": [],
            "remaining_gaps": [],
            "feedback_history": [],
            "content_coverage_active": False,
        })
        if goal and not scope.get("goal"):
            scope["goal"] = _text(goal)
        return scope

    @staticmethod
    def _evidence_ref(value: object, workspace: Path | None) -> str:
        raw = _text(value, 2000)
        if not raw:
            return ""
        candidate = Path(raw)
        if workspace is not None:
            try:
                return str(candidate.resolve().relative_to(workspace.resolve()))
            except (OSError, ValueError):
                pass
        return raw

    def record_observations(
        self,
        *,
        scope_id: str,
        goal: str,
        round_index: int,
        action_index: int,
        notes: Iterable[Mapping[str, object]] = (),
        coverage_updates: Iterable[Mapping[str, object]] = (),
        evidence_paths: Iterable[object] = (),
        workspace: Path | None = None,
    ) -> list[dict[str, Any]]:
        scope = self._get_scope(scope_id, goal)
        observations = scope.setdefault("observations", [])
        existing = {str(item.get("observation_id")) for item in observations if isinstance(item, dict)}
        refs = list(dict.fromkeys(
            ref for ref in (self._evidence_ref(path, workspace) for path in evidence_paths) if ref
        ))[-8:]
        recorded: list[dict[str, Any]] = []

        def add(unit: object, fact: object, source: object, status: object) -> None:
            fact_text = _text(fact)
            if not fact_text:
                return
            unit_text = _text(unit, 300)
            source_text = _text(source, 500) or "界面证据未细分"
            status_text = str(status or "observed").strip().casefold()
            if status_text not in {"observed", "covered", "partial", "uncertain"}:
                status_text = "uncertain"
            observation_id = _stable_id(scope_id, unit_text, fact_text, source_text)
            old = next((item for item in observations if item.get("observation_id") == observation_id), None)
            if old is None:
                old = {
                    "observation_id": observation_id,
                    "unit": unit_text,
                    "fact": fact_text,
                    "source": source_text,
                    "coverage_status": status_text,
                    "verification": "unverified",
                    "first_seen_round": int(round_index),
                    "last_seen_round": int(round_index),
                    "action_index": int(action_index),
                    "evidence_refs": refs,
                }
                observations.append(old)
                existing.add(observation_id)
            else:
                old["last_seen_round"] = int(round_index)
                old["action_index"] = int(action_index)
                old["coverage_status"] = status_text
                old["evidence_refs"] = list(dict.fromkeys(list(old.get("evidence_refs", [])) + refs))[-8:]
            recorded.append(dict(old))

        for note in notes:
            if isinstance(note, Mapping):
                add(note.get("unit") or note.get("source"), note.get("fact"), note.get("source"), "observed")
        for update in coverage_updates:
            if isinstance(update, Mapping):
                scope["content_coverage_active"] = True
                add(
                    update.get("unit"),
                    update.get("summary") or update.get("fact"),
                    update.get("evidence") or "当前动作截图",
                    update.get("status"),
                )
        scope["observations"] = observations[-self.MAX_OBSERVATIONS:]
        scope["last_update_round"] = int(round_index)
        self.scopes = dict(list(self.scopes.items())[-self.MAX_SCOPES:])
        return recorded

    def record_review(
        self,
        *,
        scope_id: str,
        goal: str,
        round_index: int,
        role: str,
        decision: str,
        confirmed_ids: Iterable[object] = (),
        rejected_ids: Iterable[object] = (),
        remaining_gaps: Iterable[object] = (),
        reason: str = "",
        evidence_refs: Iterable[object] = (),
    ) -> dict[str, Any]:
        scope = self._get_scope(scope_id, goal)
        decision_text = str(decision or "UNCERTAIN").upper()
        if decision_text not in {"COMPLETE", "INCOMPLETE", "UNCERTAIN", "NOT_APPLICABLE"}:
            decision_text = "UNCERTAIN"
        confirmed = {str(item) for item in confirmed_ids if str(item).strip()}
        rejected = {str(item) for item in rejected_ids if str(item).strip()}
        for observation in scope.get("observations", []):
            oid = str(observation.get("observation_id") or "")
            if oid in confirmed:
                observation["verification"] = "auditor_confirmed"
            elif oid in rejected:
                observation["verification"] = "auditor_rejected"
        gaps = [_text(item, 500) for item in remaining_gaps if _text(item, 500)][:30]
        review = {
            "round": int(round_index),
            "role": _text(role, 80),
            "decision": decision_text,
            "confirmed_ids": sorted(confirmed),
            "rejected_ids": sorted(rejected),
            "remaining_gaps": gaps,
            "reason": _text(reason),
            "evidence_refs": [_text(item, 2000) for item in evidence_refs if _text(item, 2000)][:12],
        }
        scope.setdefault("reviews", []).append(review)
        scope["reviews"] = scope["reviews"][-50:]
        scope["last_review"] = review
        scope["remaining_gaps"] = gaps
        scope["last_update_round"] = int(round_index)
        return review

    def record_feedback(
        self,
        *,
        scope_id: str,
        goal: str,
        round_index: int,
        action_index: int,
        decision: str,
        quality: str,
        observed_change: str,
        remaining_gap: str,
        next_strategy: str,
    ) -> dict[str, Any]:
        scope = self._get_scope(scope_id, goal)
        gaps = [_text(remaining_gap, 1000)] if _text(remaining_gap, 1000) else []
        item = {
            "round": int(round_index),
            "action_index": int(action_index),
            "decision": _text(decision, 40).upper(),
            "quality": _text(quality, 40).upper(),
            "observed_change": _text(observed_change),
            "remaining_gaps": gaps,
            "next_strategy": _text(next_strategy),
        }
        scope.setdefault("feedback_history", []).append(item)
        scope["feedback_history"] = scope["feedback_history"][-100:]
        scope["last_feedback"] = item
        if gaps:
            scope["remaining_gaps"] = gaps
        scope["last_update_round"] = int(round_index)
        return item

    def summary(self, scope_id: str) -> dict[str, Any]:
        scope = self.scopes.get(str(scope_id))
        if not scope:
            return {}
        observations = list(scope.get("observations", []))
        return {
            "scope_id": scope.get("scope_id"),
            "goal": scope.get("goal", ""),
            "observation_count": len(observations),
            "verified_count": sum(item.get("verification") == "auditor_confirmed" for item in observations),
            "unverified_count": sum(item.get("verification") == "unverified" for item in observations),
            "content_coverage_active": bool(scope.get("content_coverage_active", False)),
            "observations": observations,
            "remaining_gaps": list(scope.get("remaining_gaps", [])),
            "last_review": scope.get("last_review"),
            "reviews": list(scope.get("reviews", [])),
            "last_feedback": scope.get("last_feedback"),
        }

    def render_context(self, scope_id: str, *, role: str, max_observations: int = 24) -> str:
        summary = self.summary(scope_id)
        if not summary:
            return ""
        payload: dict[str, Any] = {
            "scope_id": summary["scope_id"],
            "goal": summary["goal"],
            "remaining_gaps": summary["remaining_gaps"],
            "last_review": summary["last_review"],
            "last_feedback": summary["last_feedback"],
            "content_coverage_active": summary["content_coverage_active"],
        }
        if role == "manager":
            payload.update({
                "observation_count": summary["observation_count"],
                "verified_count": summary["verified_count"],
                "recent_observations": summary["observations"][-8:],
            })
        else:
            payload["observations"] = summary["observations"][-max(1, int(max_observations)):]
        text = (
            "跨轮累积的任务相关内容记录。执行器/判断器记录默认未核实，不是真值；"
            "按证据引用检查，缺少证据的内容保持不确定。\n"
        )
        if role == "gui_auditor":
            text += "请核对记录与本轮任务、动作和截图是否一致，指出确认、矛盾和剩余缺口；不要把未列出的范围视为已覆盖。\n"
        elif role in {"gui_executor", "action_verifier"}:
            text += "续做时参考已有记录，避免重复已确认内容，优先补足剩余缺口；记录有疑问时先重新观察。\n"
        return text + json.dumps(payload, ensure_ascii=False, indent=2)

    def evidence_paths(self, scope_id: str, *, limit: int = 6) -> list[str]:
        scope = self.scopes.get(str(scope_id)) or {}
        paths: list[str] = []
        for observation in scope.get("observations", []):
            for raw in observation.get("evidence_refs", []):
                value = _text(raw, 2000)
                if value and value not in paths:
                    paths.append(value)
        return paths[-max(0, int(limit)):]


def parse_review_control(text: str) -> dict[str, Any] | None:
    match = re.search(r"(?im)^\s*READING_PROGRESS_REVIEW\s*[:=：]\s*", str(text or ""))
    if not match:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(str(text)[match.end():].lstrip())
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def enforce_reading_completion_review(
    report: str,
    *,
    content_coverage_active: bool,
    report_is_complete: bool,
    review_decision: str,
    required_coverage_ids: Iterable[object] = (),
    confirmed_ids: Iterable[object] = (),
    remaining_gaps: Iterable[object] = (),
) -> str:
    """Require an explicit cumulative-reading review before accepting completion."""
    decision = str(review_decision or "").strip().upper()
    required = {str(item).strip() for item in required_coverage_ids if str(item).strip()}
    confirmed = {str(item).strip() for item in confirmed_ids if str(item).strip()}
    gaps = [str(item).strip() for item in remaining_gaps if str(item).strip()]
    review_complete = bool(required) and decision == "COMPLETE" and required.issubset(confirmed) and not gaps
    if not content_coverage_active or not report_is_complete or review_complete:
        return str(report)

    lines = str(report).splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        replaced = re.sub(
            r"^(\s*(?:状态|status)\s*[:：]\s*).+$",
            r"\1incomplete",
            line,
            count=1,
            flags=re.IGNORECASE,
        )
        lines[index] = replaced if replaced != line else "状态: incomplete"
        break
    gated_report = "\n".join(lines).rstrip()
    control_match = re.search(r"(?im)^\s*READING_PROGRESS_REVIEW\s*[:=：]\s*", gated_report)
    if control_match:
        try:
            control, end = json.JSONDecoder().raw_decode(gated_report[control_match.end():].lstrip())
            if isinstance(control, dict):
                control["decision"] = "INCOMPLETE"
                start = control_match.end()
                raw_tail = gated_report[start:]
                leading = len(raw_tail) - len(raw_tail.lstrip())
                json_start = start + leading
                gated_report = gated_report[:json_start] + json.dumps(control, ensure_ascii=False) + gated_report[json_start + end:]
        except (json.JSONDecodeError, TypeError):
            pass
    return gated_report + "\n阅读覆盖门控：累计覆盖项未全部确认或仍有缺口；当前步骤保持未完成。"
