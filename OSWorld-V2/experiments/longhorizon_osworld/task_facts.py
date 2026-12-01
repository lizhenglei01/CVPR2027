"""Small, checkpointable ledger for stable task-specific facts.

Facts are conclusions grounded in the original task and visible evidence. Once
confirmed, a conflicting later model suggestion is recorded as a conflict and
never silently replaces the earlier fact.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1


def build_resolution_prompt(task: str, observed_facts: list[dict[str, Any]]) -> str:
    """Build the one-time, history-free prompt used to resolve task relations."""
    return (
        "你是任务事实整理器。只根据原始任务文字和屏幕上能读到的内容，整理完成任务必须稳定复用的对象关系。"
        "不要查看评分规则，不要把画面当前的错误位置当成目标关系，也不要参考 Manager 的计划或以前模型的结论。"
        "只有原任务和可见文字能支持时才给 confirmed；理由要说明语义依据。证据不足时给 unresolved，不要猜。"
        "关系用简短、稳定的自然语言描述，例如 spoken_by、points_to。每个事实必须带依据和证据出处。"
        "只返回 JSON：{\"facts\":[{\"fact_id\":\"F001\",\"subject\":\"可见对象或原文\","
        "\"relation\":\"关系\",\"object\":\"对应对象\",\"basis\":\"具体依据\","
        "\"evidence_refs\":[\"task|task_state|reading_progress|screenshot\"],"
        "\"confidence\":\"low|medium|high\"}]}\n\n"
        + json.dumps({
            "original_task": task,
            "visible_observations": observed_facts[-40:],
        }, ensure_ascii=False, indent=2)
    )


def _read(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    try:
        value = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        value = {}
    if not isinstance(value, dict):
        value = {}
    value.setdefault("schema_version", SCHEMA_VERSION)
    value.setdefault("confirmed_facts", [])
    value.setdefault("unresolved_facts", [])
    value.setdefault("conflicts", [])
    value.setdefault("resolution_attempted", False)
    return value


def _write(path: str | Path, value: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def confirmed_facts(path: str | Path) -> list[dict[str, Any]]:
    facts = _read(path).get("confirmed_facts", [])
    return [item for item in facts if isinstance(item, dict)] if isinstance(facts, list) else []


def merge_review_facts(
    path: str | Path,
    proposals: Any,
    *,
    round_index: int,
) -> dict[str, Any]:
    """Store evidenced facts without allowing silent changes to confirmed ones."""
    state = _read(path)
    if not isinstance(proposals, list):
        return state
    now = datetime.now(timezone.utc).isoformat()
    confirmed = state["confirmed_facts"]
    unresolved = state["unresolved_facts"]
    conflicts = state["conflicts"]
    for proposal in proposals:
        if not isinstance(proposal, dict):
            continue
        fact = {
            "fact_id": str(proposal.get("fact_id") or "").strip(),
            "subject": str(proposal.get("subject") or "").strip(),
            "relation": str(proposal.get("relation") or "").strip().lower(),
            "object": str(proposal.get("object") or "").strip(),
            "basis": str(proposal.get("basis") or "").strip(),
            "evidence_refs": [str(item).strip() for item in proposal.get("evidence_refs", []) if str(item).strip()]
            if isinstance(proposal.get("evidence_refs"), list) else [],
            "confidence": str(proposal.get("confidence") or "low").strip().lower(),
        }
        if not all(fact[key] for key in ("fact_id", "subject", "relation", "object", "basis")):
            continue
        if not fact["evidence_refs"] or fact["confidence"] not in {"medium", "high"}:
            item = {**fact, "status": "unresolved", "last_seen_round": int(round_index), "updated_at": now}
            unresolved[:] = [old for old in unresolved if old.get("fact_id") != fact["fact_id"]]
            unresolved.append(item)
            continue
        same_key = next(
            (old for old in confirmed if (old.get("subject"), old.get("relation")) == (fact["subject"], fact["relation"])),
            None,
        )
        if same_key and str(same_key.get("object")) != fact["object"]:
            conflicts.append({
                "fact_id": fact["fact_id"],
                "existing_fact_id": same_key.get("fact_id"),
                "subject": fact["subject"],
                "relation": fact["relation"],
                "existing_object": same_key.get("object"),
                "proposed_object": fact["object"],
                "basis": fact["basis"],
                "evidence_refs": fact["evidence_refs"],
                "round": int(round_index),
                "recorded_at": now,
            })
            continue
        if same_key:
            same_key["last_confirmed_round"] = int(round_index)
            same_key["last_evidence_refs"] = fact["evidence_refs"]
            same_key["last_basis"] = fact["basis"]
            same_key["updated_at"] = now
        else:
            confirmed.append({
                **fact,
                "status": "confirmed",
                "confirmed_round": int(round_index),
                "last_confirmed_round": int(round_index),
                "confirmed_at": now,
            })
            unresolved[:] = [old for old in unresolved if old.get("fact_id") != fact["fact_id"]]
    _write(path, state)
    return state


def parse_plan_fact_bindings(plan_text: str) -> list[dict[str, Any]] | None:
    """Parse the optional one-line JSON assertion emitted by Manager."""
    import re

    match = re.search(r"(?im)^\s*TASK_FACT_BINDINGS\s*=\s*(\[.*\])\s*$", str(plan_text or ""))
    if not match:
        return None
    try:
        value = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else None


def check_plan_bindings(plan_text: str, facts: list[dict[str, Any]]) -> tuple[bool, str]:
    """Deterministically require Manager to echo the confirmed relations."""
    bindings = parse_plan_fact_bindings(plan_text)
    if bindings is None:
        return False, "缺少或无法解析 TASK_FACT_BINDINGS。"
    actual_by_id: dict[str, list[tuple[str, str, str]]] = {}
    for item in bindings:
        fact_id = str(item.get("fact_id") or "").strip()
        if fact_id:
            actual_by_id.setdefault(fact_id, []).append((
                str(item.get("subject") or "").strip().casefold(),
                str(item.get("relation") or "").strip().casefold(),
                str(item.get("object") or "").strip().casefold(),
            ))
    missing_or_changed = []
    for item in facts:
        fact_id = str(item.get("fact_id") or "")
        expected = (
            str(item.get("subject") or "").strip().casefold(),
            str(item.get("relation") or "").strip().casefold(),
            str(item.get("object") or "").strip().casefold(),
        )
        if actual_by_id.get(fact_id) != [expected]:
            missing_or_changed.append(item)
    if missing_or_changed:
        details = "；".join(
            f"{item.get('fact_id')}: {item.get('subject')} / {item.get('relation')} 应为 {item.get('object')}"
            for item in missing_or_changed
        )
        return False, f"计划未沿用已确认的关系：{details}。"
    return True, "计划引用了全部已确认的关系。"
