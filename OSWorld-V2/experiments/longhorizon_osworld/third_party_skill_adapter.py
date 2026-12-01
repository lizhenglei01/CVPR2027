"""第三方技能包兼容层。

这个模块只读取第三方仓库的公开技能格式，不修改第三方代码，也不直接执行
第三方技能。它把 MMSkills 的技能包、EvoSkill 的技能目录和 Memento 的
生命周期元数据转换为当前 GUI Executor 能理解的只读参考对象。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SkillReference:
    """统一后的只读技能参考。"""

    name: str
    source: str
    path: str
    description: str = ""
    procedure: str = ""
    state_cards: list[dict[str, Any]] = field(default_factory=list)
    failure_recovery: str = ""
    reference_images: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "path": self.path,
            "description": self.description,
            "procedure": self.procedure[:5000],
            "state_cards": self.state_cards[:6],
            "failure_recovery": self.failure_recovery[:2000],
            "reference_images": self.reference_images,
            "metadata": self.metadata,
        }


def _front_matter(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines()[:20]:
        match = re.match(r"^\s*([A-Za-z_][\w-]*)\s*:\s*(.*?)\s*$", line)
        if match:
            values[match.group(1).lower()] = match.group(2).strip().strip("'\"")
    return values


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_mmskill(skill_file: Path, root: Path) -> SkillReference | None:
    try:
        procedure = skill_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    metadata = _front_matter(procedure)
    package = skill_file.parent
    plan_payload = _load_json(package / "plan.json")
    retrieval = plan_payload.get("retrieval", {})
    if not isinstance(retrieval, dict):
        retrieval = {}
    cards_payload = _load_json(package / "runtime_state_cards.json")
    cards: list[dict[str, Any]] = []
    for card in cards_payload.get("states", [])[:8]:
        if not isinstance(card, dict):
            continue
        cards.append({
            "state_id": card.get("state_id"),
            "state_name": card.get("state_name"),
            "when_to_use": card.get("when_to_use"),
            "when_not_to_use": card.get("when_not_to_use"),
            "visible_cues": card.get("visible_cues", [])[:6],
            "verification_cue": card.get("verification_cue"),
            "failure_recovery_summary": card.get("failure_recovery_summary"),
        })
    images = sorted(
        str(item.relative_to(package))
        for item in (package / "Images").glob("*")
        if item.is_file()
    ) if (package / "Images").exists() else []
    return SkillReference(
        name=metadata.get("name") or package.name,
        source="mmskills",
        path=str(skill_file.relative_to(root)),
        description=metadata.get("description", ""),
        procedure=procedure,
        state_cards=cards,
        failure_recovery="\n".join(
            str(card.get("failure_recovery_summary") or "")
            for card in cards
            if card.get("failure_recovery_summary")
        ),
        reference_images=images,
        metadata={
            "domain": skill_file.relative_to(root).parts[0] if len(skill_file.relative_to(root).parts) > 0 else "",
            "application": skill_file.relative_to(root).parts[1] if len(skill_file.relative_to(root).parts) > 1 else "",
            "runtime_state_schema": cards_payload.get("schema_version"),
            "overview": plan_payload.get("overview", ""),
            "when_to_use": plan_payload.get("when_to_use", []),
            "retrieval": retrieval,
            "runtime_skill_id": plan_payload.get("runtime_skill_id"),
        },
    )


def load_mmskills_catalog(root: str | Path) -> list[SkillReference]:
    """读取 MMSkills 技能目录。"""
    base = Path(root)
    if not base.exists():
        return []
    result: list[SkillReference] = []
    for skill_file in sorted(base.glob("**/SKILL.md")):
        # multi_apps/SKILL.md 是领域索引，不是具体技能包。
        if skill_file.parent.name == "multi_apps":
            continue
        skill = _read_mmskill(skill_file, base)
        if skill is not None:
            result.append(skill)
    return result


def _words(value: str) -> set[str]:
    return set(re.findall(r"[\w\u4e00-\u9fff]+", value.lower()))


def retrieve_mmskills(root: str | Path, query: str, limit: int = 3) -> list[dict[str, Any]]:
    """按当前查询检索 MMSkills；支持 plan.json 声明的能力线索。"""
    query_words = _words(query)
    aliases = {
        "幻灯片": {"slide", "impress", "presentation"},
        "演示文稿": {"slide", "impress", "presentation"},
        "文字框": {"text", "textbox", "content"},
        "布局": {"layout", "structure"},
        "弹窗": {"dialog", "popup", "modal"},
        "窗口": {"window", "application", "app"},
        "表格": {"calc", "spreadsheet", "table"},
        "确认": {"verify", "verification", "check"},
        "选择": {"select", "selected", "thumbnail", "navigator"},
        "选中": {"select", "selected", "thumbnail", "navigator"},
        "画布": {"canvas"},
        "缩略图": {"thumbnail", "navigator"},
    }
    for source, target in aliases.items():
        if source in query.lower():
            query_words.update(target)
    ranked: list[tuple[int, SkillReference]] = []
    for skill in load_mmskills_catalog(root):
        retrieval = skill.metadata.get("retrieval", {})
        required_any = retrieval.get("required_any", []) if isinstance(retrieval, dict) else []
        if not isinstance(required_any, list):
            required_any = []
        matched_required = [
            str(item).strip() for item in required_any
            if str(item).strip() and str(item).lower() in query.lower()
        ]
        # A declared capability phrase is a gate, not just another broad
        # keyword. This prevents an emptiness Skill from being selected for
        # layout work (and vice versa) merely because both mention GUI review.
        if required_any and not matched_required:
            continue
        searchable = _words(" ".join([
            skill.name,
            skill.description,
            skill.metadata.get("application", ""),
            skill.procedure[:5000],
        ]))
        declared_keywords = retrieval.get("keywords", []) if isinstance(retrieval, dict) else []
        if not isinstance(declared_keywords, list):
            declared_keywords = []
        matched_keywords = [
            str(item).strip() for item in declared_keywords
            if str(item).strip() and str(item).lower() in query.lower()
        ]
        score = len(query_words & searchable) + 4 * len(matched_required) + len(matched_keywords)
        if score:
            ranked.append((score, skill))
    ranked.sort(key=lambda item: item[0], reverse=True)
    results = []
    for score, skill in ranked[:limit]:
        item = skill.to_prompt_dict()
        retrieval = skill.metadata.get("retrieval", {})
        required_any = retrieval.get("required_any", []) if isinstance(retrieval, dict) else []
        item["matched_required_any"] = [
            str(phrase).strip() for phrase in required_any
            if str(phrase).strip() and str(phrase).lower() in query.lower()
        ] if isinstance(required_any, list) else []
        item["score"] = score
        results.append(item)
    return results


def map_lifecycle_status(status: str | None) -> str:
    """把当前技能状态映射为 Memento 风格的生命周期标签。"""
    value = str(status or "").upper()
    return {
        "CANDIDATE": "candidate",
        "VALIDATED": "validated",
        "TRUSTED": "trusted",
        "DEGRADED": "degraded",
        "DEPRECATED": "deprecated",
    }.get(value, "candidate")


__all__ = ["SkillReference", "load_mmskills_catalog", "retrieve_mmskills", "map_lifecycle_status"]
