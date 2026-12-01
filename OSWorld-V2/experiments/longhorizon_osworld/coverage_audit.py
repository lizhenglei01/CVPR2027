"""通用目标覆盖审计。

这个模块只处理“扫描结果是否足以释放当前语义步骤”，不认识任何任务的
对象名称、文件、坐标或 evaluator。正式运行时，候选对象来自允许模型看到的
截图/局部图；本模块只负责把模型的视觉报告规范化、去重并做宿主侧门控。

核心不变量：一次动作之后，旧的 PASS 不能直接释放步骤，必须重新扫描整个
scope；候选集合稳定、每个候选 PASS 且没有 UNKNOWN/FAIL 时才允许完成。
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping


PASS = "PASS"
FAIL = "FAIL"
UNKNOWN = "UNKNOWN"
VALID_STATUSES = {PASS, FAIL, UNKNOWN}


def _clean_status(value: object) -> str:
    text = str(value or "").strip().upper()
    aliases = {
        "PASSED": PASS,
        "通过": PASS,
        "OK": PASS,
        "FAILED": FAIL,
        "失败": FAIL,
        "NOT_OK": FAIL,
        "UNRESOLVED": UNKNOWN,
        "不确定": UNKNOWN,
        "未知": UNKNOWN,
        "CANDIDATE": UNKNOWN,
    }
    text = aliases.get(text, text)
    return text if text in VALID_STATUSES else UNKNOWN


def _json_after_marker(text: str, marker: str, default: Any) -> Any:
    """Parse one JSON value after a fixed marker without requiring one-line JSON."""
    match = re.search(rf"(?im)^\s*{re.escape(marker)}\s*[:=：]\s*", text)
    if not match:
        return default
    decoder = json.JSONDecoder()
    try:
        value, _ = decoder.raw_decode(text[match.end():].lstrip())
        return value
    except (json.JSONDecodeError, TypeError):
        return default


def _as_bbox(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        values = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if not all(value >= 0 for value in values) or values[2] <= values[0] or values[3] <= values[1]:
        return None
    return values


@dataclass
class CoverageCandidate:
    candidate_id: str
    object_type: str
    status: str = UNKNOWN
    label: str = ""
    bbox: list[float] | None = None
    evidence: str = ""
    failure_reason: str = ""
    last_seen_generation: int = 0

    @classmethod
    def from_mapping(cls, value: Mapping[str, object], generation: int = 0) -> "CoverageCandidate | None":
        object_type = str(value.get("object_type") or value.get("type") or "").strip()
        candidate_id = str(value.get("candidate_id") or value.get("id") or value.get("key") or "").strip()
        # A scanner must provide a stable semantic id/fingerprint. Coordinates
        # alone are deliberately not promoted to identity: a moved object is
        # still the same object and must remain in the coverage ledger.
        if not candidate_id:
            candidate_id = str(value.get("fingerprint") or "").strip()
        if not candidate_id or not object_type:
            return None
        return cls(
            candidate_id=candidate_id,
            object_type=object_type,
            status=_clean_status(value.get("status")),
            label=str(value.get("label") or value.get("name") or "").strip(),
            bbox=_as_bbox(value.get("bbox")),
            evidence=str(value.get("evidence") or "").strip()[:2000],
            failure_reason=str(value.get("failure_reason") or value.get("reason") or "").strip()[:1000],
            last_seen_generation=generation,
        )


@dataclass
class CoverageScan:
    scope_id: str
    candidates: list[CoverageCandidate] = field(default_factory=list)
    scanner_status: str = "OK"
    evidence: str = ""
    source: str = "visual_report"


@dataclass
class CoverageLedger:
    scope_id: str
    object_types: list[str] = field(default_factory=list)
    completion_criteria: str = ""
    preserve_constraints: list[str] = field(default_factory=list)
    required_stable_scans: int = 2
    allow_empty: bool = False
    generation: int = 0
    stable_observations: int = 0
    last_candidate_ids: list[str] = field(default_factory=list)
    candidates: dict[str, CoverageCandidate] = field(default_factory=dict)
    scan_history: list[dict[str, object]] = field(default_factory=list)
    rescan_required: bool = True
    mutation_serial: int = 0
    last_scan_mutation_serial: int = -1
    scanner_status: str = "UNKNOWN"

    def invalidate_after_mutation(self, action: Mapping[str, object] | None = None) -> dict[str, object]:
        """Invalidate the previous scope result after one Executor mutation."""
        self.mutation_serial += 1
        self.rescan_required = True
        # Stability observations before the mutation cannot certify the new
        # page state. Require the post-mutation candidate set to stabilize
        # again from zero.
        self.stable_observations = 0
        self.last_candidate_ids = []
        event = {
            "event": "mutation_requires_rescan",
            "mutation_serial": self.mutation_serial,
            "action": dict(action or {}),
        }
        self.scan_history.append(event)
        self.scan_history = self.scan_history[-100:]
        return event

    def apply_scan(self, scan: CoverageScan) -> dict[str, object]:
        if scan.scope_id and scan.scope_id != self.scope_id:
            decision = self.decision(reason="scope_mismatch")
            decision["eligible_to_complete"] = False
            decision["scope_mismatch"] = True
            return decision
        self.generation += 1
        current = {candidate.candidate_id: candidate for candidate in scan.candidates}
        ids = sorted(current)
        if ids == self.last_candidate_ids:
            self.stable_observations += 1
        else:
            self.stable_observations = 1
        self.last_candidate_ids = ids
        self.candidates = {}
        for candidate_id, candidate in current.items():
            values = asdict(candidate)
            values["last_seen_generation"] = self.generation
            self.candidates[candidate_id] = CoverageCandidate(**values)
        self.rescan_required = False
        self.last_scan_mutation_serial = self.mutation_serial
        self.scanner_status = str(scan.scanner_status or "UNKNOWN").upper()
        self.scan_history.append({
            "event": "coverage_scan",
            "generation": self.generation,
            "candidate_ids": ids,
            "scanner_status": scan.scanner_status,
            "evidence": scan.evidence[:2000],
            "source": scan.source,
        })
        self.scan_history = self.scan_history[-100:]
        return self.decision(reason="scan_applied")

    def decision(self, reason: str = "") -> dict[str, object]:
        statuses = {candidate_id: candidate.status for candidate_id, candidate in self.candidates.items()}
        stable = self.stable_observations >= max(1, self.required_stable_scans)
        has_unknown = any(status == UNKNOWN for status in statuses.values())
        has_failed = any(status == FAIL for status in statuses.values())
        all_passed = bool(statuses) and all(status == PASS for status in statuses.values())
        if self.allow_empty and not statuses:
            all_passed = True
        eligible = (
            stable
            and all_passed
            and not has_unknown
            and not has_failed
            and self.scanner_status == "OK"
            and not self.rescan_required
            and self.last_scan_mutation_serial == self.mutation_serial
        )
        return {
            "scope_id": self.scope_id,
            "generation": self.generation,
            "candidate_count": len(statuses),
            "candidate_ids": sorted(statuses),
            "statuses": statuses,
            "candidate_set_stable": stable,
            "stable_observations": self.stable_observations,
            "all_passed": all_passed,
            "has_unknown": has_unknown,
            "has_failed": has_failed,
            "scanner_status": self.scanner_status,
            "rescan_required": self.rescan_required,
            "eligible_to_complete": eligible,
            "reason": reason,
        }

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["decision"] = self.decision(reason="serialized")
        return payload


class CoverageScanner:
    """把视觉 Auditor 的结构化报告变成通用 CoverageScan。"""

    @staticmethod
    def from_report(
        report: str,
        *,
        scope_id: str,
        default_object_types: Iterable[str] = (),
    ) -> CoverageScan:
        text = str(report or "")
        raw_candidates = _json_after_marker(text, "COVERAGE_CANDIDATES", [])
        candidates: list[CoverageCandidate] = []
        if isinstance(raw_candidates, list):
            for item in raw_candidates:
                if isinstance(item, Mapping):
                    candidate = CoverageCandidate.from_mapping(item)
                    if candidate is not None:
                        candidates.append(candidate)
        scanner_status = str(_json_after_marker(text, "COVERAGE_SCAN_STATUS", "OK") or "OK").upper()
        status_match = re.search(r"(?im)^\s*COVERAGE_SCAN_STATUS\s*[:=：]\s*(OK|UNCERTAIN)\s*$", text)
        if status_match:
            scanner_status = status_match.group(1).upper()
        evidence = str(_json_after_marker(text, "COVERAGE_EVIDENCE", "") or "")
        if not evidence:
            evidence_match = re.search(r"(?im)^\s*COVERAGE_EVIDENCE\s*[:=：]\s*(.+?)\s*$", text)
            evidence = evidence_match.group(1).strip() if evidence_match else ""
        parsed_scope = _json_after_marker(text, "COVERAGE_SCOPE_ID", scope_id)
        return CoverageScan(
            scope_id=str(parsed_scope or scope_id),
            candidates=candidates,
            scanner_status=scanner_status,
            evidence=evidence,
            source="auditor_visual_report",
        )

    @staticmethod
    def prompt(contract: Mapping[str, object] | None = None) -> str:
        contract = contract or {}
        return (
            "\n\n通用 Coverage Scanner（视觉覆盖扫描）协议：\n"
            "你必须把当前语义步骤的整个目标作用范围作为一个集合检查，而不是只检查最显眼对象。"
            "只使用当前允许看到的截图/局部图和动作前后视觉证据；不要读取 evaluator、GT、任务实现或隐藏状态。"
            "先枚举相关对象，再逐个给出状态；无法确认的对象必须标 UNKNOWN，不能默认为 PASS。"
            "每次 Executor 修改后都重新扫描整个作用范围；不能沿用上一次扫描的 PASS。"
            "报告末尾严格输出以下机器可读字段，JSON 必须合法：\n"
            "COVERAGE_SCOPE_ID=<scope id>\n"
            "COVERAGE_SCAN_STATUS=OK|UNCERTAIN\n"
            "COVERAGE_CANDIDATES=[{\"id\":\"stable semantic id\",\"type\":\"object type\",\"label\":\"optional\",\"bbox\":[x1,y1,x2,y2],\"status\":\"PASS|FAIL|UNKNOWN\",\"evidence\":\"visible evidence\",\"failure_reason\":\"optional\"}]\n"
            "COVERAGE_EVIDENCE=<brief visual evidence>\n"
            f"Manager 提供的当前覆盖合同（仅作范围约束）：{json.dumps(contract, ensure_ascii=False)}"
        )


def load_json(path: Path, default: object) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_ledger(path: Path, *, scope_id: str, contract: Mapping[str, object] | None = None) -> CoverageLedger:
    payload = load_json(path, {})
    if isinstance(payload, dict) and payload.get("scope_id") == scope_id:
        try:
            candidates = {
                str(key): CoverageCandidate(**value)
                for key, value in (payload.get("candidates") or {}).items()
                if isinstance(value, dict)
            }
            return CoverageLedger(
                scope_id=scope_id,
                object_types=list(payload.get("object_types") or []),
                completion_criteria=str(payload.get("completion_criteria") or ""),
                preserve_constraints=list(payload.get("preserve_constraints") or []),
                required_stable_scans=int(payload.get("required_stable_scans") or 2),
                allow_empty=bool(payload.get("allow_empty", False)),
                generation=int(payload.get("generation") or 0),
                stable_observations=int(payload.get("stable_observations") or 0),
                last_candidate_ids=list(payload.get("last_candidate_ids") or []),
                candidates=candidates,
                scan_history=list(payload.get("scan_history") or []),
                rescan_required=bool(payload.get("rescan_required", True)),
                mutation_serial=int(payload.get("mutation_serial") or 0),
                last_scan_mutation_serial=int(payload.get("last_scan_mutation_serial") or -1),
                scanner_status=str(payload.get("scanner_status") or "UNKNOWN"),
            )
        except (TypeError, ValueError):
            pass
    contract = contract or {}
    return CoverageLedger(
        scope_id=scope_id,
        object_types=[str(item) for item in contract.get("object_types", []) if str(item).strip()]
        if isinstance(contract.get("object_types"), list) else [],
        completion_criteria=str(contract.get("completion_criteria") or ""),
        preserve_constraints=[str(item) for item in contract.get("preserve_constraints", [])]
        if isinstance(contract.get("preserve_constraints"), list) else [],
    )


def record_report(path: Path, report: str, contract: Mapping[str, object] | None = None) -> dict[str, object]:
    """Apply one full-scope visual report and persist the host decision."""
    contract = contract or {}
    scope_id = str(contract.get("scope_id") or "current_scope")
    ledger = load_ledger(path, scope_id=scope_id, contract=contract)
    decision = ledger.apply_scan(CoverageScanner.from_report(
        report,
        scope_id=scope_id,
        default_object_types=contract.get("object_types", []) if isinstance(contract.get("object_types"), list) else [],
    ))
    save_json(path, ledger.to_dict())
    return decision


def invalidate_ledger_file(path: Path, contract: Mapping[str, object] | None = None) -> dict[str, object]:
    """Mark a persisted ledger stale after an Executor episode."""
    contract = contract or {}
    scope_id = str(contract.get("scope_id") or "current_scope")
    ledger = load_ledger(path, scope_id=scope_id, contract=contract)
    event = ledger.invalidate_after_mutation()
    save_json(path, ledger.to_dict())
    return {"event": event, **ledger.decision(reason="executor_mutation_requires_full_rescan")}
