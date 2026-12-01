#!/usr/bin/env python3
"""Task-agnostic, model-free Progress Gate prototype.

The gate is deliberately an outer-layer signal detector.  It does not choose
GUI coordinates, edit the workbook, or replace a recovery policy.  It labels
the current trajectory state as OBSERVE, EXECUTE, or RECOVER using generic
signals available in an agent trace:

* coverage of goal/constraints/facts/target state;
* an explicit next-action plan and whether it remains unexecuted;
* textual novelty in recent observations;
* robust low-resolution visual change (when screenshots are available);
* tool failures and attempted actions without environmental progress.

The screenshot detector intentionally ignores tiny pixel changes.  It is a
lightweight heuristic, not a vision-language model; the interface exposes the
individual visual and semantic signals so a later implementation can replace
it without changing the gate policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


OBSERVE = "OBSERVE"
EXECUTE = "EXECUTE"
RECOVER = "RECOVER"

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_'-]{1,}", re.I)


@dataclass(frozen=True)
class VisualComparison:
    changed: bool | None
    score: float | None
    exact_match: bool | None
    method: str


@dataclass
class GateDecision:
    step: int
    state: str
    reason: str
    info_sufficient: bool
    coverage_categories: list[str]
    has_next_action: bool
    plan_pending: bool
    new_information: bool
    environment_changed: bool | None
    visual_score: float | None
    attempted_execution: bool
    recent_no_progress: int
    recent_observations: int
    recent_writes: int
    tool_error: bool


@dataclass
class GateConfig:
    window: int = 8
    min_coverage_categories: int = 3
    min_observation_records: int = 6
    low_gain_threshold: float = 0.18
    visual_change_threshold: float = 0.018
    semantic_transition_threshold: float = 0.35
    no_progress_for_recovery: int = 2


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _action_type(action: str) -> str:
    match = re.search(r"action=['\"]([^'\"]+)", action or "")
    return match.group(1).lower() if match else "unknown"


def is_write_action(action: str) -> bool:
    """Return true only for an actually issued mutating GUI command."""

    kind = _action_type(action)
    if kind in {"type", "write", "paste"}:
        return True
    if kind != "keypress":
        return False
    return bool(re.search(r"(delete|backspace|return|enter|ctrl\+s|cmd\+s)", action, re.I))


def is_observation(row: dict[str, Any]) -> bool:
    kind = _action_type(_text(row.get("action")))
    if kind in {"wait", "scroll", "screenshot", "read_image"}:
        return True
    # Generic observation language.  It is only used as a supporting signal;
    # an actual tool action is authoritative for execution classification.
    response = _text(row.get("response")).lower()
    return not is_write_action(_text(row.get("action"))) and bool(
        re.search(r"\b(look|inspect|check|read|review|explore|observe|verify|zoom|see|show)\b", response)
    )


def has_tool_error(row: dict[str, Any]) -> bool:
    text = (_text(row.get("info")) + " " + _text(row.get("response"))).lower()
    return bool(re.search(
        r"(server error|http\s*5\d\d|execution failed|tool error|not responding|unresponsive|timeout|timed out|connection reset)",
        text,
    ))


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _novelty(current: str, previous: Iterable[str]) -> float:
    current_tokens = _tokens(current)
    if not current_tokens:
        return 0.0
    best_overlap = 0.0
    for old in previous:
        old_tokens = _tokens(old)
        if not old_tokens:
            continue
        best_overlap = max(best_overlap, len(current_tokens & old_tokens) / len(current_tokens | old_tokens))
    return 1.0 - best_overlap


def _coverage(history: list[dict[str, Any]]) -> tuple[set[str], bool, bool]:
    """Extract generic task coverage, next-action, and pending-plan signals."""

    texts = [_text(row.get("response")) for row in history]
    full = " ".join(texts).lower()
    categories: set[str] = set()
    category_records: dict[str, int] = {}
    patterns = {
        "goal": r"\b(goal|task|objective|need to|must|should|required|required to|complete|finish)\b",
        "constraints": r"\b(rule|constraint|requirement|only|except|format|condition|according to|should remain)\b",
        "facts": r"\b(fact|value|data|amount|target|currently|contains|means|because|according|confirmed|found)\b",
        "target_state": r"\b(cell|row|column|sheet|table|field|window|dialog|file|document|browser|app|formula|workbook|page)\b",
    }
    for category, pattern in patterns.items():
        count = sum(bool(re.search(pattern, text, re.I)) for text in texts)
        if count >= 2:
            categories.add(category)
            category_records[category] = count

    # Navigation-only intentions (open, close, click, zoom) are not enough:
    # the gate should wait for a plan that can change task state.
    plan_pattern = r"\b(i will|i'll|i am going to|i'm going to|i plan to|i need to)\b.{0,120}\b(type|enter|select|update|edit|modify|change|fill|save|write|set|paste|split|rebuild|replace)\b"
    has_next_action = bool(re.search(plan_pattern, full, re.I))

    plan_records = [
        i for i, text in enumerate(texts)
        if re.search(plan_pattern, text, re.I)
    ]
    last_plan = max(plan_records, default=-1)
    has_execution_after_plan = last_plan >= 0 and any(
        is_write_action(_text(row.get("action"))) for row in history[last_plan + 1:]
    )
    plan_pending = has_next_action and not has_execution_after_plan
    # The support map is kept as an internal quality check.  Returning only
    # the set keeps the public decision surface small and task-independent.
    return categories, has_next_action, plan_pending


@lru_cache(maxsize=4096)
def _image_signature_cached(path_name: str, mtime_ns: int, size: int) -> tuple[bytes, bytes] | None:
    try:
        from PIL import Image, ImageFilter, ImageOps  # type: ignore
    except ImportError:
        return None
    try:
        path = Path(path_name)
        raw = path.read_bytes()
        image = Image.open(path).convert("L")
        # Blur and downsample so cursor/anti-aliasing noise has little impact.
        image = ImageOps.autocontrast(image).filter(ImageFilter.GaussianBlur(1.2))
        image = image.resize((64, 36))
        pixels = bytes(int(value) for value in image.getdata())
        return raw, pixels
    except Exception:
        return None


def _image_signature(path: Path) -> tuple[bytes, bytes] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return _image_signature_cached(str(path), stat.st_mtime_ns, stat.st_size)


def compare_screenshots(previous: Path | None, current: Path | None, threshold: float = 0.018) -> VisualComparison:
    """Compare screenshots robustly; exact hashes are retained only as a fast path."""

    if previous is None or current is None or not previous.is_file() or not current.is_file():
        return VisualComparison(None, None, None, "unavailable")
    previous_sig = _image_signature(previous)
    current_sig = _image_signature(current)
    if previous_sig is None or current_sig is None:
        same = hashlib.sha256(previous.read_bytes()).digest() == hashlib.sha256(current.read_bytes()).digest()
        return VisualComparison(not same, None, same, "sha256-fallback")
    previous_raw, previous_pixels = previous_sig
    current_raw, current_pixels = current_sig
    if previous_raw == current_raw:
        return VisualComparison(False, 0.0, True, "blurred-downsample")
    score = sum(abs(a - b) for a, b in zip(previous_pixels, current_pixels)) / (255.0 * len(previous_pixels))
    return VisualComparison(score >= threshold, score, False, "blurred-downsample")


def _row_screenshot(row: dict[str, Any], traj_dir: Path) -> Path | None:
    name = row.get("screenshot_file")
    path = traj_dir / name if name else None
    return path if path and path.is_file() else None


def _recent_metrics(rows: list[dict[str, Any]], traj_dir: Path, config: GateConfig) -> dict[str, Any]:
    previous_responses: list[str] = []
    comparisons: list[VisualComparison] = []
    observations = 0
    writes = 0
    tool_errors = 0
    no_progress = 0
    visual_scores: list[float] = []
    for index, row in enumerate(rows):
        response = _text(row.get("response"))
        semantic_gain = _novelty(response, previous_responses[-4:]) if response else 0.0
        if is_observation(row):
            observations += 1
            previous_responses.append(response)
        if is_write_action(_text(row.get("action"))):
            writes += 1
        if has_tool_error(row):
            tool_errors += 1
        if index > 0:
            comparison = compare_screenshots(
                _row_screenshot(rows[index - 1], traj_dir),
                _row_screenshot(row, traj_dir),
                config.visual_change_threshold,
            )
            comparisons.append(comparison)
            if comparison.score is not None:
                visual_scores.append(comparison.score)
            visual_changed = comparison.changed is True
            # No visual change plus low textual novelty is the generic
            # no-progress signal.  It is deliberately tolerant of a cursor
            # or minor rendering change.
            if not visual_changed and semantic_gain < config.semantic_transition_threshold:
                no_progress += 1
            else:
                no_progress = 0
    latest = comparisons[-1] if comparisons else VisualComparison(None, None, None, "unavailable")
    return {
        "observations": observations,
        "writes": writes,
        "tool_errors": tool_errors,
        "no_progress": no_progress,
        "latest_comparison": latest,
        "visual_scores": visual_scores,
    }


class ProgressGateV1:
    """Stateful adapter for online Harness integration."""

    def __init__(self, traj_dir: str | Path | None = None, config: GateConfig | None = None):
        self.traj_dir = Path(traj_dir or ".")
        self.config = config or GateConfig()
        self.history: list[dict[str, Any]] = []

    def update(self, row: dict[str, Any]) -> GateDecision:
        self.history.append(row)
        recent = self.history[-self.config.window:]
        metrics = _recent_metrics(recent, self.traj_dir, self.config)
        categories, has_next_action, plan_pending = _coverage(self.history)
        sufficient = len(categories) >= self.config.min_coverage_categories and len(self.history) >= self.config.min_observation_records
        attempted = is_write_action(_text(row.get("action")))
        error = has_tool_error(row)
        latest: VisualComparison = metrics["latest_comparison"]
        low_gain = metrics["no_progress"] >= 2
        recent_observations = metrics["observations"]
        recent_writes = metrics["writes"]

        if error or (attempted and low_gain):
            state, reason = RECOVER, "tool error or an attempted mutation without environmental progress"
        elif sufficient and plan_pending and recent_writes == 0 and (
            low_gain or recent_observations >= self.config.min_observation_records
        ):
            state, reason = EXECUTE, "generic task information is covered; a concrete plan remains unexecuted"
        else:
            state, reason = OBSERVE, "continue gathering state or wait for a concrete executable plan"

        return GateDecision(
            step=int(row.get("step_num", len(self.history))), state=state, reason=reason,
            info_sufficient=sufficient, coverage_categories=sorted(categories),
            has_next_action=has_next_action, plan_pending=plan_pending,
            new_information=not low_gain,
            environment_changed=latest.changed, visual_score=latest.score,
            attempted_execution=attempted, recent_no_progress=metrics["no_progress"],
            recent_observations=recent_observations, recent_writes=recent_writes,
            tool_error=error,
        )


def analyze_rows(rows: list[dict[str, Any]], traj_dir: Path, config: GateConfig | None = None) -> list[GateDecision]:
    gate = ProgressGateV1(traj_dir, config)
    return [gate.update(row) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traj", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=8)
    args = parser.parse_args()
    config = GateConfig(window=args.window)
    rows = [json.loads(line) for line in args.traj.read_text(encoding="utf-8").splitlines() if line.strip()]
    decisions = analyze_rows(rows, args.traj.parent, config)
    payload = {
        "version": "progress-gate-v1",
        "trajectory": str(args.traj),
        "config": asdict(config),
        "records": len(rows),
        "decisions": [asdict(decision) for decision in decisions],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    first: dict[str, int] = {}
    for decision in decisions:
        first.setdefault(decision.state, decision.step)
    print(json.dumps({"version": "progress-gate-v1", "records": len(rows), "first_state_steps": first}, ensure_ascii=False))


if __name__ == "__main__":
    main()
