"""Outcome learning for host-scored, single-candidate counterfactual trials.

This module predicts whether a candidate intervention may improve the score.
It deliberately does not infer whether the candidate is a correct root cause.
Only explicit, separately reviewed attribution labels populate that field.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable


SCHEMA_VERSION = 1
OUTCOME_LABELS = {"improved", "not_improved", "unscored"}
ATTRIBUTION_LABELS = {"SUPPORTED", "REFUTED", "UNRESOLVED", "NOT_APPLICABLE"}
FEATURE_SCHEMA = "counterfactual_outcome_features_v2"
CAUSAL_MODEL_FEATURE_SCHEMA = "counterfactual_outcome_causal_features_v3"
CAUSAL_CONTRAST_SCHEMA = "attribution_causal_contrast_v1"
CAUSAL_FEATURE_SCHEMA = "attribution_causal_structural_features_v1"
_TEXT_BUCKETS = 64  # Frozen, unsigned hashing; no fitted vocabulary or task-specific terms.


def _finite_score(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite score in [0, 1]")
    return float(value)


def _count(value: Any) -> int:
    return len(value) if isinstance(value, (list, tuple, dict, set)) else 0


def _category(value: Any, default: str = "unknown") -> str:
    if not isinstance(value, str) or not value.strip():
        return default
    return re.sub(r"[^a-z0-9_.-]+", "_", value.strip().lower())[:64] or default


def candidate_features(candidate: dict[str, Any], *, execution_mode: str = "actor") -> dict[str, int | float]:
    """Extract pre-intervention features; never include IDs, scores, or outcomes."""
    priority = candidate.get("trial_priority")
    priority = priority if isinstance(priority, dict) else {}
    validation = candidate.get("validation_plan")
    validation = validation if isinstance(validation, dict) else {}
    mode = _category(priority.get("trial_mode"))
    dependency = _category(priority.get("fact_dependency"))
    if dependency == "test_outcome":
        dependency = "trial_measurement"
    status = _category(candidate.get("hypothesis_status"))
    layer = _category(candidate.get("layer") or candidate.get("selected_layer"))
    action = _category(validation.get("action"))
    # The fixed one-hot vocabulary makes saved models stable across runs.
    categories = {
        "execution_mode": ("actor", "host_direct_edit", "scripted_intervention", "unknown"),
        "trial_mode": ("single_value_edit", "inspect_existing", "reversible_inspection",
                       "isolated_execution", "unknown"),
        "fact_dependency": ("none", "trial_measurement", "existing_artifact", "source_value",
                             "unknown"),
        "hypothesis_status": ("supported", "unresolved", "refuted", "unknown"),
        "layer": ("memory", "skill", "harness", "none", "unknown"),
        "validation_action": ("apply", "edit", "check", "compare", "inspect", "unknown"),
    }
    values = {"execution_mode": _category(execution_mode),
              "trial_mode": mode, "fact_dependency": dependency,
              "hypothesis_status": status, "layer": layer,
              "validation_action": action}
    features: dict[str, int | float] = {}
    for name, vocabulary in categories.items():
        value = values[name]
        selected = value if value in vocabulary else "unknown"
        for item in vocabulary:
            features[f"{name}={item}"] = int(selected == item)
    features.update({
        "supporting_evidence_count": _count(candidate.get("evidence")),
        "contrary_evidence_count": _count(candidate.get("contrary_evidence")),
        "unresolved_fact_count": _count(candidate.get("unresolved_facts")),
        "has_explicit_alternative_value": int("alternative_value" in candidate),
        "has_target_field": int(bool(candidate.get("target_field"))),
        "has_source_basis": int(bool(candidate.get("source_basis"))),
    })
    return features


def candidate_causal_contrast(candidate: dict[str, Any]) -> dict[str, Any]:
    """Keep the pre-trial causal comparison, without inferring missing premises.

    The attribution model already writes most of this comparison. Its optional
    causal_contrast block makes the two competing premises explicit in the same
    attribution call. Legacy candidates retain known fields and mark the absent
    premise as incomplete rather than manufacturing one from the outcome.
    """
    priority = candidate.get("trial_priority")
    priority = priority if isinstance(priority, dict) else {}
    goal = priority.get("goal_impact")
    goal = goal if isinstance(goal, dict) else {}
    link = priority.get("evidence_link")
    link = link if isinstance(link, dict) else {}
    supplied = candidate.get("causal_contrast")
    supplied = supplied if isinstance(supplied, dict) else {}

    def value(item: Any) -> str:
        return item.strip() if isinstance(item, str) else ""

    origin = value(supplied.get("premise_origin"))
    if origin not in {"actor_stated", "expert_inference", "unknown"}:
        origin = "unknown"
    premise_quote = value(supplied.get("premise_quote"))
    if origin == "actor_stated" and not premise_quote:
        origin = "expert_inference"
    actual = value(supplied.get("current_judgment_quote")) or value(priority.get("change_quote"))
    original = value(supplied.get("original_premise"))
    opposite = value(supplied.get("opposite_premise"))
    requirement = value(candidate.get("requirement_quote")) or value(goal.get("requirement_quote"))
    expected = value(supplied.get("expected_result_change")) or value(
        candidate.get("expected_decision_change"))
    evidence = candidate.get("evidence")
    contrary = candidate.get("contrary_evidence")
    packet = {
        "schema": CAUSAL_CONTRAST_SCHEMA,
        "requirement_quote": requirement,
        "current_judgment_quote": actual,
        "original_premise": original,
        "premise_origin": origin,
        "premise_quote": premise_quote,
        "opposite_premise": opposite,
        "supporting_evidence": [value(x) for x in evidence if value(x)] if isinstance(evidence, list) else [],
        "contrary_evidence": [value(x) for x in contrary if value(x)] if isinstance(contrary, list) else [],
        "target_field": value(candidate.get("target_field")),
        "intervention": value(priority.get("intervention")),
        "expected_result_change": expected,
        "evidence_link": {key: value(link.get(key)) for key in (
            "kind", "requested_property", "observed_property", "criterion_quote",
            "observation_quote", "relation_reason")},
        "quote_provenance_verified": candidate.get("quote_provenance_verified") is True,
    }
    packet["complete"] = bool(requirement and actual and original and opposite
                               and packet["supporting_evidence"] and packet["intervention"]
                               and expected and packet["quote_provenance_verified"])
    return packet


def causal_contrast_text(packet: dict[str, Any]) -> str:
    """Stable pre-trial text for a separately frozen encoder; no scores or IDs."""
    if packet.get("schema") != CAUSAL_CONTRAST_SCHEMA:
        raise ValueError("unsupported causal contrast schema")
    fields = (
        ("Requirement", packet.get("requirement_quote", "")),
        ("Current judgment", packet.get("current_judgment_quote", "")),
        ("Original premise", packet.get("original_premise", "")),
        ("Opposite premise", packet.get("opposite_premise", "")),
        ("Supporting evidence", " | ".join(packet.get("supporting_evidence", []))),
        ("Contrary evidence", " | ".join(packet.get("contrary_evidence", []))),
        ("Requested property", packet.get("evidence_link", {}).get("requested_property", "")),
        ("Observed property", packet.get("evidence_link", {}).get("observed_property", "")),
        ("Intervention", packet.get("intervention", "")),
        ("Expected result change", packet.get("expected_result_change", "")),
    )
    return "\n".join(f"{name}: {content}" for name, content in fields)


def candidate_causal_features(candidate: dict[str, Any]) -> dict[str, int]:
    """Pre-trial structural causal signals; no task IDs, scores or embeddings.

    These stay separate from the existing River v2 input until a new training
    set and whole-task shadow comparison justify changing the active schema.
    """
    packet = candidate_causal_contrast(candidate)
    priority = candidate.get("trial_priority")
    priority = priority if isinstance(priority, dict) else {}
    goal = priority.get("goal_impact")
    goal = goal if isinstance(goal, dict) else {}

    def onehot(name: str, selected: str, values: tuple[str, ...]) -> dict[str, int]:
        selected = selected if selected in values else "unknown"
        return {f"{name}={value}": int(value == selected) for value in values}

    # Only a literal result marker from the quoted current artifact counts as
    # a before value. An alternative must be explicitly recorded in the plan.
    before_match = re.search(r"\[([pf ])\]", str(priority.get("change_quote", "")))
    before = {"p": "pass", "f": "fail", " ": "blank"}.get(
        before_match.group(1), "unknown") if before_match else "unknown"
    after = "unknown"
    alternative = candidate.get("alternative_value")
    if alternative in ("p", "f", " "):
        after = {"p": "pass", "f": "fail", " ": "blank"}[alternative]
    else:
        statement = str(candidate.get("expected_decision_change", ""))
        # Require an explicit 'to [x]' or 'with [x]' replacement; do not infer
        # the desired result from an unstructured mention of another marker.
        match = re.search(r"\b(?:to|with)\s+\[([pf ])\]", statement, re.I)
        if match:
            after = {"p": "pass", "f": "fail", " ": "blank"}[match.group(1)]
    features = {}
    features.update(onehot("current_result_marker", before,
                           ("pass", "fail", "blank", "unknown")))
    features.update(onehot("proposed_result_marker", after,
                           ("pass", "fail", "blank", "unknown")))
    features.update(onehot("premise_origin", packet["premise_origin"],
                           ("actor_stated", "expert_inference", "unknown")))
    features.update(onehot("evidence_link_kind", packet["evidence_link"]["kind"],
                           ("direct_property", "indirect_proxy", "missing_necessary_fact", "unknown")))
    features.update(onehot("evidence_basis", _category(priority.get("evidence_basis")),
                           ("observed_conflict", "observed_tradeoff", "interpretation_only",
                            "missing_fact_only", "audit_only", "unknown")))
    features.update(onehot("goal_kind", _category(goal.get("kind")),
                           ("required_result", "explicit_presentation",
                            "incidental_presentation", "unclear", "unknown")))
    features.update(onehot("intervention_scope", _category(candidate.get("intervention_scope")),
                           ("whole_field", "partial_field", "unknown")))
    features.update({
        "causal_contrast_complete": int(packet["complete"]),
        "has_requirement_quote": int(bool(packet["requirement_quote"])),
        "has_current_judgment_quote": int(bool(packet["current_judgment_quote"])),
        "has_original_premise": int(bool(packet["original_premise"])),
        "has_opposite_premise": int(bool(packet["opposite_premise"])),
        "has_intervention": int(bool(packet["intervention"])),
        "has_expected_result_change": int(bool(packet["expected_result_change"])),
        "has_observed_property_link": int(bool(packet["evidence_link"]["observed_property"])),
        "has_contrary_evidence": int(bool(packet["contrary_evidence"])),
    })
    return features


def _causal_text_features(packet: dict[str, Any]) -> dict[str, int]:
    """Encode each pre-trial causal role with a stable, fixed-size token hash.

    This is a small lexical representation, not a semantic embedding. It lets
    River receive the actual requirement/premises/intervention/evidence while
    keeping the feature space stable across training and prediction.
    """
    roles = {
        "requirement": packet["requirement_quote"],
        "judgment": packet["current_judgment_quote"],
        "original_premise": packet["original_premise"],
        "opposite_premise": packet["opposite_premise"],
        "intervention": packet["intervention"],
        "expected_change": packet["expected_result_change"],
        "evidence": " ".join(packet["supporting_evidence"]),
        "contrary": " ".join(packet["contrary_evidence"]),
    }
    features: dict[str, int] = {}
    for role, content in roles.items():
        tokens = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", content.lower())
        tokens += [a + b for a, b in zip(tokens, tokens[1:])
                   if "\u3400" <= a[:1] <= "\u9fff" and "\u3400" <= b[:1] <= "\u9fff"]
        for token in set(tokens):
            bucket = int.from_bytes(hashlib.sha256(
                f"{role}\0{token}".encode("utf-8")).digest()[:4], "big") % _TEXT_BUCKETS
            features[f"causal_text:{role}:{bucket}"] = 1
    return features


def candidate_model_features(candidate: dict[str, Any], *, execution_mode: str = "actor",
                             feature_schema: str = FEATURE_SCHEMA) -> dict[str, int | float]:
    """One frozen extractor for both trial snapshots and future predictions."""
    base = candidate_features(candidate, execution_mode=execution_mode)
    if feature_schema == FEATURE_SCHEMA:
        return base
    if feature_schema != CAUSAL_MODEL_FEATURE_SCHEMA:
        raise ValueError(f"unsupported feature schema: {feature_schema}")
    contrast = candidate_causal_contrast(candidate)
    base.update({f"causal:{key}": value for key, value in
                 candidate_causal_features(candidate).items()})
    base.update(_causal_text_features(contrast))
    return base


def _sample_model_features(sample: dict[str, Any], feature_schema: str) -> dict[str, int | float]:
    if feature_schema == FEATURE_SCHEMA:
        if sample.get("feature_schema") == FEATURE_SCHEMA and isinstance(sample.get("features"), dict):
            return sample["features"]
    elif feature_schema == CAUSAL_MODEL_FEATURE_SCHEMA:
        if (sample.get("causal_model_feature_schema") == CAUSAL_MODEL_FEATURE_SCHEMA
                and isinstance(sample.get("causal_model_features"), dict)
                and sample["causal_model_features"]
                and isinstance(sample.get("causal_contrast"), dict)
                and sample["causal_contrast"].get("complete") is True):
            return sample["causal_model_features"]
    else:
        raise ValueError(f"unsupported feature schema: {feature_schema}")
    raise ValueError("sample lacks the requested frozen pre-trial feature schema")


def shadow_no_edit_choice(predictions: Iterable[dict[str, Any]], *, threshold: float = 0.5) -> dict[str, Any]:
    """Compare a predicted best edit with an unchanged state; never execute it.

    The threshold is a declared experiment setting, not a calibrated decision
    policy. A missing probability is unknown, not evidence of no benefit.
    """
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    rows = list(predictions)
    if not rows:
        return {"choice": "no_edit", "reason": "no_candidates", "threshold": float(threshold)}
    if any(type(row.get("probability_improved")) not in (int, float)
           or not math.isfinite(row["probability_improved"])
           or not 0 <= row["probability_improved"] <= 1 for row in rows):
        return {"choice": "unknown", "reason": "missing_or_invalid_prediction",
                "threshold": float(threshold)}
    best = max(enumerate(rows), key=lambda pair: (pair[1]["probability_improved"], -pair[0]))[1]
    probability = float(best["probability_improved"])
    return {"choice": best.get("candidate_id") if probability > threshold else "no_edit",
            "reason": "above_threshold" if probability > threshold else "no_candidate_above_threshold",
            "probability_improved": probability, "threshold": float(threshold)}


def _sample_id(task_id: str, run_id: str, candidate_id: str,
               trial_id: str, checkpoint_id: str) -> str:
    raw = "\0".join((task_id, run_id, candidate_id, trial_id, checkpoint_id))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_trial_sample(*, task_id: str, run_id: str, candidate: dict[str, Any],
                      trial: dict[str, Any], checkpoint_id: str,
                      evaluator_id: str, evaluator_kind: str,
                      execution_mode: str,
                      attribution_assessment: dict[str, Any] | None = None,
                      improvement_epsilon: float = 0.0) -> dict[str, Any]:
    """Build one auditable sample from a single candidate's actual trial.

    A combined/multi-candidate score cannot be assigned to each candidate and
    is rejected. An unscored or unapplied candidate is retained as unscored but
    cannot train the outcome model.
    """
    if not all(isinstance(x, str) and x.strip() for x in
               (task_id, run_id, checkpoint_id, evaluator_id, evaluator_kind, execution_mode)):
        raise ValueError("task/run/checkpoint/evaluator/execution provenance is required")
    if evaluator_kind not in {"official_task_evaluator", "model_based_proxy", "unknown"}:
        raise ValueError("unsupported evaluator_kind")
    if execution_mode not in {"actor", "host_direct_edit", "scripted_intervention"}:
        raise ValueError("unsupported execution_mode")
    candidate_id = candidate.get("id")
    trial_id = trial.get("trial_id")
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate must have a stable id")
    if not isinstance(trial_id, str) or not trial_id.strip():
        raise ValueError("trial must have a stable trial_id")
    candidate_count = trial.get("candidate_count", 1)
    if candidate_count != 1:
        raise ValueError("Only separately tested single-candidate outcomes are attributable")

    applied = trial.get("validation_performed") is True
    # A completed inspection with no intervention is a useful no-edit control,
    # but must not become a negative example for attempted repairs.
    intervention_applied = trial.get("intervention_applied") is not False
    before = trial.get("score_before")
    after = trial.get("score_after_trial")
    scored = applied and before is not None and after is not None
    if scored:
        before = _finite_score(before, "score_before")
        after = _finite_score(after, "score_after_trial")
        delta = after - before
        if type(improvement_epsilon) not in (int, float) or improvement_epsilon < 0:
            raise ValueError("improvement_epsilon must be a non-negative number")
        outcome_label = "improved" if delta > improvement_epsilon else "not_improved"
    else:
        delta, outcome_label = None, "unscored"

    assessment = None
    if attribution_assessment is not None:
        label = attribution_assessment.get("label")
        source = attribution_assessment.get("source")
        if label not in ATTRIBUTION_LABELS or not isinstance(source, str) or not source.strip():
            raise ValueError("attribution assessment requires an explicit label and review source")
        assessment = {"label": label, "source": source,
                      "note": attribution_assessment.get("note")}

    timestamp = trial.get("completed_at")
    if not isinstance(timestamp, str) or not timestamp.strip():
        timestamp = datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": _sample_id(task_id, run_id, candidate_id, trial_id, checkpoint_id),
        "task_id": task_id,
        "run_id": run_id,
        "candidate_id": candidate_id,
        "trial_id": trial_id,
        "checkpoint_id": checkpoint_id,
        "timestamp": timestamp,
        "feature_schema": FEATURE_SCHEMA,
        "features": candidate_features(candidate, execution_mode=execution_mode),
        "causal_model_feature_schema": CAUSAL_MODEL_FEATURE_SCHEMA,
        "causal_model_features": candidate_model_features(
            candidate, execution_mode=execution_mode,
            feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA),
        "causal_contrast": candidate_causal_contrast(candidate),
        "causal_feature_schema": CAUSAL_FEATURE_SCHEMA,
        "causal_features": candidate_causal_features(candidate),
        "outcome": {
            "label": outcome_label,
            "score_before": before,
            "score_after": after,
            "score_delta": delta,
            "applied": applied,
            "intervention_applied": intervention_applied,
            "evaluator_id": evaluator_id,
            "evaluator_kind": evaluator_kind,
            "execution_mode": execution_mode,
        },
        # This is intentionally not derived from score_delta.
        "attribution_assessment": assessment,
        "eligible_for_outcome_model": bool(scored and intervention_applied
                                           and evaluator_kind == "official_task_evaluator"),
    }


def append_jsonl(path: str | Path, samples: Iterable[dict[str, Any]]) -> int:
    """Append samples idempotently by sample_id; return the number added."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.add(json.loads(line)["sample_id"])
    added = 0
    with path.open("a", encoding="utf-8") as stream:
        for sample in samples:
            identity = sample.get("sample_id")
            if not isinstance(identity, str) or not identity:
                raise ValueError("sample_id is required")
            if identity in existing:
                continue
            stream.write(json.dumps(sample, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False) + "\n")
            existing.add(identity)
            added += 1
    return added


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSONL at line {line_number}: {error}") from error
        if row.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version at line {line_number}")
        rows.append(row)
    return rows


def river_ready_report(samples: Iterable[dict[str, Any]], *, holdout_tasks=(),
                       min_examples: int = 12, min_tasks: int = 5,
                       min_per_class: int = 2,
                       feature_schema: str = FEATURE_SCHEMA) -> dict[str, Any]:
    """Check whether outcome learning is defensible before importing River."""
    holdout = set(holdout_tasks)
    eligible = [s for s in samples if s.get("eligible_for_outcome_model")
                and s.get("task_id") not in holdout
                and s.get("outcome", {}).get("label") in {"improved", "not_improved"}]
    counts = {label: sum(s["outcome"]["label"] == label for s in eligible)
              for label in ("improved", "not_improved")}
    task_count = len({s.get("task_id") for s in eligible})
    reasons = []
    if feature_schema not in {FEATURE_SCHEMA, CAUSAL_MODEL_FEATURE_SCHEMA}:
        raise ValueError(f"unsupported feature schema: {feature_schema}")
    if feature_schema == CAUSAL_MODEL_FEATURE_SCHEMA and any(
            not isinstance(s.get("causal_contrast"), dict)
            or s["causal_contrast"].get("complete") is not True for s in eligible):
        reasons.append("incomplete_pretrial_causal_contrast")
    if any(not _has_sample_model_features(s, feature_schema) for s in eligible):
        reasons.append("feature_schema_mismatch")
    if len(eligible) < min_examples:
        reasons.append("too_few_independent_trials")
    if task_count < min_tasks:
        reasons.append("too_few_distinct_training_tasks")
    if any(count < min_per_class for count in counts.values()):
        reasons.append("insufficient_outcome_class_balance")
    return {"ready": not reasons, "eligible_samples": len(eligible),
            "distinct_training_tasks": task_count,
            "training_task_ids": sorted({s.get("task_id") for s in eligible}),
            "outcome_counts": counts,
            "held_out_tasks": sorted(holdout), "reasons": reasons,
            "feature_schema": feature_schema,
            "attribution_truth_training_enabled": False}


def make_river_improvement_model():
    """Create the optional River binary model; stays out of core imports."""
    try:
        from river import linear_model, preprocessing
    except ImportError as error:
        raise RuntimeError(
            "River is optional; install requirements-counterfactual.txt to train") from error
    return preprocessing.StandardScaler() | linear_model.LogisticRegression()


def _has_sample_model_features(sample: dict[str, Any], feature_schema: str) -> bool:
    try:
        _sample_model_features(sample, feature_schema)
        return True
    except ValueError:
        return False


def train_river_improvement_model(samples: Iterable[dict[str, Any]], *, holdout_tasks=(),
                                  min_examples: int = 12, min_tasks: int = 5,
                                  min_per_class: int = 2, model=None,
                                  feature_schema: str = FEATURE_SCHEMA) -> dict[str, Any]:
    """Train only on official, applied, single-candidate outcomes.

    Predictions are recorded before each training update (prequential). Held-out
    tasks are never learned from. This predicts score improvement only; it does
    not train or certify causal/root-cause correctness.
    """
    rows = list(samples)
    report = river_ready_report(rows, holdout_tasks=holdout_tasks,
                                min_examples=min_examples, min_tasks=min_tasks,
                                min_per_class=min_per_class,
                                feature_schema=feature_schema)
    if not report["ready"]:
        return {"status": "insufficient_data", "readiness": report,
                "model": None, "prequential": [], "held_out_predictions": []}
    holdout = set(holdout_tasks)
    train_rows = [s for s in rows if s.get("eligible_for_outcome_model")
                  and s.get("task_id") not in holdout
                  and s.get("outcome", {}).get("label") in {"improved", "not_improved"}]
    train_rows.sort(key=lambda s: (s.get("timestamp", ""), s["sample_id"]))
    model = model or make_river_improvement_model()
    prequential = []
    for sample in train_rows:
        label = sample["outcome"]["label"]
        features = _sample_model_features(sample, feature_schema)
        probabilities = model.predict_proba_one(features)
        prequential.append({"sample_id": sample["sample_id"], "task_id": sample["task_id"],
                            "predicted_before_update": probabilities.get(1),
                            "label": label})
        model.learn_one(features, int(label == "improved"))
    held_out_predictions = []
    for sample in rows:
        if sample.get("task_id") not in holdout or not sample.get("eligible_for_outcome_model"):
            continue
        label = sample.get("outcome", {}).get("label")
        if label not in {"improved", "not_improved"}:
            continue
        probabilities = model.predict_proba_one(_sample_model_features(sample, feature_schema))
        held_out_predictions.append({"sample_id": sample["sample_id"],
                                     "task_id": sample["task_id"],
                                     "probability_improved": probabilities.get(1),
                                     "label": label})
    return {"status": "trained", "readiness": report, "model": model,
            "prequential": prequential,
            "held_out_predictions": held_out_predictions,
            "trained_task_ids": sorted({s["task_id"] for s in train_rows}),
            "holdout_task_ids": sorted(holdout),
            "feature_schema": feature_schema,
            "target": "official_score_improvement_after_one_applied_candidate",
            "does_not_claim": "root_cause_correctness"}


def rank_candidate_queue(candidates: Iterable[dict[str, Any]], model=None, *,
                         execution_mode: str = "actor",
                         feature_schema: str = FEATURE_SCHEMA) -> tuple[list[dict], dict]:
    """Rank by predicted score benefit when a trained model is explicitly supplied.

    With no model (the production default until held-out validation passes),
    preserve the four-expert ordering exactly. Candidate contents are copied,
    not rewritten. Ties preserve the existing ordering.
    """
    rows = list(candidates)
    if model is None:
        return rows, {"enabled": False, "reason": "no_validated_ranker",
                      "ordering_changed": False, "predictions": []}
    if feature_schema == CAUSAL_MODEL_FEATURE_SCHEMA and any(
            not candidate_causal_contrast(candidate)["complete"] for candidate in rows):
        return rows, {"enabled": False,
                      "reason": "incomplete_pretrial_causal_contrast",
                      "ordering_changed": False, "predictions": []}
    scored = []
    for index, candidate in enumerate(rows):
        probabilities = model.predict_proba_one(
            candidate_model_features(candidate, execution_mode=execution_mode,
                                     feature_schema=feature_schema))
        probability = probabilities.get(1)
        # Also permit a tiny test/dry-run predictor that uses readable labels.
        if probability is None:
            probability = probabilities.get("improved")
        if type(probability) not in (float, int) or not math.isfinite(probability):
            return rows, {"enabled": False, "reason": "ranker_probability_unavailable",
                          "ordering_changed": False, "predictions": []}
        scored.append((float(probability), index, candidate))
    ranked = [candidate for _, _, candidate in sorted(scored, key=lambda row: (-row[0], row[1]))]
    return ranked, {
        "enabled": True,
        "feature_schema": feature_schema,
        "target": "score_improvement_probability",
        "ordering_changed": [row.get("id") for row in ranked] != [row.get("id") for row in rows],
        # Observation only: the existing candidate order and execution gate
        # remain in control. The threshold has not been calibrated.
        "no_edit_shadow": shadow_no_edit_choice(
            [{"candidate_id": candidate.get("id"),
              "probability_improved": probability}
             for probability, _, candidate in scored]),
        "predictions": [{"candidate_id": candidate.get("id"),
                         "probability_improved": probability,
                         "original_rank": index + 1,
                         "model_rank": rank + 1}
                        for rank, (probability, index, candidate)
                        in enumerate(sorted(scored, key=lambda row: (-row[0], row[1])))]
    }


def update_river_model(model, sample: dict[str, Any], *,
                       feature_schema: str = FEATURE_SCHEMA) -> dict[str, Any]:
    """Apply one newly observed outcome label to an already-approved River model."""
    if not sample.get("eligible_for_outcome_model"):
        return {"updated": False, "reason": "sample_not_eligible"}
    outcome = sample.get("outcome", {})
    label = outcome.get("label")
    if label not in {"improved", "not_improved"}:
        return {"updated": False, "reason": "missing_outcome_label"}
    model.learn_one(_sample_model_features(sample, feature_schema), int(label == "improved"))
    return {"updated": True, "sample_id": sample["sample_id"],
            "target": "score_improvement_only",
            "feature_schema": feature_schema,
            "attribution_truth_updated": False}
