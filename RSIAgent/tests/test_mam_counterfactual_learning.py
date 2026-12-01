import json

import pytest

from mam.counterfactual_learning import (
    CAUSAL_MODEL_FEATURE_SCHEMA, append_jsonl, candidate_causal_features,
    candidate_features, candidate_model_features, make_trial_sample, read_jsonl,
    river_ready_report, train_river_improvement_model,
    shadow_no_edit_choice,
)


def candidate(identity="c1", *, label="skill"):
    return {
        "id": identity,
        "layer": label,
        "hypothesis_status": "UNRESOLVED",
        "evidence": ["source quote"],
        "contrary_evidence": [],
        "unresolved_facts": ["one unknown"],
        "target_field": "result.status",
        "alternative_value": "new value",
        "trial_priority": {"trial_mode": "single_value_edit",
                            "fact_dependency": "none"},
        "validation_plan": {"action": "Apply one change"},
    }


def trial(*, before=.4, after=.6, applied=True, identity="t1", count=1):
    return {"trial_id": identity, "candidate_id": "c1",
            "execution_started": True, "validation_performed": applied,
            "score_before": before, "score_after_trial": after,
            "candidate_count": count}


def make(**kwargs):
    defaults = dict(task_id="T001", run_id="R1", candidate=candidate(),
        trial=trial(), checkpoint_id="sha256:checkpoint", evaluator_id="official-v2",
        evaluator_kind="official_task_evaluator", execution_mode="actor")
    defaults.update(kwargs)
    return make_trial_sample(**defaults)


def test_outcome_improvement_does_not_claim_root_cause_correctness():
    sample = make()
    assert sample["outcome"]["label"] == "improved"
    assert sample["outcome"]["score_delta"] == pytest.approx(.2)
    assert sample["attribution_assessment"] is None
    assert sample["eligible_for_outcome_model"] is True


def test_only_explicit_review_sets_attribution_assessment():
    sample = make(attribution_assessment={"label": "SUPPORTED", "source": "human_review"})
    assert sample["attribution_assessment"]["label"] == "SUPPORTED"
    assert make()["attribution_assessment"] is None
    with pytest.raises(ValueError, match="explicit label"):
        make(attribution_assessment={"label": "SUPPORTED"})


def test_candidate_features_exclude_ids_scores_and_labels():
    features = candidate_features(candidate())
    assert all(isinstance(value, (int, float)) for value in features.values())
    forbidden = ("score", "label", "outcome", "task_id", "candidate_id")
    assert not any(term in key for key in features for term in forbidden)


def test_causal_snapshot_distinguishes_opposite_single_field_interventions():
    # The old 35-feature schema cannot distinguish these two T029-style edits.
    common = candidate()
    common.update({"requirement_quote": "Mark each item according to the result",
                   "quote_provenance_verified": True})
    pass_to_fail = {**common,
                    "expected_decision_change": "Change only this marker from [p] to [f]",
                    "trial_priority": {**common["trial_priority"],
                                       "change_quote": "- [p] Service fee is correct",
                                       "intervention": "Change only this field"}}
    fail_to_pass = {**common,
                    "expected_decision_change": "Change only this marker from [f] to [p]",
                    "trial_priority": {**common["trial_priority"],
                                       "change_quote": "- [f] Cards align properly",
                                       "intervention": "Change only this field"}}
    assert candidate_features(pass_to_fail) == candidate_features(fail_to_pass)
    a, b = candidate_causal_features(pass_to_fail), candidate_causal_features(fail_to_pass)
    assert a != b
    assert a["current_result_marker=pass"] == 1
    assert a["proposed_result_marker=fail"] == 1
    assert b["current_result_marker=fail"] == 1
    assert b["proposed_result_marker=pass"] == 1
    assert make(candidate=pass_to_fail)["causal_features"] == a


def test_shadow_no_edit_is_observational_and_missing_prediction_is_unknown():
    low = [{"candidate_id": "a", "probability_improved": .48},
           {"candidate_id": "b", "probability_improved": .49}]
    assert shadow_no_edit_choice(low)["choice"] == "no_edit"
    assert shadow_no_edit_choice(low + [{"candidate_id": "c"}])["choice"] == "unknown"
    assert shadow_no_edit_choice([{"candidate_id": "c", "probability_improved": .7}])["choice"] == "c"
    with pytest.raises(ValueError, match="threshold"):
        shadow_no_edit_choice(low, threshold=1.1)


def test_combined_candidate_score_is_rejected_as_unattributable():
    with pytest.raises(ValueError, match="single-candidate"):
        make(trial=trial(count=3))


def test_unapplied_or_proxy_score_cannot_train_outcome_model():
    unapplied = make(trial=trial(applied=False))
    proxy = make(evaluator_kind="model_based_proxy")
    no_edit = make(trial={**trial(after=.4), "intervention_applied": False})
    assert unapplied["outcome"]["label"] == "unscored"
    assert proxy["eligible_for_outcome_model"] is False
    assert no_edit["outcome"]["label"] == "not_improved"
    assert no_edit["outcome"]["intervention_applied"] is False
    assert no_edit["eligible_for_outcome_model"] is False


def test_jsonl_append_is_idempotent_and_round_trips(tmp_path):
    path = tmp_path / "samples.jsonl"
    row = make()
    assert append_jsonl(path, [row]) == 1
    assert append_jsonl(path, [row]) == 0
    assert read_jsonl(path) == [row]


def test_readiness_holds_out_whole_tasks_and_requires_both_labels():
    rows = []
    for task in ("T1", "T2", "T3"):
        for j, label in enumerate(("improved", "not_improved")):
            row = make(task_id=task, run_id=f"r{j}",
                       trial=trial(after=.7 if label == "improved" else .4,
                                   identity=f"{task}-{j}"))
            row["outcome"]["label"] = label
            rows.append(row)
    report = river_ready_report(rows, holdout_tasks={"T3"}, min_examples=4,
                                min_tasks=2, min_per_class=2)
    assert report["eligible_samples"] == 4
    assert report["distinct_training_tasks"] == 2
    assert report["training_task_ids"] == ["T1", "T2"]
    assert report["ready"] is True


def test_river_training_does_not_start_when_data_is_insufficient():
    result = train_river_improvement_model([make()])
    assert result["status"] == "insufficient_data"
    assert result["model"] is None


def test_training_never_learns_from_held_out_task():
    class RecordingModel:
        def __init__(self):
            self.learned = []
        def predict_proba_one(self, features):
            return {1: .5}
        def learn_one(self, features, label):
            self.learned.append(label)
            return self

    rows = []
    for task in ("T1", "T2", "T3"):
        for j, label in enumerate(("improved", "not_improved")):
            row = make(task_id=task, run_id=f"r{j}",
                       trial=trial(after=.7 if label == "improved" else .4,
                                   identity=f"{task}-{j}"))
            row["outcome"]["label"] = label
            rows.append(row)
    model = RecordingModel()
    result = train_river_improvement_model(rows, holdout_tasks={"T3"},
        min_examples=4, min_tasks=2, min_per_class=2, model=model)
    assert result["status"] == "trained"
    assert len(model.learned) == 4
    assert len(result["held_out_predictions"]) == 2
    assert all(r["task_id"] != "T3" for r in result["prequential"])
    assert all(r["task_id"] == "T3" for r in result["held_out_predictions"])


def test_ranker_preserves_expert_order_until_model_is_supplied():
    from mam.counterfactual_learning import rank_candidate_queue
    rows = [candidate("first"), candidate("second")]
    same, audit = rank_candidate_queue(rows)
    assert same == rows and audit["ordering_changed"] is False


def test_ranker_only_reorders_and_records_predictions():
    from mam.counterfactual_learning import rank_candidate_queue
    rows = [candidate("first"), candidate("second")]
    class Model:
        def predict_proba_one(self, features):
            return {1: .9 if features["layer=skill"] else .1}
    ranked, audit = rank_candidate_queue(rows, Model())
    assert [row["id"] for row in ranked] == ["first", "second"]
    rows = [candidate("first", label="memory"), candidate("second", label="skill")]
    ranked, audit = rank_candidate_queue(rows, Model())
    assert [row["id"] for row in ranked] == ["second", "first"]
    assert audit["ordering_changed"] is True
    assert audit["predictions"][0]["model_rank"] == 1
    assert audit["no_edit_shadow"]["choice"] == "second"


def test_river_update_consumes_only_the_score_outcome_label():
    from mam.counterfactual_learning import update_river_model
    class Model:
        def __init__(self): self.rows = []
        def learn_one(self, features, label): self.rows.append((features, label))
    model = Model()
    sample = make()
    result = update_river_model(model, sample)
    assert result["updated"] is True
    assert model.rows == [(sample["features"], 1)]
    assert result["attribution_truth_updated"] is False
    sample["eligible_for_outcome_model"] = False
    assert update_river_model(model, sample)["updated"] is False
    assert len(model.rows) == 1


def test_shadow_causal_schema_uses_the_same_frozen_features_for_train_and_predict():
    from mam.counterfactual_learning import rank_candidate_queue, update_river_model
    original = candidate("causal")
    original.update({
        "requirement_quote": "Check grid alignment at narrow widths",
        "quote_provenance_verified": True,
        "expected_decision_change": "Change marker from [f] to [p]",
        "causal_contrast": {
            "current_judgment_quote": "[f] Cards are not aligned",
            "original_premise": "Overflow means misalignment",
            "opposite_premise": "Overflow can coexist with aligned columns",
            "expected_result_change": "Grid marker passes",
        },
        "trial_priority": {"trial_mode": "single_value_edit", "fact_dependency": "none",
                           "change_quote": "[f] Cards are not aligned",
                           "intervention": "Change only the grid marker"},
        "evidence": ["Columns remain aligned in the saved page"],
    })
    sample = make(candidate=original)
    expected = candidate_model_features(original, feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA)
    assert sample["causal_model_features"] == expected
    assert any(key.startswith("causal_text:requirement:") for key in expected)
    assert any(key.startswith("causal_text:opposite_premise:") for key in expected)

    class RecordingModel:
        def __init__(self): self.seen = []
        def predict_proba_one(self, features):
            self.seen.append(("predict", dict(features)))
            return {1: .6}
        def learn_one(self, features, label):
            self.seen.append(("learn", dict(features), label))

    model = RecordingModel()
    rows = [dict(sample, task_id=f"T{task}", sample_id=f"sample-{task}-{j}",
                 outcome=dict(sample["outcome"], label=label))
            for task in (1, 2) for j, label in enumerate(("improved", "not_improved"))]
    result = train_river_improvement_model(
        rows, min_examples=4, min_tasks=2, min_per_class=2,
        feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA, model=model)
    assert result["status"] == "trained"
    assert all(record[1] == expected for record in model.seen)
    rank_candidate_queue([original], model, feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA)
    update_river_model(model, sample, feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA)
    assert all(record[1] == expected for record in model.seen)


def test_shadow_schema_refuses_old_samples_without_pretrial_causal_snapshot():
    old = make()
    old.pop("causal_model_features")
    old.pop("causal_model_feature_schema")
    readiness = river_ready_report([old], min_examples=1, min_tasks=1,
                                   min_per_class=0,
                                   feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA)
    assert "feature_schema_mismatch" in readiness["reasons"]
    assert train_river_improvement_model(
        [old], min_examples=1, min_tasks=1, min_per_class=0,
        feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA)["status"] == "insufficient_data"
    incomplete = make()
    assert incomplete["causal_contrast"]["complete"] is False
    assert "feature_schema_mismatch" in river_ready_report(
        [incomplete], min_examples=1, min_tasks=1, min_per_class=0,
        feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA)["reasons"]


def test_shadow_ranker_does_not_rank_candidates_with_incomplete_causal_contrasts():
    from mam.counterfactual_learning import rank_candidate_queue

    class Model:
        def predict_proba_one(self, features):
            raise AssertionError("incomplete candidate should never be predicted")

    rows = [candidate("incomplete"), candidate("also-incomplete")]
    ranked, report = rank_candidate_queue(
        rows, Model(), feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA)
    assert ranked == rows
    assert report["enabled"] is False
    assert report["reason"] == "incomplete_pretrial_causal_contrast"
    assert report["predictions"] == []


def test_shadow_causal_text_distinguishes_candidates_with_same_old_features():
    a = candidate("a")
    b = candidate("b")
    a["requirement_quote"] = b["requirement_quote"] = "Check each saved result"
    a["causal_contrast"] = {"opposite_premise": "Change the grid alignment marker"}
    b["causal_contrast"] = {"opposite_premise": "Change the service fee marker"}
    assert candidate_features(a) == candidate_features(b)
    assert candidate_model_features(a, feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA) != \
        candidate_model_features(b, feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA)
