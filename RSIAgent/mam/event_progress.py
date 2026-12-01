"""Deterministic execution facts with separate, bounded semantic associations."""

import json

from mam.progress import ProgressLedger, digest, program_identity
from mam.store import atomic_json
from mam.repair_evidence import exit_code, repair_candidate, recorded_change, verifier_effect_confirmed, problem_key, linked_problem_key


SEMANTIC_PROMPT = """Associate the CURRENT original Verifier report with user goals.
Return {"annotations":[{"goal_id":"G1", "instruction_quote":"exact goal quote",
"status":"satisfied|unsatisfied|unknown", "category":"task|environment",
"report_quote":"short literal CURRENT findings quote", "repair_review":{
"action_indices":[0], "is_repair":true, "method":"repair mechanism",
"inspection_fresh":true, "distinct_from_previous":true,
"reason":"why these actions repair this goal and differ substantively"}}]}.
Give at most one annotation per goal. Use only supplied original reports/actions.
Code has ALREADY recorded the action IDs, execution result, order and verdict.
Do not recreate IDs, timestamps, action histories, or outcome quotes.
repair_review is semantic association, NOT evidence creation. action_indices select
existing actions in current_attempt.actions; do not include observation-only probes,
comments, labels, metadata claims, or cosmetic rewrites as repairs. A nonzero exit
may follow a real edit and a later failed probe. Preserve execution_status; associate
that edit only with captured artifact_changes or effect_report_quotes, a list of
{"action_index":0,"quote":"literal CURRENT Verifier observation of the edited target"}.
The observation must establish the resulting target, not just file existence or
an Actor's success assertion. Infrastructure failures remain ineligible.
If a goal was already unsatisfied, examine the recorded intervening actions and say
whether they attempted to repair it. If uncertain, omit repair_review or use false;
the fact record remains pending. Method diversity alone is insufficient: the CURRENT
Verifier must have inspected the result after those actions. inspection_fresh=false
for reused/stale results or explicit byte-identical deliverables without a new repair.
distinct_from_previous compares the selected actions to the prior counted repair.
Only wrong can confirm failure; unverified is unknown and requests observation.
Never use official scores, future events or invented requirements."""
SEMANTIC_PROMPT += """
Each repair_review needs problem_binding:{target_quote:string,property_quote:string}.
Use short literal CURRENT findings spans identifying the inspected object and failed
property. If those spans also occur in the preceding original WRONG report, reuse
them. If that report describes the same object/property with different wording,
also give previous_problem_binding:{target_quote,property_quote} with literal spans
from that preceding report, same_problem_as_previous:true and
problem_comparison_reason explaining how BOTH objects and properties correspond.
Match the prior accepted repair's observed_problem_key when it is the same defect.
These fields establish a semantic association, not new observations. If the earlier
defect was fixed and the current report identifies another defect, use is_repair:false
for that earlier defect; never connect different fields or files through a broad goal.
Different objects or properties must not combine just because their goal_id or
issue_id matches. File changes alone are not effective goal repairs.
"""


class EventProgressLedger(ProgressLedger):
    association_field = 'repair_review'
    def __init__(self, instruction, config, root=None):
        super().__init__(instruction, config, root)
        self.attempts = []
        self.interval = []
        self.current_attempt = None
        self.raw_wrong_count = 0
        self.counted_verifications = set()
        for goal in self.goals.values():
            goal.update(
                failed_repairs=0,
                unverified_attempts=[],
                evidence_status="unmapped",
                failure_history=[],
            )

    def observe(self, event):
        ref = super().observe(event)
        row = self.events[ref]
        row["sequence"] = self.sequence
        row["timestamp"] = event.get("timestamp")  # Never invent historical wall time.
        if row["kind"] == "program":
            code = exit_code(event)
            row["exit_code"] = code
            row["execution_status"] = (
                "infrastructure_error"
                if row.get("infra_fail")
                else (
                    "failed"
                    if code is not None and code != 0
                    else "completed" if code == 0 else "unknown"
                )
            )
            row['artifact_effect_recorded'] = recorded_change(row)
            self.interval.append(ref)
        if row["kind"] == "verification":
            actions = [
                dict(
                    index=i,
                    action_event_id=key,
                    execution_status=self.events[key]["execution_status"],
                    exit_code=self.events[key]["exit_code"],
                    artifact_effect_recorded=self.events[key].get('artifact_effect_recorded', False),
                )
                for i, key in enumerate(self.interval)
            ]
            self.current_attempt = dict(
                attempt_id=f"A{len(self.attempts)+1}",
                previous_verifier_id=(
                    self.reports[-2]["ref"] if len(self.reports) > 1 else None
                ),
                verifier_event_id=ref,
                verdict=row["verdict"],
                iters=row["iters"],
                sequence=row["sequence"],
                timestamp=row["timestamp"],
                actions=actions,
                associations=[],
                evidence_status="pending_semantic_association",
                verifier_reported_failure=row["verdict"] == "wrong",
                verdict_authority="original_verifier_not_objective_ground_truth",
            )
            self.attempts.append(self.current_attempt)
            self.interval = []
            self.raw_wrong_count += row["verdict"] == "wrong"
        if self.root:
            with (self.root / "execution_facts.jsonl").open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.save()
        return ref

    def _associate(self, goal, claim, report_ref):
        record = self.current_attempt
        review = claim.get("repair_review")
        association = dict(
            goal_id=goal["goal_id"],
            status="pending",
            reason="semantic repair mapping absent",
        )
        record["associations"].append(association)
        goal["evidence_status"] = "incomplete"
        if not isinstance(review, dict):
            goal["evidence_status"] = "incomplete"
            return None
        indices = review.get("action_indices", [])
        if (
            not isinstance(indices, list)
            or not indices
            or any(
                type(i) is not int or not 0 <= i < len(record["actions"])
                for i in indices
            )
        ):
            association["reason"] = "invalid action selection"
            return None
        report = self.events[report_ref]
        observed_problem = problem_key(review.get('problem_binding'), report)
        if observed_problem is None:
            association['reason'] = 'inspected target/property mapping absent'
            return None
        prior_report = self.events.get(record['previous_verifier_id'], {})
        problem = linked_problem_key(review, report, prior_report,
                                     goal['failed_attempts'][-1] if goal['failed_attempts'] else None)
        if problem is None:
            association['reason'] = 'this object/property failure was not established by the prior Verifier'
            return None
        selected = [record["actions"][i] for i in sorted(set(indices))]
        effect_quotes = review.get('effect_report_quotes', [])
        effect_quotes = effect_quotes if isinstance(effect_quotes, list) else []
        def has_effect(action):
            row = self.events[action['action_event_id']]
            return (repair_candidate(row) or (not row.get('infra_fail') and any(
                isinstance(binding, dict) and type(binding.get('action_index')) is int
                and binding['action_index'] == action['index']
                and verifier_effect_confirmed(binding.get('quote'), report)
                for binding in effect_quotes)))
        association.update(
            action_event_ids=[a["action_event_id"] for a in selected],
            semantic_review=review,
        )
        if (
            review.get("is_repair") is not True
            or review.get("inspection_fresh") is not True
            or any(not has_effect(a) for a in selected)
        ):
            association["reason"] = (
                "repair or fresh post-action inspection not established"
            )
            return None
        identities = sorted(
            {
                program_identity(self.events[a["action_event_id"]]["code"])
                for a in selected
            }
        )
        previous = goal["failed_attempts"]
        changed_problem = bool(previous and tuple(previous[-1].get('problem_key', ())) != problem)
        if changed_problem:
            previous = []
        if previous and (
            review.get("distinct_from_previous") is not True
            or identities == previous[-1]["program_identities"]
        ):
            association["reason"] = "substantively distinct repair not established"
            return None
        method, reason = review.get("method"), review.get("reason")
        if (
            not isinstance(method, str)
            or len(method.strip()) < 8
            or not isinstance(reason, str)
            or len(reason.strip()) < 16
        ):
            association["reason"] = "semantic justification incomplete"
            return None
        key = (goal["goal_id"], report_ref)
        fingerprints = {digest(report["findings"])}
        if key in self.counted_verifications or any(
            fingerprints.intersection(a["outcome_fingerprints"]) for a in previous
        ):
            association["reason"] = "verification result already counted or reused"
            return None
        if changed_problem:
            goal['failure_history'].extend(goal['failed_attempts'])
            goal['failed_attempts'] = []
            goal['failed_repairs'] = 0
            goal['diagnosis'] = None
        self.counted_verifications.add(key)
        association.update(status="verifier_reported_failed_repair", reason=reason)
        goal["evidence_status"] = "complete"
        return dict(
            attempt_id=record["attempt_id"],
            method=method,
            action_event_ids=association["action_event_ids"],
            repair_ref=selected[0]["action_event_id"],
            verifier_event_id=report_ref,
            outcome_ref=report_ref,
            report_ref=report_ref,
            iters=report["iters"],
            program_identities=identities,
            outcome_fingerprints=sorted(fingerprints),
            semantic_reason=reason,
            fact_source="executor_events",
            semantic_source="model_association",
            effect_report_quotes=effect_quotes,
            problem_key=list(problem),
            observed_problem_key=list(observed_problem),
        )

    def risk(self, event):
        result = super().risk(event)
        record = self.current_attempt
        # Missing associations cannot establish two repairs of the same defect.
        # Retain the compatibility field without letting raw Programs bypass
        # the validated repair threshold when parsing is unavailable.
        result["fallback_diagnosis"] = False
        result["fact_attempt_id"] = record["attempt_id"] if record else None
        result["raw_verifier_wrong_count"] = self.raw_wrong_count
        return result

    def update(self, ref, annotations):
        report = self.events[ref]
        result = dict(
            goals=[],
            unknown=[],
            environment=[],
            failed_attempts=[],
            rejected=[],
            signals=[],
        )
        seen = set()
        for claim in annotations:
            try:
                goal = self.goals.get(claim.get("goal_id"))
                if (
                    not goal
                    or claim.get("instruction_quote") != goal["instruction_quote"]
                ):
                    raise ValueError("Goal is not an original requirement")
                if goal["goal_id"] in seen:
                    raise ValueError("Duplicate goal annotation")
                seen.add(goal["goal_id"])
                status = claim.get("status")
                if status not in {"satisfied", "unsatisfied", "unknown"}:
                    raise ValueError("Invalid goal status")
                self._anchor(
                    dict(ref=ref, quote=claim.get("report_quote")), ("findings",), ref
                )
                category = claim.get("category", "task")
                if category not in {"task", "environment"}:
                    raise ValueError("Invalid issue category")
                if category == "environment" or (
                    status == "unsatisfied" and report["verdict"] != "wrong"
                ):
                    status = "unknown"
                old = goal["status"]
                goal["status"] = status
                goal["evidence"].append(
                    dict(
                        ref=ref,
                        quote=claim["report_quote"],
                        status=status,
                        category=category,
                    )
                )
                if status in {"satisfied", "unknown"}:
                    goal["failure_history"].extend(goal["failed_attempts"])
                    goal["failed_attempts"] = []
                    goal["failed_repairs"] = 0
                    if status == "unknown":
                        result["unknown"].append(goal["goal_id"])
                        if self.current_attempt["actions"]:
                            goal["unverified_attempts"].append(
                                self.current_attempt["attempt_id"]
                            )
                        if category == "environment":
                            result["environment"].append(goal["goal_id"])
                    else:
                        goal["diagnosis"] = None
                        if old != "satisfied":
                            goal["last_confirmed_progress"] = report["iters"]
                            goal["generation"] += 1
                            result["signals"].append(
                                dict(
                                    kind="confirmed_goal_progress",
                                    goal_id=goal["goal_id"],
                                )
                            )
                elif old == "unsatisfied":
                    attempt = self._associate(goal, claim, ref)
                    if attempt:
                        goal["failed_attempts"].append(attempt)
                        goal["failed_repairs"] = len(goal["failed_attempts"])
                        result["failed_attempts"].append(goal["goal_id"])
                        result["signals"].append(
                            dict(
                                kind="confirmed_failed_repair",
                                **attempt,
                                goal_id=goal["goal_id"],
                            )
                        )
                goal["last_check"] = report["iters"]
                result["goals"].append(goal["goal_id"])
            except (ValueError, TypeError, AttributeError) as error:
                result["rejected"].append(dict(reason=str(error), annotation=claim))
        self.current_attempt["evidence_status"] = (
            "associated" if result["goals"] else "pending_semantic_association"
        )
        if result["rejected"] or not result["goals"]:
            result["parsing_unavailable"] = not bool(result["goals"])
        self.rejections.extend(result["rejected"])
        self.last = result
        self.save()
        return result

    def payload(self, ref):
        # Current interval and the prior counted repairs only: no future evidence.
        refs = {ref}
        for action in self.current_attempt["actions"]:
            refs.add(action["action_event_id"])
        for g in self.goals.values():
            for attempt in g["failed_attempts"][-1:]:
                refs.update(attempt["action_event_ids"])
        previous = self.current_attempt["previous_verifier_id"]
        if previous:
            refs.add(previous)
        history = [row for key, row in self.events.items() if key in refs]
        history = [
            {
                k: v[: self.config.evidence_chars] if isinstance(v, str) else v
                for k, v in row.items()
            }
            for row in history
        ]
        return dict(
            instruction=self.instruction,
            goals=list(self.goals.values()),
            events=history,
            current_attempt=self.current_attempt,
            current_report_ref=ref,
        )

    def snapshot(self):
        result = super().snapshot()
        result.update(
            attempt_records=self.attempts,
            raw_wrong_count=self.raw_wrong_count,
            recording_policy="deterministic_facts_then_semantic_association",
        )
        return result
