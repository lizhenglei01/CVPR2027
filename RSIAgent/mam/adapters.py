"""Lazy source adapters; never import either project's benchmark runner."""
import hashlib
import base64
import importlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from llm.usage import request_role
from mam.skill_schema import SkillFormatError, json_to_markdown, normalize_skill
from mam.store import atomic_json


SKILL_EXECUTION_EFFICIENCY = (
    'Execution efficiency: when a procedure gathers repeated observations, '
    'reuse existing evidence first and identify what new fact each further '
    'observation could decide. Collect independent observations in a batch '
    'when the available interface permits it, then compare them together; '
    'reserve sequential revisits for specific unresolved items. Define an '
    'observable completion condition and a finite pass, turn, or time limit '
    'for low-information repetition. If the required fact remains unresolved '
    'at that limit, record '
    'the exact uncertainty and preserve any completed work rather than looping. '
    'Do not weaken necessary verification, guess an answer, assume unsupported '
    'batching or annotation features, or make a value this Skill must derive into '
    'a prerequisite. '
)


def observation_blocks(event):
    from llm.client import _image_mime
    blocks = [{"type": "text", "text": json.dumps(event, ensure_ascii=False)}]
    for path in event.get('image_paths', []):
        data = Path(path).read_bytes()
        blocks.append({"type": "text", "text": f"Observed image: {path}"})
        blocks.append({"type": "image_url", "image_url": {
            "url": 'data:' + _image_mime(data) + ';base64,' + base64.b64encode(data).decode()}})
    return blocks


def skill_evidence_blocks(events):
    """Give the refiner the ordered source observations, not just a root cause."""
    blocks = [{"type": "text", "text": (
        "Full archived execution evidence follows in event order. Distinguish "
        "observations and actions from Actor/Verifier interpretations. Use concrete "
        "observed steps to specify a reusable procedure; do not treat a candidate "
        "hypothesis, score, or model description as a task answer. If an observation "
        "or image was not archived, state that evidence limit rather than inventing it.")}]
    for index, event in enumerate(events, 1):
        blocks.append({"type": "text", "text": f"Source event {index}/{len(events)} "
                       f"(iter={event.get('iters', '?')}, kind={event.get('kind', '?')}):"})
        blocks.extend(observation_blocks(event))
    return blocks


def source_import(root, default, module):
    path = Path(root or Path(__file__).resolve().parents[2] / default).resolve()
    if not path.is_dir():
        raise ImportError(f"Missing optional source checkout: {path}")
    package = module.split('.')[0]
    incumbent = sys.modules.get(package)
    if incumbent and Path(incumbent.__file__).resolve().parent != path / package:
        raise ImportError(f"Conflicting {package} source checkout")
    sys.path.insert(0, str(path))
    try:
        return importlib.import_module(module)
    finally:
        sys.path.remove(str(path))


class ModelAdapter:
    staged_attribution = True

    def __init__(self, model, config, budget):
        self.model, self.config, self.budget = model, config, budget

    def chat(self, messages, max_tokens=2400, temperature=None, role="mam_analysis",
             json_object=False):
        from llm.client import chat
        self.budget.charge_call()
        system = "\n".join(m['content'] for m in messages if m['role'] == 'system')
        conversation = [m for m in messages if m['role'] != 'system']
        if not conversation or conversation[-1]['role'] != 'user':
            raise ValueError("Adapter expects a final user message")
        with request_role(role):
            return chat(self.model, system, conversation[-1]['content'],
                        history=conversation[:-1], max_tokens=max_tokens,
                        temperature=0.0 if temperature is None else temperature,
                        reasoning_effort=self.config.reasoning_effort, json_object=json_object)

    def json(self, system, data, role):
        content = [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]
        visual = next((event for event in reversed(data.get('events', []))
                       if event.get('image_paths')), None)
        if visual:
            content.extend(observation_blocks(visual))
        raw = self.chat([{"role": "system", "content": system + " Return only JSON."},
                         {"role": "user", "content": content}], role=role, json_object=True,
                        max_tokens=4800 if role in {'mam_attribution', 'mam_router'} else 2400)
        text = raw.strip()
        if text.startswith('```json\n') and text.endswith('```'):
            text = text[8:-3].strip()
        elif text.startswith('```\n') and text.endswith('```'):
            text = text[4:-3].strip()
        try:
            result = json.loads(text)
            if not isinstance(result, dict):
                raise ValueError('Expected one JSON object')
            return result
        except (ValueError, TypeError) as error:
            error.raw_response = raw
            raise

    def route_attribution(self, router_prompt, data):
        """Locate the decision behind a reported failure before classifying it."""
        from core.verifier_runtime import EVIDENCE_SUFFICIENCY_PRINCIPLE
        from mam.attribution import (CRITERION_EVIDENCE_PROMPT, DISCRETE_VALUE_PROMPT, GOAL_RELEVANCE_PROMPT,
                                     OPPOSITE_PREMISE_PROMPT, TRIAL_PRIORITY_PROMPT,
                                     candidate_validation_queue, source_only_attribution_input,
                                     validate_refutations)
        from mam.attribution_coverage import COVERAGE_PROMPT, complete_coverage

        source_data = source_only_attribution_input(data)

        evidence_sufficiency_precheck = (
            "Before selecting a core cause, make a source-to-result coverage pass. "
            "When a task contains multiple outputs derived from parallel source items "
            "or governed by a shared requirement, do not audit only their aggregate "
            "coverage. Build a compact item-by-item comparison: identify each source "
            "unit and its applicable instruction, the corresponding actual output, "
            "what was preserved, omitted, added, or otherwise transformed, and the "
            "recorded reason for that treatment. Compare the operations across items "
            "and flag consequential differences for which the evidence gives no "
            "item-specific reason. Before treating a difference as a defect, establish "
            "that the items share the relevant rule and check whether their source "
            "content or context justifies different treatment. If the basis remains "
            "unclear, keep the difference as an evidence-grounded UNRESOLVED hypothesis "
            "and propose a narrow test that isolates it. A difference alone does not "
            "prove an error or its effect. Do not infer which item matters from its "
            "position, aggregate feedback, or an unstated evaluator preference; do not "
            "assume every task contains comparable items. Return parallel_item_reviews "
            "for each evidence-grounded set of comparable items, with the shared rule, "
            "item-level source and result, transformation, recorded rationale, and "
            "whether any treatment difference has an item-specific basis. Return an "
            "empty list if no comparable set is established. Keep observed source text "
            "separate from the agent's own paraphrase or rationale. "
            "When an observed failure remains unexplained, also consider "
            "testable alternatives to otherwise defensible treatments. Among "
            "items with comparable functions and constraints, inspect whether "
            "some outputs use concise expressions or simple structures while "
            "others introduce explanation, qualification, inference, or added "
            "complexity. Separate complexity inherited from the source from "
            "complexity introduced by the agent. A justified existing treatment "
            "does not by itself refute a simpler alternative. If an alternative "
            "does not contradict an explicit requirement or an established fact, "
            "it may remain an UNRESOLVED candidate for an isolated trial. "
            "Describe the actual minimal edit, what information must be preserved, "
            "and the outcome that would support or refute its utility in "
            "candidate_hypotheses; do not leave an executable alternative only "
            "as a general inspection question. Do not claim that shorter is "
            "correct, that a difference caused the failure, or that an unstated "
            "reference wording is required. A useful trial does not establish "
            "that the original treatment was factually wrong. Do not force a "
            "difference or a simplification candidate when no meaningful "
            "evidence-grounded comparison exists. "
            "For text that must be read within limited display time or space, "
            "check reading burden as well as semantic accuracy. Use available "
            "observations of display duration, text length, line count, and "
            "occupied screen area, and compare items with similar functions "
            "and constraints. If an item is materially more complex, inspect "
            "whether modifiers, explanations, or repetition can be omitted "
            "without losing its core meaning. Do not invent measurements or "
            "a universal length limit when these are not established. Even "
            "when the existing wording is accurate, a concrete simpler "
            "replacement may remain an UNRESOLVED candidate for an isolated "
            "trial. State the actual replacement text and preserve key facts, "
            "numbers, negation, and necessary conditions. Respect explicit "
            "verbatim or completeness requirements. Do not infer correctness "
            "or a scoring benefit from brevity alone; the trial must isolate "
            "the wording change and evaluate its effect. "
            "When the recorded final artifact is inspectable, identify its material "
            "fields or sections and compare each actual saved value with the "
            "corresponding requirement and bounded source span. For every long-text "
            "field, examine the entire saved value, identify the next distinct source "
            "heading, and account for any text after the matching section ends. "
            "Split appended material into its distinct functional parts and assess "
            "each part separately. A relevant earlier addition does not justify a "
            "later addition with a different purpose. Check whether each part answers "
            "the target field itself, merely repeats a value stored elsewhere, or "
            "explains how a correction was made. Do not mark an entire field matching "
            "because some appended parts are supported; preserve genuinely permitted "
            "cross-references and report unresolved scope where instructions allow both. "
            "Source-supported or topically relevant additions still need a field-scope "
            "basis; a heading added inside the field does not establish one. "
            "When several observed additions affect the same bounded long-text "
            "field, keep each addition in coverage_checks but also examine one "
            "complete-field alternative: use the full applicable source section "
            "and remove only additions outside that field's authorized scope. "
            "An explicit instruction to combine sections or include added material "
            "takes precedence; do not propose a narrower field against it. "
            "A plausible but unsettled scope boundary makes the complete-field "
            "alternative UNRESOLVED with a distinguishing isolated trial, not "
            "SUPPORTED. Do not infer exact-match grading from a low score. "
            "Do not treat relevance, factual accuracy, or a helpful cross-reference "
            "as permission to merge source sections. If the source names a bounded "
            "section for a field and the saved value also contains material from "
            "elsewhere, explicitly consider the bounded-section-only value even "
            "when each addition seems useful. Unless an applicable instruction "
            "requires the additions, retain that alternative as UNRESOLVED for "
            "an isolated test. Rewriting the whole string while keeping additions "
            "is still a partial-scope edit, not a complete-field boundary test. "
            "Partial deletions from the same field may be recorded as diagnostic "
            "observations, but their unchanged aggregate score cannot refute the "
            "complete-field alternative. For exact "
            "values, check both the value and what that source value represents. "
            "Copying an identifier exactly does not resolve a concrete apparent "
            "transcription anomaly in the source; mark it uncertain and ask for "
            "confirmation without inventing a replacement. Do not "
            "treat one corrected detail as proof that its whole field is correct. "
            "Record coverage_checks with field_or_section, source_quote, "
            "artifact_quote, status (matches, deviates, uncertain, not_observed), "
            "and reason. Group routine matches compactly, but retain every "
            "independent material deviation or uncertainty. For each materially "
            "blank or partial field, review the omission separately: identify what "
            "it asks, the applicable rule, any available source value, and the "
            "specific fact still missing. A known value omitted under an uncertain "
            "applicability rule is different from an unknown value. Do not group "
            "both into a general missing-materials diagnosis. An explicit zero, "
            "negative answer, or empty field is justified only by the field's "
            "instructions and evidence; absence of a recorded event is not proof "
            "of zero or No. Do not require zero in every empty numerical field. "
            "When an omission relies on an exception or conditional instruction, "
            "quote the condition and independently check its applicability to "
            "this task's actual delivery state. Distinguish preparing, saving, "
            "intended packaging, and actual submission; establish only the state "
            "the rule needs. Merely finding the exception's text does not prove "
            "its condition holds, and lack of actual submission does not itself "
            "disprove a rule about intended packaging. If applicability remains "
            "disputed, retain the source-grounded omission alternative as "
            "UNRESOLVED rather than silently treating the blank as compliant. "
            "Return omission_reviews, one per independent material blank or "
            "partial field, with target, rule_quote, condition (empty if none), "
            "condition_status (established, contradicted, unresolved, or "
            "not_applicable), condition_evidence (literal primary quotes), "
            "available_value, source_quote, missing_fact, and next_action. "
            "Keep available source-supported repairs in candidate_hypotheses "
            "independently of fields needing external facts. A missing fact for "
            "one field must not block repairs to unrelated fields. Preserve true "
            "exceptions and source restrictions; do not manufacture a value, "
            "field requirement, or permission to fill an inapplicable field. "
            "Use only observed "
            "source and artifact text; an absent authoritative value cannot be "
            "guessed for a task that requires extracting or copying that value. "
            "When the task explicitly asks for an inference about an unreadable or "
            "unavailable value, distinguish this from extraction: compare plausible "
            "answer categories using observed object features and clearly labeled "
            "general knowledge. If two or more concrete, mutually exclusive short "
            "answers remain plausible, give each answer its own UNRESOLVED candidate "
            "for the same scored field, with its proposed value, supporting and "
            "contrary reasons, and an isolated one-field replacement and score test. "
            "If the recorded answer assumes one class of explanation, compare "
            "plausible alternatives from materially different classes before "
            "listing near-variants within the recorded class. Name the class and "
            "the domain basis for each proposed value; do not manufacture a class "
            "when the task and available knowledge support only one. "
            "The proposed value is a trial assumption, not an observed source quote "
            "or a learned fact. Do not invent a candidate merely to fill a quota, "
            "but do not require legible source characters when the instruction "
            "specifically asks to infer an unreadable answer. A relevant, named "
            "domain prior can justify testing an alternative even if the visible "
            "features cannot yet discriminate it; label that limitation. Do not "
            "collapse all such alternatives into 'inspect again' when the requested "
            "inference and current artifact make a reversible one-field test possible. "
            "Do not use private evaluation answers or treat a score gain as proof of the "
            "object's historical identity. Where no concrete alternative has a "
            "defensible basis, retain an inspection candidate instead. If no final "
            "artifact is visible, state that and audit the "
            "observed decisions instead. Only after this coverage pass identify "
            "the most consequential disputed decision and what the agent actually "
            "chose. Do not stop reviewing other material fields once a plausible "
            "cause appears. Independently compare the "
            "plausible choices against the complete original task, applicable source "
            "text, observations, and final artifact. Give the strongest source-based "
            "reason for each plausible choice; do not treat the agent's or a prior "
            "reviewer's conclusion as authority. Decide whether the existing evidence "
            "settles the choice. If it does, explicitly state the supported choice "
            "using an allowed value for a restricted field, cite the facts favoring "
            "it, and explain why the alternative is weaker. If it does not, name "
            "the exact missing fact, why the governing requirement needs it, and how "
            "either possible value would change the decision. Do not use a possible "
            "future check in place of a judgment that current evidence supports. "
            "A low aggregate score is not evidence for any particular choice.\n"
            "Compare the supported choice with the agent's actual choice before "
            "attributing an error. If they differ, explain the premise -> decision "
            "-> artifact chain. If they agree, do not attribute this choice as a "
            "failure; investigate another supported deviation or leave attribution "
            "unresolved. For a choice-like decision, include local_decision with "
            "question, observed_choice, supported_choice, comparison ('matches' or "
            "'differs'), supporting_evidence, and rejected_interpretation. Leave "
            "supported_choice empty only if a necessary fact is genuinely missing. "
            "Do not select a learning layer in this stage.\n\n"
        )
        shared_interpretation = (
            '\n\nShared requirement-interpretation and evidence-sufficiency policy:\n'
            + EVIDENCE_SUFFICIENCY_PRINCIPLE
            + '\nApply these rules to the causal analysis and classification. You remain '
            'an attribution adviser: judge the disputed local choice when the evidence '
            'supports it, but do not publish or replace the overall task verdict, '
            'prescribe a product, or infer an expected answer from a score.')
        attribution = self.json(
            COVERAGE_PROMPT + CRITERION_EVIDENCE_PROMPT + evidence_sufficiency_precheck + GOAL_RELEVANCE_PROMPT +
            DISCRETE_VALUE_PROMPT + OPPOSITE_PREMISE_PROMPT + TRIAL_PRIORITY_PROMPT +
            ('Schema: task_goal:string, coverage_checks:list[object] with '
             'field_or_section:string, source_quote:string, artifact_quote:string, '
             'status:matches|deviates|uncertain|not_observed, reason:string; '
             'attribution_result:string describing the core failure '
             'mechanism and consequence, interpretation_checks:list[object] with '
             'source_quote:string, agent_inference_quote:string, decision_iters:list[integer], '
             'added_restriction:string, support:string (supported, unsupported, unresolved), '
             'alternative_interpretation:string, independent_basis_for_added_restriction:string, '
             'reason:string; causal_chain:list[string], verification_plan:string, '
             'source_basis:list[string], unresolved_facts:list[string], '
             'local_decision:object for a choice-like disputed decision '
             '(question:string, observed_choice:string, supported_choice:string, '
             "comparison:'matches'|'differs', supporting_evidence:list[string], "
             'rejected_interpretation:string), '
             'candidate_application:string, reason:string, '
             'parallel_item_reviews:list[object] with group_id:string, '
             'shared_requirement:string, items:list[object] with item_ref:string, '
             'source_basis:string, actual_result:string, transformation:string, '
             'recorded_rationale:string, evidence_kind:primary_source|agent_interpretation|'
             'not_recorded, treatment_difference:string, item_specific_basis:string, '
             'comparison_status:consistent|justified_difference|unexplained_difference|'
             'unresolved, unresolved_question:string; return an empty list when no '
             'comparable set is established.') + shared_interpretation,
            source_data, 'mam_attribution')
        if not isinstance(attribution.get('attribution_result'), str):
            raise ValueError('Attribution stage did not return attribution_result')
        if not isinstance(attribution.get('source_basis'), list):
            raise ValueError('Attribution stage did not return source_basis')
        attribution = validate_refutations(attribution, source_data)
        attribution = complete_coverage(self, attribution, source_data)
        skipped = []
        deferred = []
        queue = candidate_validation_queue(
            attribution, data.get('candidate_validation_history', []),
            data=source_data, skipped=skipped, deferred=deferred)
        if skipped:
            attribution = {**attribution, 'validation_history_exclusions': skipped}
        if deferred:
            attribution = {**attribution, 'field_trial_deferrals': deferred}
        excluded_ids = {row['candidate_id'] for row in skipped}
        candidates = attribution.get('candidate_hypotheses')
        pending_feedback = []
        for candidate in candidates if isinstance(candidates, list) else []:
            if (not isinstance(candidate, dict)
                    or (isinstance(candidate.get('id'), str) and candidate['id'] in excluded_ids)
                    or candidate.get('hypothesis_status') != 'UNRESOLVED'
                    or not isinstance(candidate.get('statement'), str)
                    or not candidate['statement'].strip()
                    or not candidate.get('evidence')
                    or not candidate.get('unresolved_facts')):
                continue
            plan = candidate.get('validation_plan')
            if not isinstance(plan, dict) or not all(
                    isinstance(plan.get(key), str) and plan[key].strip()
                    for key in ('action', 'supports_if', 'refutes_if')):
                continue
            pending_feedback.append(
                'Pending hypothesis (UNRESOLVED, not a confirmed cause): '
                + candidate['statement'] + '\nTargeted validation: ' + plan['action']
                + '\nSupporting outcome: ' + plan['supports_if']
                + '\nRefuting outcome: ' + plan['refutes_if'])

        def retain_pending(routed):
            if pending_feedback:
                routed['actor_feedback'] = '\n\n'.join(filter(None, [
                    routed.get('actor_feedback', ''),
                    'Retained for validation; do not assume these hypotheses are true '
                    'or change the task verdict on their basis:\n'
                    + '\n\n'.join(pending_feedback)]))
            return routed

        if queue:
            return self.classify_candidate_hypothesis(source_data, attribution, queue), attribution
        if skipped:
            # Do not let the legacy supported-finding route re-admit a tested
            # hypothesis when the filtered candidate queue is exhausted.
            return {
                'layer': 'none', 'confidence': 0.0,
                'reason': 'Previously validated hypotheses excluded; no remaining admitted untested candidate.',
                'evidence': [], 'prediction': '', 'actor_feedback': '',
                'attribution_result': attribution['attribution_result'],
                'attribution': attribution,
            }, attribution

        local_decision = attribution.get('local_decision')
        decision_unresolved = False
        if local_decision is not None:
            decision_unresolved = (
                not isinstance(local_decision, dict)
                or not all(isinstance(local_decision.get(key), str)
                           and local_decision[key].strip()
                           for key in ('question', 'observed_choice',
                                       'supported_choice', 'rejected_interpretation'))
                or local_decision.get('comparison') not in ('matches', 'differs')
                or not isinstance(local_decision.get('supporting_evidence'), list)
                or not local_decision['supporting_evidence']
            )
        unresolved = (decision_unresolved
                      or not attribution['attribution_result'].strip()
                      or attribution.get('attribution_status') == 'UNRESOLVED')
        if unresolved:
            return retain_pending({
                'layer': 'none', 'confidence': 0.0,
                'reason': ('First-stage local decision or causal attribution unresolved; '
                           'classification and learning skipped; evidence-grounded '
                           'pending candidates retained for validation.' if pending_feedback
                           else 'First-stage local decision or causal attribution unresolved; classification and learning skipped.'),
                'evidence': [], 'prediction': '',
                'actor_feedback': attribution.get('verification_plan', ''),
                'attribution_result': attribution['attribution_result'],
                'attribution': attribution,
            }), attribution
        admitted = (candidates is None or any(
            isinstance(candidate, dict)
            and candidate.get('hypothesis_status') == 'SUPPORTED'
            and candidate.get('statement', '').strip()
            and candidate.get('expected_decision_change', '').strip()
            and candidate.get('evidence')
            for candidate in candidates))
        if attribution.get('attribution_status') == 'SUPPORTED' and admitted:
            return retain_pending(self.classify_supported_attribution(source_data, attribution)), attribution
        routed = self.json(router_prompt + shared_interpretation,
                           {**source_data, 'attribution': attribution}, 'mam_router')
        # Preserve the exact object classified by stage two for downstream generation.
        routed['attribution_result'] = attribution['attribution_result']
        routed['attribution'] = attribution
        return retain_pending(routed), attribution

    @staticmethod
    def _inspection_only_candidate(selected, attribution, queue):
        """Keep a missing-fact attribution pending without inventing an edit."""
        action = (selected.get('validation_plan') or {}).get('action', '')
        return {
            'layer': 'none', 'confidence': 0.0,
            'reason': 'The selected candidate requires an observation or an external fact before an edit is specified.',
            'evidence': [], 'prediction': '',
            'actor_feedback': ('Resolve the selected candidate using its original validation action: '
                               + action).strip(),
            'attribution_result': selected.get('statement', ''),
            'attribution': attribution,
            'selected_hypothesis': selected,
            'hypothesis_queue': queue,
            'trial_route': 'inspect_existing',
            'candidate_trial': False,
        }

    def classify_candidate_hypothesis(self, data, attribution, queue):
        """Plan one admitted hypothesis; ranking labels cannot veto planning."""
        from mam.trial_execution import EFFECT_PROBE_SCHEMA, ISOLATED_EXECUTION_POLICY
        from mam.trial_execution import (direct_edit_execution_instruction,
                                         validate_direct_edit_plan)
        selected = queue[0]
        if not (selected.get('trial_priority') or {}).get('intervention_target'):
            from mam.attribution import _intervention_target
            target, _ = _intervention_target(selected)
            if target != 'observation_only':
                selected = {**selected, 'trial_priority': {
                    **(selected.get('trial_priority') or {}),
                    'intervention_target': target}}
                queue = [selected, *queue[1:]]
        routed = self.json(
            (ISOLATED_EXECUTION_POLICY if data.get('isolated_execution_trial') else '') +
            'Classify selected_hypothesis ONLY. Its expected_decision_change '
            'and unresolved_facts fix the target and working premise. Plan a test of '
            'that SAME hypothesis. Ranking labels such as audit or inspect_existing '
            'and a stale no-trial validation_plan are not execution vetoes: the '
            'candidate may have been restored from REFUTED to UNRESOLVED. Rebuild '
            'such a plan into a concrete reversible intervention when source facts '
            'and an explicit alternative already permit one. Preserve genuine source '
            'constraints and necessary unknown facts; do not change the hypothesis '
            'or assert it is true. Return validation_plan with action, supports_if, '
            'and refutes_if when replacing a stale no-trial plan. If no intervention '
            'is executable without inventing a necessary fact, return route:inspect_existing, '
            'layer:none, selected_candidate_id, and reason naming that missing fact. '
            'Classify prerequisites as precondition_scope:none, environment_observable '
            '(checkable with the current task environment), external_user_input (requires '
            'a new user fact or a policy/authorization decision needed to permit the action), '
            'or unknown. Do not classify the disputed premise or unknown trial benefit as '
            'external_user_input; the trial is intended to test that uncertainty. Do not ask the user about '
            'a condition the Actor can directly inspect in the current environment. If '
            'fact_dependency=external_state, do not map it mechanically to external_user_input: '
            'the fact may still be observable from the current machine or target. '
            'If all required safeguards are environment-observable, consider a bounded '
            'route:actor_action: Actor checks them first, performs the named state change '
            'on the same scored target only when they hold, and stops unchanged if they '
            'fail or cannot be observed. The selected disputed premise is the trial '
            'assumption, not a prerequisite to prove; list only genuine safety, access, '
            'authorization, or rollback conditions as preconditions. Read-only checking '
            'alone is not this trial. '
            'The host owns trial scoring and rollback. The planned action must leave '
            'the edited scored artifact saved for the host, not restore the checkpoint '
            'after a local comparison or ask the Actor to evaluate it. '
            'If candidate_clarification contains an answer, treat it as a newly '
            'observed task-user response to the original validation question. '
            'Use it only if it supplies the specific missing execution fact; '
            'otherwise leave the candidate pending. '
            'The queue first prioritizes impact on the user-requested result, then '
            'isolated single-value tests when available, then executable multistep '
            'repairs before observation-only inspections, then primary-source evidence '
            'and missing-fact dependencies. Repair priority requires available inputs '
            'and an observable change; do not invent missing facts or turn an '
            'inspection-only plan into a repair by renaming it. Incidental layout polish cannot outrank '
            'a potentially wrong required value merely because layout is easy to edit. '
            'Confidence and SUPPORTED '
            'status are not proof or a priority override. Do not change the selected candidate, combine competing '
            'hypotheses, repeat a previously performed validation, '
            'or substitute the overall attribution summary for it. Other queue '
            'entries remain deferred, not rejected. Earlier trials do not establish truth. '
            'Hold non-target decisions at their checkpoint values unless the selected '
            'test directly requires changing them. Do not import a deferred hypothesis\'s '
            'interpretation as an additional user constraint or generated procedure step. '
            'Before choosing a reusable component, consider route:direct_edit only '
            'when isolated_execution_trial is true in the supplied input AND the '
            'selected hypothesis can be tested by changing ONE existing '
            'decision value on the current scored object. The original value and '
            'alternative must be explicit, the edit reversible, and a read-only '
            'effect_probe must observe the same target before and after. Its JSON '
            'output must include target, state, and invariant_fingerprint: a stable '
            'digest of all non-target logical content so an unrelated edit cannot '
            'count as applying the trial. The probe must compute that digest from '
            'the actual artifact, with the selected value normalized away. Source '
            'facts needed to execute the edit must already be available; an unknown '
            'interpretation may remain a working assumption. For direct_edit, do not '
            'require inspecting other supporting documents to prove the alternative '
            'before the score trial; read only the target through the effect_probe '
            'needed to locate and protect the selected value. For a one-off change to '
            'the current operational state that needs several safe execution steps, '
            'choose route:actor_action rather than creating Memory or Skill. Choose '
            'route:component '
            'when the operation requires a reusable multistep method, cannot be '
            'isolated, or a reliable invariant cannot be read. Do not call the '
            'direct edit a Memory or Skill, and do not infer truth from a later '
            'score. For route:direct_edit return layer:none and direct_edit_plan '
            'with target:string, current_value:JSON, alternative_value:JSON, '
            'edit_instruction:string, source_basis:list[string] of exact original '
            'quotes, and effect_probe using the exact schema below. Use the key '
            'code, not program. The probe must print a state OBJECT containing '
            'the selected value at change_path, plus invariant_fingerprint beside '
            'state. Its alternative_value must equal the direct_edit_plan value. '
            'For route:actor_action, require isolated_execution_trial=true, '
            'precondition_scope=environment_observable, and a candidate with '
            'intervention_target=operational_state and trial_mode=multistep. Return '
            'layer:none and actor_action_plan:{target:string,action:string,'
            'preconditions:list[string],source_basis:list[string],effect_probe:object}. '
            'The probe must use expected_change=different_from_checkpoint, read the '
            'named state from this same target before and after, and include an '
            'invariant_fingerprint beside state in its JSON output. Do not require proof '
            'that the candidate is beneficial or that its disputed premise is false; that '
            'is what the trial tests. Do not choose this route when the change conflicts '
            'with an explicit constraint, needs missing authorization, or is unbounded. '
            'Select memory for an evidence-grounded conditional knowledge or premise '
            'distinction, or skill for a reusable investigation, comparison or execution '
            'method. An unknown source fact is not permission to invent knowledge. '
            'For UNRESOLVED component candidates, preserve that status and follow '
            'the candidate validation_plan. If executing the change requires an '
            'external fact that is not yet available, retain the candidate for that '
            'fact; do not substitute a blank, deletion, guessed value, or another edit. '
            'State the resulting observable decision change and what would refute it. '
            'This is not proof of a root cause, a final task verdict, or an instruction '
            'to the Verifier to accept. Preserve original constraints and action permissions. '
            'Do not infer a target answer or product from a score. Use literal quotes '
            'from original sources, without decorative wrappers or invented facts. '
            'Return JSON with selected_candidate_id:string, route:direct_edit|actor_action|component|inspect_existing, '
            'layer:none for direct_edit or memory|skill for component, '
            'confidence:number 0..1 describing representation choice, reason:string, '
            'evidence:list[string], prediction:string, actor_feedback:string describing '
            'only the selected trial and its validation. Do not cancel an admitted '
            'candidate just because its effect has not yet been tested. '
            + EFFECT_PROBE_SCHEMA,
            {**data, 'attribution': attribution, 'selected_hypothesis': selected,
             'hypothesis_queue': queue}, 'mam_router')
        if routed.get('selected_candidate_id') != selected['id']:
            raise ValueError('Generation planner changed the prioritized hypothesis')
        if routed.get('route') == 'inspect_existing':
            pending = self._inspection_only_candidate(selected, attribution, queue)
            pending['reason'] = routed.get('reason') or pending['reason']
            return pending
        if routed.get('validation_plan') is not None:
            plan = routed['validation_plan']
            if not isinstance(plan, dict) or not all(
                    isinstance(plan.get(key), str) and plan[key].strip()
                    for key in ('action', 'supports_if', 'refutes_if')):
                raise ValueError('Generation planner returned an incomplete validation plan')
            selected = {**selected, 'validation_plan': plan}
            queue = [selected, *queue[1:]]
            routed.pop('validation_plan')
        if routed.get('route') == 'direct_edit':
            if not data.get('isolated_execution_trial'):
                raise ValueError('Direct edit requires an isolated scored trial')
            plan = routed.get('direct_edit_plan')
            if (isinstance(plan, dict) and 'effect_probe' not in plan
                    and isinstance(routed.get('effect_probe'), dict)):
                plan = {**plan, 'effect_probe': routed['effect_probe']}
            plan = validate_direct_edit_plan(plan)
            plan = {**plan,
                    'edit_instruction': direct_edit_execution_instruction(plan, selected)}
            if routed.get('layer') != 'none':
                raise ValueError('Direct edit must not be classified as Memory or Skill')
            routed.pop('selected_candidate_id')
            routed.update(attribution_result=selected['statement'], attribution=attribution,
                          candidate_trial=True, trial_route='direct_edit',
                          direct_edit_plan=plan, selected_hypothesis=selected,
                          hypothesis_queue=queue)
            return routed
        if routed.get('route') == 'actor_action':
            if not data.get('isolated_execution_trial'):
                raise ValueError('Actor action requires an isolated scored trial')
            scope = routed.get('precondition_scope')
            if scope != 'environment_observable':
                raise ValueError('Actor action cannot depend on an external or unknown fact')
            priority = selected.get('trial_priority') or {}
            if (priority.get('intervention_target') != 'operational_state'
                    or priority.get('trial_mode') != 'multistep'):
                raise ValueError('Actor action is limited to a multistep operational-state trial')
            if routed.get('layer') != 'none':
                raise ValueError('Actor action must not be classified as Memory or Skill')
            from mam.trial_execution import validate_actor_action_plan
            plan = validate_actor_action_plan(routed.get('actor_action_plan'))
            routed['actor_action_plan'] = plan
            routed['trial_effect_probe'] = plan['effect_probe']
            routed['actor_feedback'] = (
                'Execute this selected state-change trial on the same scored target. '
                'Check each listed precondition using the current task environment. '
                'If all are directly observed to hold, perform the named action and save '
                'the target; do not stop after checking or describing it. If any condition '
                'fails or cannot be observed, make no change and report the specific '
                'blocker. Do not infer hidden facts, change unrelated properties, or ask '
                'for confirmation of the selected disputed premise; that premise is what '
                'the isolated trial tests. Do not '
                'declare the hypothesis proven. The host reads the target before/after '
                'and controls scoring.\nTarget: ' + plan['target']
                + '\nAction: ' + plan['action']
                + '\nPreconditions: ' + json.dumps(plan['preconditions'], ensure_ascii=False)
            )
            routed.pop('selected_candidate_id')
            routed.update(attribution_result=selected['statement'], attribution=attribution,
                          candidate_trial=True, trial_route='actor_action',
                          precondition_scope=scope, selected_hypothesis=selected,
                          hypothesis_queue=queue)
            return routed
        if routed.get('layer') not in {'memory', 'skill'}:
            raise ValueError('Generation planner must choose memory or skill for the selected trial')
        if not isinstance(routed.get('prediction'), str) or not routed['prediction'].strip():
            raise ValueError('Generation planner omitted the observable candidate test')
        plan = selected.get('validation_plan') or {}
        routed['actor_feedback'] = (
            'Selected attribution candidate: ' + selected['statement'] + '\n'
            'Required decision change: ' + selected.get('expected_decision_change', '') + '\n'
            'Validation action: ' + plan.get('action', '') + '\n'
            'Supports if: ' + plan.get('supports_if', '') + '\n'
            'Refutes if: ' + plan.get('refutes_if', '') + '\n'
            'Unresolved facts: ' + json.dumps(selected.get('unresolved_facts', []), ensure_ascii=False)
            + '\nDo not replace a required fact-gathering step with a different edit or an invented value.'
        )
        routed.pop('selected_candidate_id')
        routed.update(attribution_result=selected['statement'], attribution=attribution,
                      candidate_trial=True, selected_hypothesis=selected,
                      hypothesis_queue=queue)
        return routed

    def classify_supported_attribution(self, data, attribution):
        """Choose a generation route for a supported experimental premise.

        This is not another root-cause judgment. Candidate content and observed
        behavior remain subject to their own checks; the premise is not promoted
        to a proven fact or a task verdict by entering a trial.
        """
        if (attribution.get('attribution_status') != 'SUPPORTED'
                or not attribution.get('attribution_result', '').strip()):
            raise ValueError('Candidate generation requires a supported first-stage finding')
        routed = self.json(
            'Choose how to generate an experimental reusable candidate for the supplied '
            'first-stage finding. The first stage has admitted this premise for a controlled '
            'trial. You do not repeat attribution, re-interpret the task to veto that premise, '
            'or decide the task verdict. Select memory for a knowledge, rule or decision-premise '
            'correction; select skill for a reusable execution or comparison method. '
            'Your only layer values are memory and skill. There is no none or rejection route '
            'in this generation-planning stage. Uncertainty about the premise or downstream '
            'benefit belongs in the candidate boundary and the behavior test; it is not a '
            'reason to cancel the trial. Confidence describes the choice of representation, '
            'not a second vote on the admitted hypothesis. Preserve the first-stage cause '
            'and unresolved facts. Do not invent facts, relax original constraints, infer an '
            'answer from a score, or declare an unexecuted repair successful. '
            'Only SUPPORTED findings are admitted generation premises. UNRESOLVED '
            'candidate hypotheses remain pending targeted validation, even when another '
            'finding is supported; do not turn them into established reusable knowledge. '
            'Distinguish options actually considered then rejected from options never seen. '
            'Use literal evidence quotes from original observations, not quotations invented '
            'by the attribution report. Describe an observable decision change that can be '
            'tested. Return JSON with layer:memory|skill, confidence:number 0..1, reason:string '
            'explaining the generation route, evidence:list[string] of literal source quotes, '
            'prediction:string, actor_feedback:string describing the branch working premise '
            'and what to test. Do not prescribe a task-specific answer or final product.',
            {**data, 'attribution': attribution}, 'mam_router')
        if routed.get('layer') not in {'memory', 'skill'}:
            raise ValueError('Generation planner must choose memory or skill; it cannot veto an admitted trial')
        if not isinstance(routed.get('prediction'), str) or not routed['prediction'].strip():
            raise ValueError('Generation planner omitted the observable candidate test')
        routed['attribution_result'] = attribution['attribution_result']
        routed['attribution'] = attribution
        routed['candidate_trial'] = True
        return routed


class EvidenceAdapter:
    def __init__(self, config):
        self.config = config

    def anchor(self, quotes, events, *, instruction=None):
        import re
        analyst = source_import(self.config.harvest_root, "GUI-HARVEST",
                                "gui_harvest.roles.analyst")
        def fields(event):
            for field, value in event.items():
                if isinstance(value, str):
                    yield field, value
            if event.get('kind') == 'verification':
                observations = event.get('investigation_observations', [])
                if isinstance(observations, list):
                    for index, value in enumerate(observations):
                        if isinstance(value, str):
                            yield f'investigation_observations[{index}]', value

        # Match the observed field text, not its JSON-escaped transport representation.
        bundle = {"evidence_regions": [
            {"run": "current", "step": e['iters'], "region": "online_event:" + field,
             "layer": "rendered", "shown_to_analyst": True, "text": value}
            for e in events for field, value in fields(e)]}
        anchors = []
        raw_text = "\n".join(
            value for event in events for _, value in fields(event)
        )
        for quote in quotes:
            normalized_quote = re.sub(r'^(?:(?:Iter(?:ation)?|Event)\s+\d+:\s*)', '',
                                      str(quote).strip())
            # Attribution tools sometimes wrap an exact source excerpt as a
            # JSON-encoded string and prefix its event number. Unwrap only that
            # transport notation before matching; never relax substring checks.
            try:
                decoded_quote = json.loads(normalized_quote)
                if isinstance(decoded_quote, str):
                    normalized_quote = decoded_quote
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
            matches = analyst.locate_quote(normalized_quote, bundle)
            anchor = matches[0] if isinstance(matches, list) and matches else matches
            if isinstance(anchor, dict):
                anchor.setdefault('quote', normalized_quote)
            normalized = normalized_quote
            try:
                decoded = json.loads(normalized)
                if isinstance(decoded, str):
                    normalized = decoded
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
            if not anchor and normalized and normalized in raw_text:
                anchor = {
                    "quote": normalized,
                    "source": "deterministic_event_text_match",
                    "verified": True,
                }
            # A direct-edit plan may cite the original task requirement as
            # well as a trajectory observation. The task text is a separate
            # primary source, so require an exact span and label it explicitly.
            if (not anchor and isinstance(instruction, str) and normalized
                    and normalized in instruction):
                anchor = {
                    "quote": normalized,
                    "source": "original_task_instruction",
                    "verified": True,
                }
            if not anchor:
                # A quoted JSON key/value may differ from the tool's rendering
                # only in whitespace around its colon. Parse the single pair so
                # the key and value still have to match exactly; never normalize
                # arbitrary prose or permit a changed field value to pass.
                try:
                    pair = json.loads('{' + normalized + '}')
                except (TypeError, ValueError, json.JSONDecodeError):
                    pair = None
                if isinstance(pair, dict) and len(pair) == 1:
                    key, value = next(iter(pair.items()))
                    key_text = json.dumps(key, ensure_ascii=False)
                    value_text = json.dumps(value, ensure_ascii=False)
                    pattern = re.escape(key_text) + r'\s*:\s*' + re.escape(value_text)
                    if re.search(pattern, raw_text):
                        anchor = {
                            "quote": normalized,
                            "source": "deterministic_json_pair_match",
                            "verified": True,
                        }
            anchors.append(anchor)
        valid = [anchor for anchor in anchors if anchor]
        # A diagnosis may contain one unsupported bookkeeping label alongside
        # valid trajectory quotes. Preserve the valid evidence and let the
        # caller record rejected quotes; reject only when nothing is grounded.
        self.last_rejected_quotes = [quote for quote, anchor in zip(quotes, anchors)
                                     if not anchor]
        if not valid:
            raise ValueError("Diagnosis contains no verifiable trajectory evidence")
        return valid


class SkillAdapter:
    def __init__(self, config, model):
        self.config, self.model = config, model

    def _module(self, name):
        return source_import(self.config.mmg2skill_root, "MMG2Skill", name)

    def revise(self, instruction, events, previous, work, *, diagnosis=None):
        from mam.attribution import selected_generation_diagnosis
        from mam.trial_execution import (ISOLATED_EXECUTION_POLICY,
                                         REVERSIBLE_INSPECTION_POLICY,
                                         SKILL_TRIAL_DRAFTING_POLICY,
                                         skill_trial_execution_intent)
        if diagnosis:
            atomic_json(Path(work) / 'upstream_full_diagnosis.json', diagnosis)
            diagnosis = selected_generation_diagnosis(diagnosis)
        analyzer = self._module('anything2skill.reviser.analyzer')
        refiner = self._module('anything2skill.reviser.refiner')
        types = self._module('anything2skill.parser.data_types')
        io = self._module('anything2skill.reviser.skills_io')
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        # Preserve exactly what generation received, including the full execution
        # text and every archived image path. The image manifest makes gaps visible.
        atomic_json(work / 'source_events.json', events)
        image_rows = []
        for index, event in enumerate(events, 1):
            for path in event.get('image_paths', []):
                data = Path(path).read_bytes()  # A missing archive must not be silent.
                image_rows.append({'event': index, 'path': str(path),
                                   'sha256': hashlib.sha256(data).hexdigest(),
                                   'bytes': len(data)})
        atomic_json(work / 'source_evidence_manifest.json', {
            'event_count': len(events), 'image_count': len(image_rows),
            'images': image_rows,
            'source_text_contains_prior_truncation': any(
                '[MAM evidence window truncated]' in json.dumps(event, ensure_ascii=False)
                or 'characters omitted from model input' in json.dumps(event, ensure_ascii=False)
                for event in events),
        })
        execution_intent = skill_trial_execution_intent(diagnosis)
        if execution_intent is not None:
            atomic_json(work / 'trial_execution_intent.json', execution_intent)
        rows = []
        for i, event in enumerate(events, 1):
            observation = work / f"step_{i}_online"
            observation.mkdir()
            (observation / 'observation.json').write_text(json.dumps(event))
            rows.append({"step_num": i, "predict_num": i,
                         "action_timestamp": "online", "response": event.get('code', ''),
                         "action": event['kind']})
        trajectory = work / 'traj.jsonl'
        trajectory.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        causal_guidance = ''
        if diagnosis:
            atomic_json(work / 'upstream_diagnosis.json', diagnosis)
            causal_guidance = (
                '\nUpstream attribution hypothesis and original evidence references:\n'
                + json.dumps(diagnosis, ensure_ascii=False)
                + '\nEvaluate this hypothesis against the supplied original observations. '
                'It is not an authoritative task requirement or a verified verdict. '
                'Address its supported decision or procedure gap and its predicted change '
                'in both the revised procedure and validation. Do not reproduce a challenged '
                'premise without checking its source support. If the hypothesis is unsupported, '
                'explain that rather than inventing a repair or task answer. '
                'If source_to_artifact_coverage is present, use it only to derive a reusable '
                'source-to-field audit method: check each target field against its governing '
                'source span, test both omissions and unsupported additions, and distinguish '
                'confirmed mismatches from unknown facts. Coverage statuses are model '
                'observations, not authoritative answers. Do not copy task-specific values '
                'into the reusable procedure or turn other coverage rows into repair orders.')
            if diagnosis.get('candidate_revision_feedback'):
                causal_guidance += (
                    '\nLocal candidate rejection feedback (revise the supplied rejected '
                    'Skill, keep the selected hypothesis and source constraints):\n'
                    + json.dumps(diagnosis['candidate_revision_feedback'], ensure_ascii=False))
            if diagnosis.get('skill_execution_feedback'):
                causal_guidance += (
                    '\nActual execution feedback for this SAME hypothesis and Skill:\n'
                    + json.dumps(diagnosis['skill_execution_feedback'], ensure_ascii=False)
                    + '\nRevise the method and its resources using the observed failures. '
                    'Do not repeat attribution, switch hypotheses, or treat aggregate '
                    'score as an answer key. A non-improvement does not prove the '
                    'hypothesis false. Do not claim the revised method has run yet.')
            if diagnosis.get('selected_hypothesis'):
                causal_guidance += (
                    '\nSelected validation target (other hypotheses in the original audit '
                    'are deferred, not this trial):\n'
                    + json.dumps(diagnosis['selected_hypothesis'], ensure_ascii=False)
                    + '\nBuild a conditional validation and execution procedure for this '
                    'target only. Its UNRESOLVED status is not a confirmed error or known '
                    'domain fact. '
                    + ('Locate a source-supported alternative using historical and current '
                       'observations, then submit a bounded edit for host scoring even '
                       'when its correctness remains uncertain. If none can be located, '
                       'record an evidence limit rather than an executed alternative. '
                       if diagnosis.get('reversible_inspection_trial') else
                       'Record the named uncertainty and implement the selected change '
                       'under the explicit trial assumption; evaluate the uncertain outcome '
                       'after that change. Preserve concrete source constraints. '
                       if execution_intent is not None else
                       'Check the named uncertainty first; an isolated branch may then '
                       'test the alternative as a stated working assumption unless '
                       'source evidence contradicts it. ')
                    + 'Do not revert to another root cause or require the experiment '
                    'to be completed before writing its procedure.')
                causal_guidance += (
                    ' Hold non-target choices at the checkpoint values unless this '
                    'selected test directly requires a change. Do not turn a deferred '
                    'hypothesis into a prerequisite, constraint, or validation step. '
                    'Preserve the original request without importing another hypothesis\'s '
                    'interpretation of it. The generated candidate must only test the '
                    'selected decision; independent concerns stay deferred.')
        kit = SimpleNamespace(
            reviser_guidance=((REVERSIBLE_INSPECTION_POLICY
                               if diagnosis and diagnosis.get('reversible_inspection_trial') else
                               ISOLATED_EXECUTION_POLICY
                               if diagnosis and diagnosis.get('isolated_execution_trial') else '')
                              + "Use only the current Actor/Verifier evidence. Generate reusable "
                              "GUI procedures with Preconditions, Procedure and Validation. "
                              "Never include task answers, hidden evaluators or fixed coordinates."
                              + causal_guidance
                              + (('' if diagnosis.get('reversible_inspection_trial') else
                                  SKILL_TRIAL_DRAFTING_POLICY)
                                 + json.dumps(execution_intent, ensure_ascii=False)
                                 if execution_intent is not None else '')),
            load_saved_observation=lambda p: observation_blocks(json.loads(
                (Path(p) / 'observation.json').read_text())))
        cause = analyzer.ReviserAnalyzer(
            SkillRecordingModel(self.model, work, 'analyzer',
                                preserve_quotes=self._source_quotes(diagnosis)),
            kit, chunk_size=20).analyze(
            str(trajectory), instruction, str(work))
        if not cause.issues:
            raise ValueError("MMG2Skill analysis provided no repairable issue")
        existing = (io.load_skills_from_dir(previous['path'], 'current', instruction)
                    if previous else None)
        existing = existing or types.Skills('current', instruction)
        refs = [f"online_event:{event['iters']}:{event['kind']}" for event in events]
        recording_model = SkillRecordingModel(self.model, work, 'refiner', refs,
                                             cold_start=not existing.skills,
                                             evidence_events=events,
                                             build_config=self.config,
                                             preserve_quotes=self._source_quotes(diagnosis))
        if previous:
            previous_files = {}
            for name, digest in previous.get('files', {}).items():
                text = (Path(previous['path']) / name).read_text()
                if hashlib.sha256(text.encode()).hexdigest() != digest:
                    raise ValueError('Existing Skill resource integrity check failed')
                previous_files[name] = text
            recording_model.previous_files = previous_files
        revised = refiner.ReviserRefiner(
            recording_model, kit, include_tutorial_in_refine=False).refine(
                existing, cause, types.TutorialMaterial('current', instruction, 'html', ''),
                instruction)
        if recording_model.format_error is not None:
            # Native MMG catches model exceptions and returns the old Skills.
            # Preserve a structural rejection rather than treating that fallback
            # as a valid revision or an unexplained generation failure.
            raise recording_model.format_error
        if not revised.skills or revised is existing:
            status_path = work / 'refiner_status.json'
            if status_path.exists():
                status = json.loads(status_path.read_text())
                if status.get('error'):
                    raise ValueError('MMG2Skill refiner failed: ' + status['error'])
            recording_model.save_status('no_revised_skill')
            raise ValueError("MMG2Skill returned no revised skill")
        return self._normalize_revised(revised.skills, refs, work, recording_model)

    @staticmethod
    def _source_quotes(diagnosis):
        from mam.request_text_budget import evidence_quotes
        return evidence_quotes(diagnosis)

    def repair_format(self, failed_work, work):
        """Retry the same native Refiner request, not attribution or analysis.

        The rejected raw response and original request remain immutable. Only
        format feedback is added; content still has to pass the ordinary gate.
        """
        failed_work, work = Path(failed_work), Path(work)
        base_request = failed_work / 'refiner_base_request.json'
        request = json.loads((base_request if base_request.exists() else
                              failed_work / 'refiner_request.json').read_text())
        raw = json.loads((failed_work / 'refiner_raw.json').read_text())['response']
        feedback = json.loads((failed_work / 'format_rejection.json').read_text())
        refs = request['evidence_refs']
        work.mkdir(parents=True, exist_ok=True)
        atomic_json(work / 'format_revision_input.json', {
            'failed_work': str(failed_work), 'feedback': feedback,
            'attribution_repeated': False, 'analysis_repeated': False})
        messages = request['messages'] + [
            {'role': 'assistant', 'content': raw},
            {'role': 'user', 'content': (
                'The generated Skill failed structural validation. Return the full '
                'corrected Skill using the SAME supplied hypothesis and evidence. '
                'Repair the cited format defects; do not change the hypothesis, '
                'invent missing knowledge, or claim validation succeeded. Keep '
                'Applicability, Preconditions, Procedure and Validation as separate '
                'sibling ## headings under the # skill-name heading, without a '
                'Steps or Procedure wrapper around the other fields. Preserve '
                'the authorized execution scope and actual source constraints. '
                'This correction must still pass the independent content gate.\n'
                + json.dumps(feedback, ensure_ascii=False))}]
        evidence_path = failed_work / 'source_events.json'
        evidence_events = json.loads(evidence_path.read_text()) if evidence_path.exists() else None
        if evidence_events is not None:
            atomic_json(work / 'source_events.json', evidence_events)
            manifest = failed_work / 'source_evidence_manifest.json'
            if manifest.exists():
                atomic_json(work / 'source_evidence_manifest.json',
                            json.loads(manifest.read_text()))
        recording = SkillRecordingModel(self.model, work, 'refiner', refs,
                                        cold_start=request['cold_start'],
                                        evidence_events=evidence_events,
                                        build_config=self.config)
        response = recording.chat(messages, **request['parameters'])
        parser = self._module('anything2skill.parser.skill_extractor')
        skills = parser._parse_skills_markdown(response, {})
        if not skills:
            raise SkillFormatError('response', ['parseable skills'])
        return self._normalize_revised(skills, refs, work, recording)

    def _normalize_revised(self, skills, refs, work, recording_model):
        serializer = self._module('anything2skill.parser.skill_store')
        files = {}
        atomic_json(work / 'refiner_parsed.json', {'skills': [
            {'name': skill.name, 'description': skill.description,
             'content': skill.content, 'images': skill.images} for skill in skills]})
        normalized = []
        try:
            for skill in skills:
                if skill.images:
                    raise ValueError("V1 skills must be self-contained text")
                schema = normalize_skill(skill, refs)
                normalized.append(schema.to_dict())
                skill.content = schema.markdown()
                files[skill.name + '/SKILL.md'] = serializer._serialize_skill_md(skill)
                files[skill.name + '/SKILL.json'] = json.dumps(schema.to_dict(), indent=2) + '\n'
        except Exception as error:
            recording_model.save_status('rejected', error)
            raise
        atomic_json(work / 'refiner_normalized.json', {'skills': normalized})
        files.update(recording_model.resource_files)
        from mam.skill_bundle import validate_files
        validate_files('skill', files)
        recording_model.save_status('normalized')
        return files


class SkillRecordingModel:
    """Capture MMG responses before its parser or fallback can mask an error."""
    def __init__(self, model, work, stage, evidence_refs=(), cold_start=False,
                 evidence_events=None, build_config=None, preserve_quotes=()):
        self.model, self.work, self.stage = model, Path(work), stage
        self.evidence_refs, self.cold_start = list(evidence_refs), cold_start
        self.evidence_events = evidence_events
        self.format_error = None
        self.resource_files = {}
        self.previous_files = {}
        self.build_config = build_config
        self.preserve_quotes = preserve_quotes

    def save_status(self, status, error=None):
        atomic_json(self.work / (self.stage + '_status.json'), {
            'stage': self.stage, 'status': status, 'cold_start': self.cold_start,
            'error_type': type(error).__name__ if error else None,
            'error': str(error) if error else None,
            'missing_fields': getattr(error, 'missing', [])})

    def chat(self, messages, **kwargs):
        messages = [dict(message) for message in messages]
        if self.stage == 'refiner':
            from mam.skill_bundle import BUILD_CONTRACT, SkillBuildSandbox
            sandbox = SkillBuildSandbox(getattr(self.build_config, 'skill_tool_roots', ()))
            # Keep the native request for format-only retries; the actual request
            # below additionally contains all archived text and image evidence.
            atomic_json(self.work / 'refiner_base_request.json', {
                'messages': messages, 'parameters': kwargs,
                'cold_start': self.cold_start, 'evidence_refs': self.evidence_refs})
            messages[0]['content'] += (
                '\nOnline adapter output contract: each skill must contain meaningful '
                'Applicability, Preconditions, Procedure, and Validation sections. '
                'Use sibling ## headings for those four sections under # skill-name; '
                'do not nest them under a Steps or Procedure wrapper. '
                'Write an executable procedure, not a paraphrase of the root cause. '
                'For each step needed to fix the diagnosed failure, specify the available '
                'interface or tool, the concrete action, the observable record or changed '
                'state it produces, and the condition for proceeding, revising, or stopping. '
                + (SKILL_EXECUTION_EFFICIENCY if getattr(
                    self.build_config, 'skill_execution_efficiency_enabled', False)
                   else '') +
                'Do not fabricate capabilities, tutorial details, coordinates, or task answers. '
                'If a required fact is unknown, make checking it a prerequisite, and keep '
                'success unverified until observed. '
                + ('For this first online version, Current Skills is intentionally empty. '
                   'Override the tutorial-only new-skill restriction: derive a reusable '
                   'diagnostic or corrective procedure from the supplied trajectory root '
                   'cause and visible evidence. No tutorial content is supplied; do not '
                   'claim its missing details. If evidence cannot support any procedure, '
                   'explicitly decline rather than inventing one.' if self.cold_start else
                   'Preserve existing applicable procedures while revising the evidenced failure.'))
            messages[0]['content'] += BUILD_CONTRACT + '\nBuild environment: ' + json.dumps(
                sandbox.describe(), ensure_ascii=False)
            if self.previous_files:
                messages[0]['content'] += (
                    '\nExisting portable bundle, including resource implementations. '
                    'Return the complete updated resource map when using JSON resources:\n'
                    + json.dumps(self.previous_files, ensure_ascii=False))
            if self.evidence_events is not None:
                user_index = next((index for index, message in enumerate(messages)
                                   if message['role'] == 'user'), None)
                if user_index is None:
                    raise ValueError('Refiner request has no user message for evidence')
                content = messages[user_index]['content']
                if isinstance(content, str):
                    content = [{'type': 'text', 'text': content}]
                messages[user_index]['content'] = list(content) + skill_evidence_blocks(
                    self.evidence_events)
        # The upstream analyzer already records requests with images redacted.
        def sanitized(value):
            if isinstance(value, dict):
                return {key: '<image omitted>' if key == 'image_url' else sanitized(item)
                        for key, item in value.items()}
            if isinstance(value, list):
                return [sanitized(item) for item in value]
            return value
        from mam.request_text_budget import DEFAULT_MAX_TEXT_CHARS, fit_request_text, text_size
        full_messages = messages
        if text_size(full_messages) > DEFAULT_MAX_TEXT_CHARS:
            atomic_json(self.work / (self.stage + '_full_request.json'), {
                'messages': sanitized(full_messages), 'parameters': kwargs,
                'cold_start': self.cold_start, 'evidence_refs': self.evidence_refs})
        messages, packing = fit_request_text(messages, quotes=self.preserve_quotes)
        atomic_json(self.work / (self.stage + '_request_packing.json'), packing)
        atomic_json(self.work / (self.stage + '_request.json'), {
            'messages': sanitized(messages), 'parameters': kwargs,
            'cold_start': self.cold_start, 'evidence_refs': self.evidence_refs})
        try:
            kwargs.setdefault('role', 'mam_skill_' + self.stage)
            raw = self.model.chat(messages, **kwargs)
            atomic_json(self.work / (self.stage + '_raw.json'), {'response': raw})
            if self.stage == 'refiner':
                attempts = max(1, getattr(self.build_config, 'max_evolutions', 3))
                for attempt in range(attempts):
                    build_work = self.work / 'resource_build' / str(attempt + 1)
                    try:
                        resources, checks = sandbox.unpack(raw)
                        build_report = sandbox.check(resources, checks, build_work)
                        if build_report['passed']:
                            self.resource_files = resources
                            atomic_json(self.work / 'resource_manifest.json', {
                                'files': {name: hashlib.sha256(text.encode()).hexdigest()
                                          for name, text in resources.items()},
                                'build_report': str(build_work / 'report.json'),
                                'task_correctness_verified': False})
                            break
                    except json.JSONDecodeError:
                        raise
                    except (ValueError, KeyError, TypeError) as error:
                        build_report = {'passed': False, 'error': str(error),
                                        'task_correctness_verified': False}
                        atomic_json(build_work / 'report.json', build_report)
                    if attempt + 1 == attempts:
                        raise SkillFormatError('bundle', ['resource build: ' + json.dumps(build_report)])
                    messages = messages + [
                        {'role': 'assistant', 'content': raw},
                        {'role': 'user', 'content': 'The helper bundle failed actual isolated checks. '
                         'Revise the SAME Skill and resources using this output; return the full '
                         'bundle. Do not change task answers or claim task success.\n'
                         + json.dumps(build_report, ensure_ascii=False)}]
                    raw = self.model.chat(messages, **kwargs)
                    atomic_json(build_work / 'revision_raw.json', {'response': raw})
                atomic_json(self.work / 'refiner_raw.json', {'response': raw})
            response = (json_to_markdown(raw, self.evidence_refs)
                        if self.stage == 'refiner' else raw)
            atomic_json(self.work / (self.stage + '_adapted.json'), {'response': response})
            return response
        except Exception as error:
            if self.stage == 'refiner' and isinstance(error, (SkillFormatError, json.JSONDecodeError)):
                self.format_error = (error if isinstance(error, SkillFormatError) else
                                     SkillFormatError('response', ['valid JSON: ' + str(error)]))
            self.save_status('model_or_format_error', error)
            if self.format_error is error:
                raise
            if self.format_error is not None:
                raise self.format_error from error
            raise


class InsufficientMemoryEvidence(ValueError):
    """The source supports no reusable knowledge correction for this diagnosis."""


class MemoryAdapter:
    def __init__(self, model):
        self.model = model

    def revise(self, instruction, diagnosis, events, previous):
        from mam.attribution import selected_generation_diagnosis
        from mam.trial_execution import ISOLATED_EXECUTION_POLICY, REVERSIBLE_INSPECTION_POLICY
        diagnosis = selected_generation_diagnosis(diagnosis)
        trial_scope = (
            'This is a candidate trial admitted by the first-stage analysis. Generate a '
            'conditional reusable lesson implementing that working premise; do not repeat '
            'root-cause selection or veto the trial merely because its behavior or score '
            'effect has not yet been tested. Preserve actual source constraints and unresolved '
            'facts, and state how the candidate could be falsified. Never promote the premise '
            'to a universally proven rule or manufacture a missing observation. '
            if diagnosis.get('candidate_trial') else '')
        if diagnosis.get('selected_hypothesis'):
            trial_scope += (
                'Use selected_hypothesis as the sole candidate target. Other hypotheses '
                'inside the original attribution are deferred. Preserve UNRESOLVED status '
                'and its named unknowns; a conditional lesson must not assert their values. ')
        value = self.model.json(
            (REVERSIBLE_INSPECTION_POLICY if diagnosis.get('reversible_inspection_trial') else
             ISOLATED_EXECUTION_POLICY if diagnosis.get('isolated_execution_trial') else '')
            + trial_scope + "Write a reusable memory correction justified by the supplied evidence. "
            "Identify the source-defined mechanism behind the classified attribution before "
            "writing advice: what determines the disputed outcome, what each source proves, "
            "and which plausible competing assumption differs from exact source text. "
            "Do not claim the candidate made that mistake unless the trajectory shows it. "
            "Preserve existing "
            "applicable lessons. The lesson must state a transferable causal distinction and "
            "its applicability boundary; procedure and checks must apply and test that "
            "distinction. Use the conclusions classified as memory in the diagnosis; do "
            "not turn a procedural finding into business knowledge. When the diagnosis "
            "corrects a decision premise but the exact field "
            "value remains unproved, teach the conditional distinction and preserve that "
            "uncertainty; do not prescribe a field answer. A generic reminder to inspect "
            "documents, verify facts, or copy no "
            "example is insufficient as the main lesson. If the evidence supports only an "
            "inspection procedure or a missing fact, do not invent domain knowledge; return "
            "status:'insufficient_knowledge_evidence' with reason:string. Do not store task "
            "answers, evaluator knowledge, personal details, or one-case constants. "
            "Copy source_basis as literal source substrings without decorative quote wrappers; "
            "preserve any transport escaping, or quote a shorter meaningful literal span. "
            "Otherwise return status:'ready' and schema: name:string, applicability:string, "
            "lesson:string, causal_model:string contrasting the supported and mistaken "
            "mechanisms, source_basis:list[string] of exact quotes from supplied events, "
            "boundary:string describing when the lesson would not apply, "
            "predicted_change:string describing an observable future decision difference, "
            "procedure:list[string], checks:list[string], avoid:list[string].",
            {"instruction": instruction, "diagnosis": diagnosis, "events": events,
             "previous": previous}, 'mam_memory')
        if value.get('status') == 'insufficient_knowledge_evidence':
            raise InsufficientMemoryEvidence(
                'Memory evidence insufficient: ' + str(value.get('reason', '')))
        for field in ('name', 'applicability', 'lesson', 'causal_model',
                      'boundary', 'predicted_change'):
            if not isinstance(value.get(field), str) or not value[field].strip():
                raise ValueError("Missing memory field: " + field)
        for field in ('source_basis', 'procedure', 'checks', 'avoid'):
            items = value.get(field)
            if not isinstance(items, list) or not items or not all(
                    isinstance(x, str) and x.strip() for x in items):
                raise ValueError("Invalid memory field: " + field)
        def observed_strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for item in value.values():
                    yield from observed_strings(item)
            elif isinstance(value, list):
                for item in value:
                    yield from observed_strings(item)

        # Verifier conclusions are hypotheses, not primary support for a saved
        # knowledge claim. Anchor Memory quotes in observed source content.
        evidence_fields = ('stdout', 'observation', 'investigation_observations',
                           'text', 'content')
        observed_text = '\n'.join(observed_strings([instruction, [
            event[field] for event in events for field in evidence_fields
            if field in event]]))
        # Observed tool JSON may quote a source using escaped text. Accept that
        # exact transport representation too; this does not invent a source.
        # A model may copy rendered text without its Markdown bold delimiters.
        # Recover the exact original span; do not accept paraphrases or change
        # words, punctuation, or numbers to make a quotation pass.
        format_repairs = []
        bold_delimiters = set()
        for match in re.finditer(r'\*\*(?=\S)([^*\n]*\S)\*\*', observed_text):
            bold_delimiters.update((match.start(), match.start() + 1,
                                    match.end() - 2, match.end() - 1))
        offsets = [i for i in range(len(observed_text)) if i not in bold_delimiters]
        rendered = ''.join(observed_text[i] for i in offsets)
        for index, quote in enumerate(value['source_basis']):
            if len(quote) < 8:
                raise ValueError('Memory source_basis contains an unsupported quote')
            if quote in observed_text or json.dumps(quote, ensure_ascii=False)[1:-1] in observed_text:
                continue
            start = rendered.find(quote)
            if start < 0 or rendered.find(quote, start + 1) >= 0:
                raise ValueError('Memory source_basis contains an unsupported quote')
            literal = observed_text[offsets[start]:offsets[start + len(quote) - 1] + 1]
            value['source_basis'][index] = literal
            format_repairs.append({'rendered_quote': quote, 'literal_source_quote': literal})
        if format_repairs:
            value['source_quote_format_repairs'] = format_repairs
        return {"MEMORY.json": json.dumps(value, indent=2, ensure_ascii=False) + '\n'}


class GuestInstaller:
    """Reuse RSI transport only for new, MAM-owned immutable component paths."""
    def __init__(self, vm, store):
        self.vm, self.store = vm, store

    def install(self, record):
        from explore.commit import push_dir
        home = self.vm.run_command('printf "%s" "$HOME"', timeout=30).strip()
        if not re.fullmatch(r'/[A-Za-z0-9_./-]+', home) or '..' in Path(home).parts:
            raise ValueError("Cannot determine safe guest component directory")
        guest = home + '/.mam/versions/' + record['version']
        self.store.content(record)
        if not push_dir(self.vm, record['path'], guest):
            raise RuntimeError("MAM component transport failed")
        for name, digest in record['files'].items():
            fetched = self.vm.fetch_file(guest + '/' + name)
            data = fetched[0] if isinstance(fetched, tuple) else fetched
            if not data or hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError("Guest component integrity verification failed")
        return {"guest_path": guest, "verified": True}


class HarnessAdapter:
    def evolve(self, *args, **kwargs):
        raise NotImplementedError("Harness evolution is reserved for a later MAM version")
