"""Event-driven online evolution, with per-task component isolation."""
from collections import deque
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
import time

from mam.adapters import (EvidenceAdapter, GuestInstaller, InsufficientMemoryEvidence,
                          MemoryAdapter, ModelAdapter, SkillAdapter)
from mam.action_evidence import ActionEvidenceRecorder
from mam.budget import BudgetController
from mam.field_evidence import FieldEvidenceChecker
from mam.monitor import OnlineMonitor
from mam.memory_library import index_memories
from mam.progress import program_identity
from mam.repair_evidence import captured_changes, repair_candidate, recorded_change
from mam.seed_skills import SeedSkillRetriever
from mam.skill_matching import match_skill
from mam.store import VersionStore, atomic_json
from mam.skill_schema import SkillFormatError
from mam.types import Decision, Diagnosis
from core.run_budget import budget_cleanup


class Controller:
    def __init__(self, instruction, vm, actor_config, root, config,
                 model=None, evidence=None, skill=None, installer=None,
                 offline_validation_only=False):
        self.instruction, self.config = instruction, config
        self.actor_config = actor_config
        self.store = VersionStore(root)
        self.monitor = OnlineMonitor(config)
        self.budget = BudgetController(config)
        self.model = model or ModelAdapter(config.model or actor_config.model,
                                           actor_config, self.budget)
        if model is None and config.attribution_mode != 'legacy':
            from mam.expert_attribution import ExpertAttributionAdapter
            self.model = ExpertAttributionAdapter(
                config.model or actor_config.model, actor_config, self.budget,
                settings=config, archive_root=self.store.root / 'expert_attribution')
        self.evidence = evidence or EvidenceAdapter(config)
        self.memory = MemoryAdapter(self.model)
        self.skill = skill or SkillAdapter(config, self.model)
        self.installer = installer or GuestInstaller(vm, self.store)
        self.action_evidence = ActionEvidenceRecorder(self.store.root, vm)
        self.last_action_image_paths = []
        self.events = deque(maxlen=config.evidence_window)
        self.verification_history = deque(maxlen=config.evidence_window)
        self.diagnosis_history = deque(maxlen=config.evidence_window)
        self.diagnosed_reports = set()
        self.action_sequence = 0
        self.activated_versions = set()
        self.delivered_versions = set()
        self.pending = None
        self.last_iters = 0
        self.segment = -1
        self.max_resumes = actor_config.max_resumes
        self.activation_iters = {}
        self.offline_validation_only = offline_validation_only
        self.progress = None
        self.seed_retriever = SeedSkillRetriever(
            config.seed_roots, config.seed_min_score, config.seed_top_k)
        self.seed_candidates = (self.seed_retriever.retrieve(instruction)
                                if config.seed_library_enabled else [])
        self.seed_loaded = False
        self.initial_memory_attempted = False
        self.initial_memory_delivered_roles = set()
        self.field_evidence = FieldEvidenceChecker()
        self.last_rejected_evidence = []
        self.violation_counts = {}
        self.violation_last_iters = {}
        self.violation_repair_identities = {}
        self.violation_actions = []
        self.observation_sequence = 0
        self.uncertainty_reports = {}
        self.post_score_history = []
        self.post_score_events = None
        self.candidate_validation_history = []
        self.isolated_trial_execution = False
        self.pending_direct_trial = None
        self.pending_actor_trial = None
        self.post_score_selection = None
        self.post_score_analysis_only = False
        if config.trigger_policy in {'goal', 'event'}:
            from mam.progress import ProgressTracker
            self.progress = ProgressTracker(instruction, config, self.store.root,
                                            self.model, self.budget)

    @budget_cleanup
    def _activate(self, candidate, previous, event_kind="local_gate_passed_and_loaded",
                  pending_behavior=True):
        self.store.activate(candidate)
        if pending_behavior:
            self.budget.candidate_activations += 1
            self.activated_versions.add(candidate['version'])
        if pending_behavior:
            self.pending = (candidate, previous)
        self.monitor.failures = 0
        self.monitor.signatures.clear()
        self.store.event({"kind": event_kind,
                          "version": candidate['version'], "layer": candidate['layer'],
                          "iters": self.last_iters,
                          "behavior_confirmed": not pending_behavior,
                          "pending_behavior_validation": pending_behavior})

    def _promote_after_confirmation(self, record):
        if not self.config.promote_enabled:
            self.store.event({"kind": "skill_promotion_skipped",
                              "version": record["version"], "layer": record["layer"],
                              "reason": "promotion_disabled"})
            return
        if not self.config.promote_after_behavior_confirmation:
            self.store.event({"kind": "skill_promotion_skipped",
                              "version": record["version"], "layer": record["layer"],
                              "reason": "behavior_confirmation_required"})
            return
        try:
            target = self.store.promote(record, self.config.promote_root)
            self.store.event({"kind": "skill_promoted", "version": record["version"],
                              "layer": record["layer"], "destination": str(target),
                              "source": "existing_verifier_behavior_confirmation"})
        except Exception as error:
            self.store.event({"kind": "skill_promotion_error",
                              "version": record["version"], "layer": record["layer"],
                              "error_type": type(error).__name__, "error": str(error)})

    def feedback(self):
        from mam.skill_bundle import skill_context
        blocks = []
        for layer, record in self.store.active().items():
            if record:
                blocks.append(f"MAM active {layer} version {record['version']} "
                              f"(guest: {record['receipt']['guest_path']}). "
                              "Apply only when its preconditions match; preserve user constraints.\n" +
                              json.dumps(skill_context(self.store.content(record))
                                         if layer == 'skill' else self.store.content(record),
                                         ensure_ascii=False))
        return '\n\n'.join(blocks)

    def verification_context(self):
        """Offer captured facts to the existing Verifier as investigation leads."""
        context = self.action_evidence.verification_context()
        self.store.event({"kind": "verifier_action_evidence_supplied",
                          "iters": self.last_iters,
                          "action_event_ids": [row['action_event_id']
                                               for row in self.action_evidence.recent],
                          "context_chars": len(context),
                          "completion_proof": False, "additional_model_calls": 0})
        return context + self.verifier_component_context()

    def verifier_component_context(self):
        """Share active reusable knowledge and procedures with the original Verifier."""
        context = self.verifier_memory_context()
        record = self.store.active()['skill']
        if record:
            context += ('\n\nMAM active skill version ' + record['version'] +
                        '\nReusable procedure for independent investigation. Apply only '
                        'where its preconditions match the original task and observed '
                        'sources. It is not completion evidence, a binding task requirement, '
                        'or an instruction to accept the candidate. You retain the final judgment.\n' +
                        json.dumps(self.store.content(record), ensure_ascii=False))
        return context

    def verifier_memory_context(self):
        """Share active knowledge, never an instruction to accept a candidate."""
        record = self.store.active()['memory']
        if not record:
            return ''
        return ('\n\nMAM active memory version ' + record['version'] +
                '\nReusable learned guidance for your independent investigation. '
                'Apply only when its preconditions match the task and source evidence. '
                'It is not candidate evidence or a binding field definition, and does '
                'not prescribe a task verdict. You retain the final judgment.\n' +
                json.dumps(self.store.content(record), ensure_ascii=False))

    @staticmethod
    def _uncertain_issues(event):
        """Conservative identity from the Verifier; an issue ID alone cannot merge claims."""
        def norm(value):
            return ' '.join(str(value or '').split()).casefold()

        alignment = event.get('requirement_evidence')
        rows = alignment.get('requirements', []) if isinstance(alignment, dict) else []
        rows = rows if isinstance(rows, list) else []
        issues = {
            ('requirement', norm(row.get('instruction_quote')), norm(row.get('target')),
             norm(row.get('property')))
            for row in rows if isinstance(row, dict) and row.get('status') == 'UNKNOWN'
            and norm(row.get('target')) and norm(row.get('property'))}
        if issues:
            return issues
        for row in event.get('items') or []:
            if isinstance(row, (list, tuple)) and len(row) == 3:
                req, status, _ = row
                if status == 'could-not-confirm' and norm(req):
                    issues.add(('item', norm(req)))
        if not issues:
            # Free-form doubts are candidates for semantic comparison by the
            # original router, not proof that two questions are the same.
            doubt = norm(event.get('doubts') or event.get('findings'))
            if doubt:
                issues.add(('report', doubt))
        return issues

    def _review_uncertainty(self, event):
        """Allow causal analysis after a new observation, not after a raw check count."""
        from mam.verifier_policy import observation_payload
        issues = self._uncertain_issues(event)
        observations = []
        for row in self.events:
            if (row['kind'] == 'program' and row.get('exit_code') == 0
                    and not row.get('infra_fail') and str(row.get('stdout', '')).strip()):
                observations.append((row, str(row['stdout'])))
            elif row['kind'] == 'look' and row.get('image_paths'):
                observations.append((row, json.dumps([
                    observation_payload(row.get('observation', '')), row['image_paths']])))
            elif row['kind'] == 'verification':
                for text in row.get('investigation_observations', []):
                    if isinstance(text, str) and text.strip():
                        observations.append((row, text))
        observed = {hashlib.sha256(text.encode()).hexdigest(): (row, text)
                    for row, text in observations}
        ready = []
        reports = {}
        for issue in issues:
            previous = self.uncertainty_reports.get(issue)
            if previous is None and issue[0] == 'report':
                # Free-form reports can rephrase the same doubt. The existing
                # router must confirm identity and relevance before any learning.
                previous = next((value for key, value in self.uncertainty_reports.items()
                                 if key[0] == 'report'), None)
            novel = set(observed) - previous['observed'] if previous else set()
            if novel:
                supplements = [{'kind': observed[key][0]['kind'],
                                'iters': observed[key][0]['iters'],
                                'action_event_id': observed[key][0].get('action_event_id'),
                                'observation': observed[key][1]}
                               for key in sorted(novel)]
                ready.append({'issue': list(issue),
                              'previous_report': previous['report'],
                              'supplemental_observations': supplements})
            reports[issue] = {'observed': set(observed) | (previous['observed'] if previous else set()),
                             'report': event}
        self.uncertainty_reports = reports
        if ready:
            self.store.event({'kind': 'uncertainty_after_investigation',
                              'iters': self.last_iters, 'issues': ready,
                              'supplement_relevance': 'for_root_cause_model_to_assess',
                              'failed_repair_count_increment': 0,
                              'verdict': 'unverified'})
        return ready

    def _diagnosis_events(self):
        if self.post_score_events is not None:
            return self.post_score_events
        # Retain earlier inspections even when a long sequence of actions has
        # displaced them from the action window. Reports remain separate facts.
        recent = list(self.events)
        reports = [row for row in self.verification_history if row not in recent]
        return sorted(reports + recent, key=lambda row: row['iters'])

    def _model_diagnosis_events(self):
        """Bound model-facing observations while retaining full events for anchoring.

        A guest command may print an attachment or encoded blob of several megabytes.
        Such output must not prevent the attribution and candidate models from running.
        The original event stream remains available to deterministic evidence checks.
        """
        def shorten(value, limit):
            if isinstance(value, str) and len(value) > limit:
                head = (limit * 3) // 4
                tail = limit - head
                omitted = len(value) - head - tail
                return (value[:head] + f'\n[... {omitted} characters omitted from model input ...]\n'
                        + value[-tail:])
            if isinstance(value, list):
                return [shorten(item, limit) for item in value]
            if isinstance(value, dict):
                return {key: shorten(item, limit) for key, item in value.items()}
            return value

        events = self._diagnosis_events()
        compact = [shorten(event, 48000) for event in events]
        if len(json.dumps(compact, ensure_ascii=False)) > 700000:
            compact = [shorten(event, 16000) for event in events]
        return compact

    def _skill_generation_events(self):
        """Use the archived execution, not the short attribution prompt window."""
        if self.post_score_events is not None:
            return self.post_score_events
        return self.post_score_history or self._diagnosis_events()

    def review_score(self, score, remaining, *, selection=None, analysis_only=False):
        """Review a new aggregate outcome without relabeling any Verifier report."""
        import math
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Aggregate score must be a finite number between zero and one')
        if not self.config.post_score_diagnosis_enabled or score >= self.config.post_score_threshold:
            return Decision().as_dict()
        previous_selection = self.post_score_selection
        previous_analysis_only = self.post_score_analysis_only
        self.post_score_selection = selection
        self.post_score_analysis_only = analysis_only
        self.post_score_events = list(self.post_score_history)
        try:
            return self(dict(kind='post_score_failure', iters=self.last_iters,
                             remaining=remaining,
                             external_aggregate_feedback=(
                                 'This completed attempt did not reach the configured external evaluation target. '
                                 'No item-level feedback, expected answer or target configuration '
                                 'is supplied. Historical Verifier judgments remain unchanged. '
                                 'Locate any supported consequential failure from the original '
                                 'task and actual execution evidence; a low score does not identify '
                                 'a wrong field or establish a Memory/Skill defect.')))
        finally:
            self.post_score_events = None
            self.post_score_selection = previous_selection
            self.post_score_analysis_only = previous_analysis_only

    def _supported_shared_method(self, diagnosis, events):
        """Accept a cross-report component hypothesis only with evidence from each report."""
        if (diagnosis.reusable_layer not in {'memory', 'skill'}
                or not diagnosis.reusable_hypothesis.strip()):
            return False, []
        report_iters = list(dict.fromkeys(
            value for value in diagnosis.supporting_report_iters
            if type(value) is int))
        if len(report_iters) < 2:
            return False, []
        reports = {event['iters']: event for event in events
                   if event.get('kind') == 'verification'
                   and event.get('verdict') == 'wrong'}
        if any(iters not in reports for iters in report_iters):
            return False, []

        def flatten(value):
            if isinstance(value, str):
                return value
            if isinstance(value, dict):
                return '\n'.join(flatten(item) for item in value.values())
            if isinstance(value, (list, tuple)):
                return '\n'.join(flatten(item) for item in value)
            return str(value)

        quotes = [quote for quote in diagnosis.evidence if isinstance(quote, str)]
        covered = []
        for iters in report_iters:
            report_text = flatten(reports[iters])
            if not any(len(quote.strip()) >= 8 and quote.strip() in report_text
                       for quote in quotes):
                return False, []
            covered.append(iters)
        return True, covered

    def _diagnosis_key(self, event):
        report = {key: event.get(key) for key in
                  ('verdict', 'findings', 'items', 'doubts', 'requirement_evidence')}
        digest = hashlib.sha256(json.dumps(report, sort_keys=True,
                               default=str).encode()).hexdigest()
        return digest, self.action_sequence

    def _evidence_violation_feedback(self, alignment):
        """Explain a confirmed requirement violation before root-cause repair."""
        rows = [row for row in alignment.get('requirements', [])
                if row.get('status') == 'VIOLATED']
        lines = [
            'The Verifier reported a requirement violation.',
            'This is a real failure signal, not an UNKNOWN evidence gap.',
            'Do not use the official score or invent a replacement value.',
        ]
        for index, row in enumerate(rows[:8], 1):
            lines.extend([
                '',
                f'VIOLATED REQUIREMENT {index}: {row.get("instruction_quote", "<missing>")}',
                f'- Target checked: {row.get("target", "<missing>")}',
                f'- Required property: {row.get("property", "<missing>")}',
                f'- Observed contradiction: {row.get("reason", "<missing>")}',
            ])
            evidence = [str(item.get('quote')) for item in row.get('evidence', [])
                        if isinstance(item, dict) and item.get('quote')]
            if evidence:
                lines.append('- Direct evidence: ' + ' | '.join(evidence[:3]))
            if row.get('next_check'):
                lines.append('- Suggested repair check: ' + str(row['next_check']))
        lines.extend([
            '',
            'MAM will now analyze the cause. Repair the observed requirement, not an '
            'unrelated task detail, and verify the same target again afterward.',
        ])
        return '\n'.join(lines)

    def _record_direct_violation(self, alignment, iters):
        """Count completed, distinct repair candidates followed by another WRONG.

        The mechanical record cannot establish that a program targeted the goal.
        Goal/event policy additionally requires its semantic evidence mapping.
        """
        rows = [row for row in alignment.get('requirements', [])
                if row.get('status') == 'VIOLATED']
        ready = False
        # Track each defect independently: adding/removing an unrelated violated
        # row must not reset another row's repair history. Only the Verifier may
        # supply a stable issue ID; absent one, retain exact target/property keys.
        keys = set()
        for row in rows:
            quote = str(row.get('instruction_quote', ''))
            issue = row.get('issue_id')
            # An ID cannot merge different objects or failed properties.
            target, prop = str(row.get('target', '')).strip(), str(row.get('property', '')).strip()
            key = (quote, target, prop, issue.strip() if isinstance(issue, str) else '')
            if key in keys:
                continue
            keys.add(key)
            previous = self.violation_last_iters.get(key)
            prior_identities = self.violation_repair_identities.setdefault(key, set())
            identity = next((identity for sequence, identity in self.violation_actions
                             if previous is not None and sequence > previous
                             and identity not in prior_identities), None)
            count = self.violation_counts.get(key, 0)
            if identity is not None:
                prior_identities.add(identity)
                count += 1
            self.violation_counts[key] = count
            self.violation_last_iters[key] = self.observation_sequence
            ready |= count >= 2
            self.store.event({
                'kind': 'requirement_violation_attempt',
                'iters': int(iters),
                'goal_key': [list(key)],
                'failed_repair_count': count,
                'distinct_repair_action': identity is not None,
                'repair_link_to_goal_semantically_confirmed': False,
                'repeated_failure_candidate_ready': count >= 2,
                'semantic_mapping_required_to_certify_repair': self.progress is not None,
                'failed_repair_threshold_required_for_diagnosis': False,
            })
        return ready

    @staticmethod
    def _observed_file_change(record):
        if not record:
            return False
        for path in record.get('candidate_paths', []):
            before = record.get('before', {}).get(path, {})
            after = record.get('after', {}).get(path, {})
            if before.get('exists') != after.get('exists') and (
                    before.get('exists') is not None and after.get('exists') is not None):
                return True
            if before.get('sha256') and after.get('sha256') and before['sha256'] != after['sha256']:
                return True
        return False

    def _load_seed_skill(self):
        if self.seed_loaded or not self.config.seed_library_enabled:
            return ""
        self.seed_loaded = True
        candidates = self.seed_candidates
        if not candidates:
            self.store.event({"kind": "seed_retrieval_no_match",
                              "instruction": self.instruction})
            return ""
        self.store.event({"kind": "seed_retrieval",
                          "candidate_count": len(candidates),
                          "candidates": self.seed_retriever.serialize_candidates(candidates)})
        selected = candidates[0]
        review = {"accepted": True, "reason": "deterministic retrieval only"}
        if self.config.seed_review_required:
            try:
                review = self.model.json(
                    "Review external GUI Skill applicability for the current task. "
                    "Choose one candidate only if its application, prerequisites and "
                    "workflow plausibly match the instruction. Read the supplied SOP bodies, "
                    "not just their names or shared words. Do not invent missing "
                    "requirements. Schema: accepted:boolean, candidate_path:string or "
                    "empty, reason:string, missing_prerequisites:list[string].",
                    {"instruction": self.instruction,
                     "candidates": self.seed_retriever.serialize_candidates(candidates, include_text=True)},
                    "mam_seed_review")
                wanted = review.get("candidate_path", "")
                selected = next((item for item in candidates if item.path == wanted), None)
                if not review.get("accepted") or selected is None:
                    self.store.event({"kind": "seed_rejected", "review": review,
                                      "candidates": self.seed_retriever.serialize_candidates(candidates)})
                    return ""
            except Exception as error:
                self.store.event({"kind": "seed_review_error", "error_type": type(error).__name__,
                                  "error": str(error)})
                return ""
        files = {selected.name + "/SKILL.md": selected.text}
        record = self.store.candidate("skill", files, {
            "source": selected.source, "source_path": selected.path,
            "source_sha256": selected.sha256, "retrieval_score": selected.score,
            "review": review, "seed": True})
        record["receipt"] = self.installer.install(record)
        # A reviewed seed is initial context, not an unproven online mutation.
        # Only candidates generated after a failure enter pending behavior validation.
        self._activate(record, None, event_kind="seed_skill_loaded_and_active",
                       pending_behavior=False)
        self.store.event({"kind": "seed_skill_loaded", "version": record["version"],
                          "source": selected.source, "source_path": selected.path,
                          "source_sha256": selected.sha256, "score": selected.score,
                          "review": review, "candidate_count": len(candidates)})
        return self.feedback()

    def _load_initial_memory(self):
        """Select existing knowledge before failure; this is not an evolution event."""
        if (self.initial_memory_attempted or not self.config.memory_enabled
                or not self.config.memory_library_roots):
            return
        self.initial_memory_attempted = True
        if self.store.active()['memory']:
            return
        try:
            entries = index_memories(self.config.memory_library_roots)
            if not entries:
                self.store.event({'kind': 'initial_memory_no_candidates', 'iters': self.last_iters})
                return
            review = self.model.json(
                'Select an existing reusable Memory for the original task, before execution. '
                'This is knowledge retrieval, not root-cause analysis or task verification. '
                'Compare each actual Memory body, domain, applicability and boundaries with the task. '
                'Choose none when no entry is relevant; do not match only on generic words such as '
                'document or checklist. Selection does not establish that its conditions hold: '
                'the Actor and Verifier must check them against the task sources. Do not invent '
                'facts, rewrite the Memory, prescribe field values, or declare task success. '
                'Return accepted:boolean, candidate_path:string, reason:string, '
                'memory_evidence:list of exact quotations from the selected Memory body. '
                'Choose at most one of the supplied paths; use empty path and quotations for none.',
                {'instruction': self.instruction,
                 'candidates': [entry.for_review() for entry in entries]},
                'mam_initial_memory_retrieval')
            selected = next((entry for entry in entries
                             if entry.path == review.get('candidate_path')), None)
            quotes = review.get('memory_evidence', [])
            grounded = (isinstance(quotes, list) and any(
                isinstance(quote, str) and len(quote.strip()) >= 8
                and quote.strip() in selected.text for quote in quotes)) if selected else False
            accepted = review.get('accepted') is True and selected is not None and grounded
            self.store.event({'kind': 'initial_memory_retrieval', 'iters': self.last_iters,
                              'candidate_count': len(entries), 'review': review,
                              'accepted': accepted, 'new_content_generated': False,
                              'task_verdict': None})
            if not accepted:
                return
            record = self.store.candidate('memory', {'MEMORY.txt': selected.text}, {
                'initial_reuse': True, 'new_content_generated': False,
                'source_path': selected.path, 'source_sha256': selected.sha256,
                'provenance': selected.provenance, 'review': review})
            if self.offline_validation_only:
                self.store.event({'kind': 'offline_initial_memory_validated',
                                  'version': record['version'], 'installed': False,
                                  'behavior_confirmed': False})
                return
            record['receipt'] = self.installer.install(record)
            self.store.activate(record)
            self.budget.initial_memory_reuses += 1
            self.store.event({'kind': 'initial_memory_loaded', 'iters': self.last_iters,
                              'version': record['version'], 'source_path': selected.path,
                              'source_sha256': selected.sha256,
                              'new_content_generated': False, 'behavior_confirmed': False,
                              'pending_behavior_validation': False})
        except Exception as error:
            self.store.event({'kind': 'initial_memory_retrieval_error', 'iters': self.last_iters,
                              'error_type': type(error).__name__, 'error': str(error)})

    def _rollback(self, reason):
        if not self.pending:
            return ''
        record, previous = self.pending
        active = self.store.active()
        active[record['layer']] = previous
        atomic_json(self.store.registry, active)
        self.pending = None
        self.store.event({"kind": "rollback", "version": record['version'],
                          "reason": reason, "iters": self.last_iters,
                          "scope": "component_pointer_only",
                          "environment_rollback": "not_performed"})
        return (f"MAM version {record['version']} was rolled back: {reason}. "
                "Do not use that component further.\n" + self.feedback())

    def _gate(self, files, diagnosis, *, isolated_trial=False, execution_guidance=None,
              reversible_inspection=False):
        from mam.attribution import selected_generation_diagnosis
        from mam.trial_execution import (EFFECT_PROBE_SCHEMA, ISOLATED_EXECUTION_POLICY,
                                         REVERSIBLE_INSPECTION_POLICY,
                                         REVERSIBLE_CONTRACT_SCHEMA,
                                         validate_reversible_execution_contract,
                                         validate_effect_probe)
        if isolated_trial and reversible_inspection:
            raise ValueError('Select concrete execution or evidence-led inspection, not both')
        started = time.monotonic()
        try:
            memory_scope = (
                "For a Memory candidate, require a source-grounded causal distinction "
                "between the supported mechanism and a plausible alternative, exact source "
                "basis, a real applicability boundary, and a predicted change in how future "
                "evidence will be interpreted. Reject a candidate whose main contribution is "
                "generic advice to inspect, verify, or be careful, even if those procedures "
                "are useful. Link the lesson to the diagnosed decision premise and explain "
                "the predicted change; a rule already applied correctly does not by itself "
                "remedy this failure. Do not require a case-specific answer. "
                if diagnosis.layer == 'memory' else '')
            trial_scope = (
                'The first stage has admitted a working premise for a candidate trial. '
                'Check whether this component faithfully implements that premise with grounded '
                'observations, scoped claims, and a testable prediction. Do not repeat root '
                'attribution or reject solely because an alternative execution and score '
                'have not yet been observed. This gate checks candidate fidelity; the original '
                'Verifier and subsequent evaluation assess execution results. '
                'For a selected hypothesis, reject importing a deferred hypothesis\'s '
                'interpretation into prerequisites, procedure, or validation. Non-target '
                'decisions stay at their checkpoint values unless the selected test '
                'requires a change. '
                if diagnosis.candidate_trial else '')
            isolated = isolated_trial and diagnosis.candidate_trial
            execution_scope = (
                ISOLATED_EXECUTION_POLICY +
                'Reject a candidate that postpones the admitted intervention for confirmation '
                'of the disputed premise, only compares a separate object, or preserves the '
                'challenged decision. Also reject restoring the checkpoint before the host '
                'scores the persisted alternative; a local comparison or unavailable score '
                'cannot authorize Actor rollback. Return executes_selected_trial:boolean and '
                'blocking_prerequisites:list[string]; a faithful conditional execution '
                'procedure is required. Return an effect_probe to bind the trial to the '
                'actual existing target and observe the selected change, not to grade the task. '
                'For a method that observes, counts, measures, classifies, or otherwise derives '
                'a value unknown before execution, deriving that value inside the procedure is '
                'NOT a blocking prerequisite. The procedure must obtain the value from available '
                'observations, record it, and apply it to the selected target in the same trial. '
                'Do not demand a pre-known alternative_value in this case; use '
                'effect_probe.expected_change="different_from_checkpoint" and observe the full '
                'selected output. blocking_prerequisites are only external resources, permissions, '
                'or facts that the procedure cannot itself obtain. A value the Skill is designed '
                'to compute is an output of that procedure, not a prerequisite. '
                + EFFECT_PROBE_SCHEMA if isolated else '')
            if reversible_inspection:
                execution_scope = REVERSIBLE_INSPECTION_POLICY + REVERSIBLE_CONTRACT_SCHEMA
            reuse_scope = (
                'This is unchanged existing Skill content paired with current execution '
                'guidance. Assess whether the SOP AND that guidance together faithfully '
                'implement the selected intervention. Do not require rewriting an '
                'already applicable SOP. Apply the same grounding, constraint and '
                'execution checks to the guidance; reuse alone does not admit a trial. '
                if execution_guidance is not None else '')
            verdict = self.model.json(
                execution_scope + trial_scope + reuse_scope + "You independently validate a reusable component candidate against visible evidence. "
                "Reject task answers, fixed target coordinates, unsupported assumptions, relaxed "
                "user constraints, or a reflection without executable procedure and checks. "
                "For a Skill, examine each core step as instructions to a new Actor with "
                "only the stated tools and included resources. Check whether the actions "
                "and expected observable results are executable. Do not require one particular tool or "
                "task-specific answer; accept any grounded method the Actor can execute. "
                + memory_scope +
                "Identify which candidate step or knowledge correction addresses the supplied "
                "failure mechanism and which check could test the predicted improvement. "
                "Formatting and general relevance alone do not establish that connection. "
                "This is a local evidence gate, NOT an official score or GUI behavioral proof. "
                "Schema: accepted:boolean, grounded:boolean, reusable:boolean, "
                "constraints_preserved:boolean, reason:string.",
                {"instruction": self.instruction, "events": self._model_diagnosis_events(),
                 "diagnosis": selected_generation_diagnosis(asdict(diagnosis)),
                 "candidate": files,
                 **({'execution_guidance': execution_guidance}
                    if execution_guidance is not None else {})}, 'mam_gate')
            accepted = all(verdict.get(key) is True for key in
                           ('accepted', 'grounded', 'reusable', 'constraints_preserved'))
            if reversible_inspection:
                try:
                    validate_reversible_execution_contract(
                        verdict.get('reversible_execution_contract'), files,
                        execution_guidance or execution_scope)
                except ValueError as error:
                    accepted = False
                    verdict['execution_contract_error'] = str(error)
                verdict['accepted'] = accepted
            if isolated and accepted:
                try:
                    if (verdict.get('executes_selected_trial') is not True
                            or verdict.get('blocking_prerequisites') != []):
                        raise ValueError('Candidate postpones or omits the selected intervention')
                    raw_probe = verdict.get('effect_probe')
                    # Some gate responses attach the evidence list to the verdict
                    # instead of nesting it in the probe. Keep the same exact
                    # quote checks while normalizing this harmless structure drift.
                    if (isinstance(raw_probe, dict) and not raw_probe.get('source_basis')
                            and isinstance(verdict.get('source_basis'), list)):
                        raw_probe = {**raw_probe,
                                     'source_basis': verdict['source_basis']}
                    probe = validate_effect_probe(raw_probe)
                    verdict['effect_probe'] = probe
                    self.evidence.anchor(probe['source_basis'], self._diagnosis_events())
                    rejected = getattr(self.evidence, 'last_rejected_quotes', [])
                    if rejected:
                        # Keep the existing evidence policy: preserve grounded
                        # references and report unmatched bookkeeping text.
                        verdict['effect_probe_rejected_quotes'] = list(rejected)
                        probe['source_basis'] = [q for q in probe['source_basis'] if q not in rejected]
                        validate_effect_probe(probe)
                except ValueError as error:
                    accepted = False
                    verdict['execution_contract_error'] = str(error)
                verdict['accepted'] = accepted
            return accepted, verdict
        finally:
            self.budget.verification_seconds += time.monotonic() - started

    def _generate_gated_candidate(self, diagnosis, raw, anchors, previous, refinement_base,
                                  evolution_mode, remaining, *, isolated_trial=False,
                                  rejected=None, reversible_inspection=False,
                                  execution_feedback=None):
        """Revise a rejected trial component without rerunning its attribution.

        Rejected content is a refinement input only, never an active component.
        Every revision consumes its hypothesis's generation allowance and the
        shared task budget. Aggregate generation counts remain cumulative.
        """
        if isolated_trial and reversible_inspection:
            raise ValueError('Select concrete execution or evidence-led inspection, not both')
        execution_contract = reversible_inspection or (isolated_trial and diagnosis.candidate_trial)
        required_calls = ((len(self._diagnosis_events()) + 19) // 20 + 2
                          if diagnosis.layer == 'skill' else 2)
        candidate_id = diagnosis.selected_hypothesis.get('id')
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            candidate_id = None
        format_retry = None
        while True:
            if not self.budget.can_evolve(
                    remaining, required_calls=2 if format_retry else required_calls,
                    candidate_id=candidate_id):
                self.store.event({"kind": "evolution_skipped", "iters": self.last_iters,
                                  "reason": "generation_budget_unavailable",
                                  "layer": diagnosis.layer,
                                  "candidate_id": candidate_id,
                                  "generation_attempts": (
                                      self.budget.candidate_evolutions.get(candidate_id, 0)
                                      if candidate_id is not None else self.budget.evolutions),
                                  "generation_limit": self.config.max_evolutions,
                                  "rejected_version": rejected['version'] if rejected else None,
                                  "format_rejection_path": str(format_retry) if format_retry else None})
                return None
            generation_diagnosis = asdict(diagnosis)
            if execution_feedback is not None:
                generation_diagnosis['skill_execution_feedback'] = execution_feedback
            # Authorization comes from the checkpoint/scoring host, not router output.
            generation_diagnosis['reversible_inspection_trial'] = bool(reversible_inspection)
            if isolated_trial:
                generation_diagnosis['isolated_execution_trial'] = True
            if rejected:
                if not execution_contract:
                    return None
                rejection = json.loads((Path(rejected['path']) / 'gate.json').read_text())
                generation_diagnosis['candidate_revision_feedback'] = {
                    'rejected_version': rejected['version'], 'gate': rejection,
                    'instruction': (
                        'Revise this rejected component for the SAME selected hypothesis. '
                        'Correct the cited candidate defects; do not repeat attribution, '
                        'change the hypothesis, or claim an unexecuted trial was validated. '
                        'Follow the host-authorized execution intent. For evidence-led '
                        'inspection, first locate a source-supported alternative; if one '
                        'exists, submit its scoped edit before requiring proof of its '
                        'outcome. Otherwise report the concrete evidence limit without '
                        'claiming an executed alternative. For an already selected concrete '
                        'intervention, implement that intervention before evaluating its '
                        'outcome. Keep actual source constraints and unknown facts. '
                        'If source evidence concretely blocks the intervention, report it; '
                        'do not bypass the gate or fabricate an executable repair.')}
                refinement_base = rejected
                evolution_mode = 'revise_rejected_candidate'
                self.store.event({'kind': 'candidate_revision_requested',
                    'iters': self.last_iters, 'layer': diagnosis.layer,
                    'rejected_version': rejected['version'],
                    'selected_hypothesis': diagnosis.selected_hypothesis,
                    'feedback': generation_diagnosis['candidate_revision_feedback']})
            self.budget.charge_evolution(candidate_id=candidate_id)
            generation_work = self.store.root / 'analysis' / str(self.budget.evolutions)
            self.store.event({'kind': 'candidate_generation_started',
                              'iters': self.last_iters, 'layer': diagnosis.layer,
                              'candidate_id': candidate_id,
                              'generation_attempt': (
                                  self.budget.candidate_evolutions[candidate_id]
                                  if candidate_id is not None else self.budget.evolutions),
                              'generation_limit': self.config.max_evolutions,
                              'total_generation_attempts': self.budget.evolutions})
            if diagnosis.layer == 'skill':
                try:
                    if format_retry:
                        self.store.event({'kind': 'skill_format_revision_requested',
                            'iters': self.last_iters, 'failed_work': str(format_retry),
                            'selected_hypothesis': diagnosis.selected_hypothesis})
                        files = self.skill.repair_format(format_retry, generation_work)
                    else:
                        files = self.skill.revise(self.instruction, self._skill_generation_events(),
                            refinement_base, generation_work, diagnosis=generation_diagnosis)
                except SkillFormatError as error:
                    feedback = {'error_type': type(error).__name__, 'error': str(error),
                        'skill_name': error.name, 'missing_fields': error.missing,
                        'selected_hypothesis': diagnosis.selected_hypothesis,
                        'attribution_repeated': False,
                        'rejected_raw_response': str(generation_work / 'refiner_raw.json')}
                    atomic_json(generation_work / 'format_rejection.json', feedback)
                    self.store.event({'kind': 'skill_format_rejected', 'iters': self.last_iters,
                        'generation_work': str(generation_work), **feedback})
                    format_retry = generation_work
                    continue
                if previous:
                    files = {**self.store.content(previous), **files}
            else:
                memory_diagnosis = {**raw, **generation_diagnosis,
                                    'isolated_execution_trial': bool(isolated_trial)}
                memory_base = rejected or previous
                files = self.memory.revise(self.instruction, memory_diagnosis,
                    self._model_diagnosis_events(), self.store.content(memory_base) if memory_base else {})
            if rejected and files == self.store.content(rejected):
                self.store.event({'kind': 'candidate_revision_unchanged',
                                  'iters': self.last_iters, 'version': rejected['version']})
                return None
            if previous and files == self.store.content(previous):
                if diagnosis.layer == 'skill':
                    self.store.event({'kind': 'existing_skill_unchanged_and_reused',
                                      'version': previous['version'], 'iters': self.last_iters})
                    return None if execution_contract else previous
                raise ValueError("Candidate did not modify the reusable component")
            candidate = self.store.candidate(diagnosis.layer, files,
                {"diagnosis": raw, "anchors": anchors,
                 **({'execution_revision_of': refinement_base['version']}
                    if execution_feedback is not None and refinement_base else {}),
                 'reversible_inspection_trial': bool(reversible_inspection),
                 **({'repairs_format_from': str(format_retry)} if format_retry else {}),
                 **({'revises_rejected_version': rejected['version']} if rejected else {})})
            # A subsequent semantic rejection must revise the normalized candidate,
            # not return to the structurally invalid raw draft.
            format_retry = None
            self.budget.candidates_generated += 1
            self.store.event({"kind": "candidate_generated", "iters": self.last_iters,
                              "version": candidate['version'], "layer": diagnosis.layer,
                              "evolution_mode": evolution_mode,
                              "previous_version": previous['version'] if previous else None,
                              "revises_rejected_version": rejected['version'] if rejected else None})
            accepted, gate = self._gate(files, diagnosis, isolated_trial=isolated_trial,
                                       **({'reversible_inspection': True}
                                          if reversible_inspection else {}))
            atomic_json(Path(candidate['path']) / 'gate.json', gate)
            self.store.event({"kind": "candidate_gate_completed", "iters": self.last_iters,
                              "version": candidate['version'], "accepted": accepted,
                              "scope": "local_static_and_evidence", "gate": gate})
            if accepted:
                self.budget.candidates_accepted += 1
                return candidate
            self.store.event({"kind": "candidate_rejected", "version": candidate['version'],
                              "gate": gate})
            if not execution_contract:
                return None
            rejected = candidate

    def revise_executed_skill(self, record, feedback, remaining, execution_events):
        """Refine one actually tried Skill without re-attribution or reclassification."""
        from dataclasses import fields
        if record['layer'] != 'skill':
            raise ValueError('Only Skill methods enter execution refinement')
        raw = record['metadata']['diagnosis']
        names = {field.name for field in fields(Diagnosis)}
        diagnosis = Diagnosis(**{name: value for name, value in raw.items() if name in names})
        self.store.event({'kind': 'skill_execution_revision_requested',
                          'source_version': record['version'],
                          'candidate_id': diagnosis.selected_hypothesis.get('id'),
                          'feedback': feedback, 'attribution_repeated': False})
        old_events = self.post_score_events
        self.post_score_events = execution_events
        try:
            previous = self.store.active()['skill']
            revised = self._generate_gated_candidate(
                diagnosis, raw, record['metadata'].get('anchors', []), previous,
                record, 'refine_after_execution', remaining, isolated_trial=True,
                execution_feedback=feedback)
        finally:
            self.post_score_events = old_events
        if revised is None:
            return Decision('CONTINUE', 'skill_execution_revision_unavailable').as_dict()
        revised['receipt'] = self.installer.install(revised)
        self._activate(revised, previous)
        return Decision('EVOLVE_SKILL', 'skill_execution_revision', self.feedback()).as_dict()

    def _reuse_matched_skill(self, match, diagnosis, previous, trigger, feedback):
        """Reuse existing content without recording it as newly generated Skill."""
        feedback += '\nMMG2Skill usage guidance: ' + match.get('guidance', '')
        isolated_trial = (self.config.post_score_candidate_direct_score
                          and trigger == 'post_score_below_threshold'
                          and diagnosis.candidate_trial)
        if (previous and match['selected_id'] == 'active:' + previous['version']
                and not isolated_trial):
            self.store.event({'kind': 'existing_skill_reused', 'iters': self.last_iters,
                              'version': previous['version'], 'generated': False})
            return Decision('RETRY', trigger, feedback + '\n' + self.feedback()).as_dict()
        files = dict(match['files'])
        if previous:
            files = {**self.store.content(previous), **files}
        # An isolated reuse trial needs its own diagnosis and gate/probe record,
        # even when the SOP is already active. Preserve the immutable old version
        # and do not count this new trial envelope as newly generated Skill text.
        candidate = self.store.candidate('skill', files, {'reuse': True,
            'source_id': match['selected_id'], 'match': match, 'diagnosis': asdict(diagnosis),
            **({'execution_guidance': feedback} if isolated_trial else {})})
        accepted, gate = self._gate(files, diagnosis, isolated_trial=isolated_trial,
            **({'execution_guidance': feedback} if isolated_trial else {}))
        atomic_json(Path(candidate['path']) / 'gate.json', gate)
        self.store.event({'kind': 'existing_skill_reuse_gate', 'iters': self.last_iters,
                          'version': candidate['version'], 'accepted': accepted, 'gate': gate})
        if not accepted:
            return Decision('RETRY', trigger, feedback).as_dict()
        self.budget.candidates_accepted += 1
        if self.offline_validation_only:
            self.store.event({'kind': 'offline_existing_skill_validated',
                              'version': candidate['version'], 'installed': False})
            return Decision('RETRY', trigger, feedback).as_dict()
        candidate['receipt'] = self.installer.install(candidate)
        self._activate(candidate, previous, event_kind='existing_skill_reused_and_loaded')
        self.activation_iters['skill'] = self.last_iters
        return Decision('RETRY', trigger, feedback + '\n' + self.feedback()).as_dict()

    def _reuse_memory_candidate(self, diagnosis, previous, trigger, feedback, remaining):
        """Use an explicitly supplied candidate only after a grounded Memory diagnosis."""
        if not self.budget.can_diagnose(remaining):
            return Decision('RETRY', trigger, feedback).as_dict()
        path = Path(self.config.memory_candidate_path).expanduser().resolve(strict=True)
        files = {'MEMORY.txt': path.read_text()}
        candidate = self.store.candidate('memory', files, {
            'reuse': True, 'source': str(path), 'selection': 'user_configured_candidate',
            'new_content_generated': False, 'diagnosis': asdict(diagnosis)})
        accepted, gate = self._gate(files, diagnosis)
        atomic_json(Path(candidate['path']) / 'gate.json', gate)
        self.store.event({'kind': 'existing_memory_reuse_gate', 'iters': self.last_iters,
                          'version': candidate['version'], 'source': str(path),
                          'accepted': accepted, 'gate': gate,
                          'new_content_generated': False})
        if not accepted:
            return Decision('RETRY', trigger, feedback).as_dict()
        self.budget.candidates_accepted += 1
        if self.offline_validation_only:
            self.store.event({'kind': 'offline_existing_memory_validated',
                              'version': candidate['version'], 'installed': False})
            return Decision('RETRY', trigger, feedback).as_dict()
        if previous and self.store.content(previous) == files:
            self.store.event({'kind': 'existing_memory_reused', 'iters': self.last_iters,
                              'version': previous['version'], 'generated': False})
            return Decision('RETRY', trigger, feedback + '\n' + self.feedback()).as_dict()
        candidate['receipt'] = self.installer.install(candidate)
        self._activate(candidate, previous, event_kind='existing_memory_reused_and_loaded')
        self.activation_iters['memory'] = self.last_iters
        return Decision('RETRY', trigger, feedback + '\n' + self.feedback()).as_dict()

    def recover_inspection(self,bundle,tree,repair_proposals=(),*,remaining,iters=None,
                           focus_check_ids=None,plan_only=False,uncertainty_assessments=()):
        """Explicit post-comparison hook; existing runs never invoke it implicitly.

        Planning is local. Direct returns ordinary Actor feedback, never executes
        a patch. Only an explicit non-preview AMA dispatch runs the existing
        experts and intervention machinery. Mixed plans repair locally first;
        the caller re-compares and resubmits remaining checks afterwards.
        """
        from mam.inspection_recovery_router import plan_recovery,direct_feedback,attribution_event
        plan=plan_recovery(bundle,tree,repair_proposals,focus_check_ids=focus_check_ids,
                           uncertainty_assessments=uncertainty_assessments)
        self.store.event({'kind':'inspection_recovery_routed','iters':self.last_iters if iters is None else iters,
                          'plan':plan,'plan_only':plan_only})
        if plan_only:return plan
        if remaining<=0:
            return {**Decision('DEFER','inspection_recovery_budget_exhausted','').as_dict(),
                    'recovery_plan':plan}
        if plan['direct_check_ids']:
            return {**Decision('RETRY','inspection_local_repair',direct_feedback(plan)).as_dict(),
                    'recovery_plan':plan,'pending_attribution_check_ids':plan['attribution_check_ids']}
        if not plan['attribution_check_ids']:
            return {**Decision().as_dict(),'recovery_plan':plan}
        original_model=self.model
        try:
            if getattr(self.model,'attribution_mode','')!='parallel_experts':
                from dataclasses import replace
                from mam.expert_attribution import ExpertAttributionAdapter
                settings=replace(self.config,attribution_mode='parallel_experts',
                                 attribution_compatibility_expert_enabled=False)
                self.model=ExpertAttributionAdapter(settings.model or self.actor_config.model,
                    self.actor_config,self.budget,settings=settings,
                    archive_root=self.store.root/'expert_attribution')
            event=attribution_event(plan,iters=self.last_iters if iters is None else iters,
                                    remaining=remaining)
            return {**self(event),'recovery_plan':plan}
        finally:
            self.model=original_model

    def __call__(self, event):
        decision = self._observe(event)
        if event['kind'] == 'verification' and event.get('verdict') == 'unverified':
            # Learning is allowed; the task loop alone routes the Verifier's
            # uncertainty. Activated knowledge is delivered separately.
            return Decision().as_dict()
        return decision

    def _observe(self, event):
        self.last_iters = event['iters']
        if event['kind'] == 'action_started':
            try:
                action_id = self.action_evidence.start(event)
                pending = self.action_evidence.pending[action_id]
            except Exception as error:
                # Evidence is observability. A guest-side or local capture
                # failure must never interrupt the Actor's actual action.
                action_id = None
                pending = {"candidate_paths": []}
                self.store.event({"kind": "action_evidence_capture_error",
                                  "phase": "start",
                                  "action_type": event.get("action_type"),
                                  "iters": event.get("iters"),
                                  "error_type": type(error).__name__,
                                  "error": str(error)})
            self.store.event({"kind": "action_started", "action_event_id": action_id,
                              "action_type": event.get("action_type"),
                              "iters": event.get("iters"),
                              "candidate_paths": pending["candidate_paths"]})
            return {"action": "CONTINUE", "reason": "", "feedback": "",
                    "action_event_id": action_id}
        if event['kind'] == 'action_completed':
            try:
                self.action_evidence.complete(event)
            except Exception as error:
                self.store.event({"kind": "action_evidence_capture_error",
                                  "phase": "complete",
                                  "action_event_id": event.get("action_event_id"),
                                  "action_type": event.get("action_type"),
                                  "iters": event.get("iters"),
                                  "error_type": type(error).__name__,
                                  "error": str(error)})
            self.store.event({"kind": "action_completed",
                              "action_event_id": event.get("action_event_id"),
                              "action_type": event.get("action_type"),
                              "iters": event.get("iters"),
                              "exit_code": event.get("exit_code"),
                              "image_paths": event.get("image_paths", [])})
            return Decision().as_dict()
        if event['kind'] in {'actor_request', 'verifier_request'}:
            recipient = 'actor' if event['kind'] == 'actor_request' else 'verifier'
            versions = {layer: record['version'] for layer, record in self.store.active().items()
                        if record and record['version'] in event.get(
                            'user' if recipient == 'actor' else 'context', '')}
            if versions:
                memory = self.store.active()['memory']
                delivery = (versions.get('memory'), recipient)
                if (memory and memory.get('metadata', {}).get('initial_reuse')
                        and versions.get('memory') == memory['version']
                        and delivery not in self.initial_memory_delivered_roles):
                    self.initial_memory_delivered_roles.add(delivery)
                    self.budget.initial_memory_deliveries[recipient] += 1
                delivered = (set(versions.values()) & self.activated_versions
                             - self.delivered_versions)
                self.budget.candidate_context_deliveries += len(delivered)
                self.delivered_versions.update(delivered)
                self.store.event({"kind": recipient + "_context_loaded", "segment": self.segment,
                                  "iters": self.last_iters, "active_versions": versions,
                                  "feedback_delivered": True, "semantic_use_proven": False,
                                  "delivery_boundary": "actual_" + recipient + "_request"})
            return Decision().as_dict()
        if event['kind'] == 'attempt_start':
            self.segment += 1
            self._load_initial_memory()
            self._load_seed_skill()
            active = self.store.active()
            loaded = {layer: record['version'] for layer, record in active.items()
                      if record}
            self.store.event({"kind": "actor_context_loaded",
                              "segment": self.segment, "iters": event['iters'],
                              "active_versions": loaded,
                              "feedback_delivered": bool(loaded),
                              "semantic_use_proven": False})
            return Decision(feedback=self.feedback()).as_dict()
        # Only loop-produced, Actor-visible observations enter diagnosis.
        clean = {key: event[key] for key in ('kind', 'iters', 'remaining', 'action_event_id',
                                           'code', 'stdout', 'exit_code',
                                           'infra_fail', 'verdict', 'findings', 'doubts',
                                           'items', 'status', 'path', 'question', 'observation')
                 if key in event}
        if event['kind']=='inspection_attribution':
            # Scores/diagnoses are leads, while the independently bound literal
            # source observations retain their own provenance for expert review.
            for key in ('inspection_leads','inspection_source_observations','inspection_run_id'):
                clean[key]=event[key]
        for key, value in list(clean.items()):
            if isinstance(value, str) and len(value) > self.config.evidence_chars:
                clean[key] = value[:self.config.evidence_chars] + '\n[MAM evidence window truncated]'
        if event['kind'] == 'look' and isinstance(clean.get('observation'), str):
            # Preserve the visual reader's report as a fallible source reading,
            # distinct from an Actor or Verifier conclusion. Attribution may
            # compare it with other evidence but cannot use it as a verdict.
            clean['source_observation'] = clean['observation']
        images = event.get('images') or []
        if not images and event.get('image_paths'):
            images = [Path(path).read_bytes() for path in event['image_paths']]
        if isinstance(images, bytes):
            images = [images]
        if images:
            directory = self.store.root / 'observations'
            directory.mkdir(exist_ok=True)
            paths = []
            for data in images:
                if not isinstance(data, bytes):
                    raise ValueError('MAM observations must be exact image bytes')
                path = directory / (hashlib.sha256(data).hexdigest() + '.png')
                if not path.exists():
                    path.write_bytes(data)
                paths.append(str(path.resolve()))
            clean['image_paths'] = paths
        if event['kind'] == 'look':
            self.last_action_image_paths = list(clean.get('image_paths', []))
        if event['kind'] == 'program':
            record = next((row for row in reversed(self.action_evidence.recent)
                           if row.get('action_event_id') == event.get('action_event_id')), None)
            clean['artifact_changes'] = captured_changes(record) if record else event.get('artifact_changes', [])
            clean['observed_file_change'] = recorded_change(clean)
            # Supply the same recorded effects to diagnosis, progress accounting
            # and offline observations; keep the original command result intact.
            event = {**event, 'artifact_changes': clean['artifact_changes'],
                     'observed_file_change': clean['observed_file_change']}
        if (self.config.post_score_diagnosis_enabled
                and event['kind'] in {'program', 'look', 'ask', 'verification'}):
            # Keep the full source values and captured effects for later Skill
            # generation, while normal attribution can use bounded prompts.
            full = {key: event[key] for key in clean if key in event}
            if 'source_observation' in clean:
                full['source_observation'] = event.get('observation', '')
            if clean.get('image_paths'):
                full['image_paths'] = list(clean['image_paths'])
            if event.get('investigation_observations'):
                full['investigation_observations'] = event['investigation_observations']
            self.post_score_history.append(full)
        self.observation_sequence += 1
        if event['kind'] == 'program' and not event.get('infra_fail'):
            # A new execution permits another analysis; this does not certify
            # an effective repair or increment any failed-repair count.
            self.action_sequence += 1
        if event['kind'] == 'program' and repair_candidate(event):
            identity = hashlib.sha256(program_identity(event.get('code', '')).encode()).hexdigest()
            self.violation_actions.append((self.observation_sequence, identity))
        self.events.append(clean)
        observations = event.get('investigation_observations', [])
        if event['kind'] == 'verification' and isinstance(observations, list):
            clean['investigation_observations'] = [text for text in observations
                                                   if isinstance(text, str)]
        if event['kind'] == 'verification' and clean not in self.verification_history:
            self.verification_history.append(clean)
        for layer, record in self.store.active().items():
            if (record and self.activation_iters.get(layer) is not None
                    and event['kind'] in {'program', 'look'}
                    and event['iters'] > self.activation_iters[layer]):
                self.store.event({"kind": "actor_after_activation_observation",
                                  "layer": layer, "version": record['version'],
                                  "iters": event['iters'], "event_kind": event['kind'],
                                  "context_delivered": True,
                                  "semantic_skill_use_proven": False})
                self.activation_iters[layer] = None
        alignment = event.get('requirement_evidence')
        # Keep the Verifier's original structured evidence at its event boundary.
        # Offline prefix replay must not have to recover it from later artifacts.
        logged_observation = ({**clean, 'requirement_evidence': alignment}
                              if isinstance(alignment, dict) else clean)
        if self.isolated_trial_execution and event['kind'] != 'verification':
            # Keep evidence and component delivery, but do not change hypotheses
            # or roll the component back while its isolated branch is executing.
            self.store.event({'kind': 'isolated_trial_observation',
                              'event': logged_observation, 'trigger': ''})
            self.save()
            decision = Decision().as_dict()
            if event['kind'] == 'look':
                decision['image_paths'] = self.last_action_image_paths
            return decision
        if self.config.evidence_aware_verifier and event['kind'] == 'verification' and alignment:
            self.store.event({'kind': 'verifier_requirement_evidence', 'iters': self.last_iters,
                              'assessment': alignment, 'source': 'original_verifier',
                              'additional_review_model_calls': 0})
        if event['kind'] == 'verification' and event.get('verdict') in {'pass', 'unverified'}:
            self.monitor.observe(event)
            if self.progress:
                self.progress.observe(event, allow_model=False)
        uncertain = event['kind'] == 'verification' and event.get('verdict') == 'unverified'
        uncertainty_review = self._review_uncertainty(
            {**clean, 'requirement_evidence': alignment}) if uncertain else []
        if event['kind'] == 'verification' and not uncertain:
            self.uncertainty_reports.clear()
        if uncertain:
            # Only the Verifier can request further task investigation. MAM does
            # not turn missing notes or repeated uncertainty into retry/stop.
            self.violation_counts.clear()
            self.violation_last_iters.clear()
            self.violation_repair_identities.clear()
            self.violation_actions.clear()
            if not uncertainty_review:
                self.store.event({'kind': 'observation', 'event': logged_observation,
                                  'trigger': ''})
                self.save()
                return Decision().as_dict()
        if event['kind'] == 'verification' and event.get('verdict') == 'pass':
            # The Verifier owns task completion. MAM may analyze later failures,
            # but it must not turn a PASS into another task-success judgment.
            # Optional report notes cannot override the terminal verdict.
            if self.pending:
                record, _ = self.pending
                self.budget.behavior_confirmations += 1
                self.store.event({"kind": "behavior_confirmed", "version": record['version'],
                                  "evidence": clean, "source": "existing_verifier",
                                  "scope": "component_behavior_observed",
                                  "environment_rollback": "not_performed"})
                self._promote_after_confirmation(record)
                self.pending = None
            self.violation_counts.clear()
            self.violation_last_iters.clear()
            self.violation_repair_identities.clear()
            self.violation_actions.clear()
            self.store.event({"kind": "observation", "event": logged_observation,
                              "trigger": ""})
            self.save()
            return Decision().as_dict()
        verifier_failure = event['kind'] == 'verification' and event.get('verdict') == 'wrong'
        diagnosis_key = self._diagnosis_key(event) if verifier_failure else None
        duplicate_diagnosis = diagnosis_key in self.diagnosed_reports if verifier_failure else False
        review = self.progress.observe({**event, 'image_paths': clean.get('image_paths', [])},
                                       allow_model=not duplicate_diagnosis) \
            if self.progress and not uncertain else None
        direct_violation = bool(
            self.config.evidence_aware_verifier
            and event['kind'] == 'verification'
            and event.get('verdict') == 'wrong'
            and alignment
            and any(row.get('status') == 'VIOLATED'
                    for row in alignment.get('requirements', [])))
        if direct_violation:
            self._record_direct_violation(alignment, event['iters'])
        field_review = (self.field_evidence.inspect(event)
                        if self.config.field_evidence_check_enabled else None)
        if field_review and field_review.get('request_evidence'):
            self.store.event({"kind": "field_evidence_gap_detected",
                              "iters": self.last_iters, "review": field_review})
        # Any original WRONG report permits diagnosis. Certified failed repairs
        # remain a separate record, not a prerequisite or proof of reusable loss.
        post_score_failure = event['kind'] == 'post_score_failure'
        inspection_attribution = event['kind']=='inspection_attribution'
        trigger = ('inspection_needs_attribution' if inspection_attribution
                    else 'post_score_below_threshold' if post_score_failure
                    else 'requirement_violated' if direct_violation
                    else 'verifier_reported_failure' if verifier_failure
                    else 'uncertainty_after_investigation' if uncertainty_review
                    else self.monitor.observe({**event,
                                               'observed_file_change': clean.get(
                                                   'observed_file_change', False)}, review))
        if (self.progress and trigger in {'repeated_program_and_result', 'actor_stalled'}
                and review['suppressed_goal_ids']):
            self.store.event({"kind": "goal_diagnosis_suppressed", "iters": self.last_iters,
                              "trigger": trigger, "goal_ids": review['suppressed_goal_ids']})
            trigger = ''
        field_request = bool(field_review and field_review.get('request_evidence'))
        request_evidence = not uncertain and (field_request or bool(not verifier_failure and self.progress and event['kind'] == 'verification' and
                                (event.get('verdict') == 'unverified'
                                 or (review['request_evidence'] and not review['goal_ids']
                                     and not review.get('fallback_diagnosis')))))
        if self.progress and review and (trigger or event['kind'] == 'verification'):
            self.store.event({"kind": "progress_risk_review", "iters": self.last_iters,
                              "trigger": trigger, "review": review,
                              "cost": self.progress.summary(),
                              "decision": "DIAGNOSE" if field_request else
                                          "REQUEST_EVIDENCE" if request_evidence else
                                          "DIAGNOSE" if trigger else "CONTINUE"})
        self.store.event({"kind": "observation", "event": logged_observation,
                          "trigger": trigger})
        gap = trigger == 'pass_with_explicit_evidence_gap'
        requested_items = ((field_review or {}).get('fields') or
                           (review or {}).get('request_evidence') or [])
        fallback_action = ('RETRY' if inspection_attribution or post_score_failure or verifier_failure or direct_violation or gap or request_evidence
                           else 'CONTINUE')
        fallback_feedback = (self._evidence_violation_feedback(alignment)
                             if direct_violation else
                             ('Evidence remains unknown. Request a targeted observation for ' +
                              json.dumps(requested_items, ensure_ascii=False) +
                              '; do not treat missing evidence or an environment fault as a '
                              'failed skill.' if request_evidence else
                              'Verifier PASS has an explicit evidence gap. Supply evidence for: ' +
                              json.dumps(clean.get('doubts') or clean.get('items')) if gap else ''))
        fallback = Decision(fallback_action, trigger, fallback_feedback)
        if field_request:
            # A negative field claim without an anchored source is an intervention
            # signal. It still requires targeted re-checking, but the root-cause
            # model must see it instead of being bypassed by a fixed retry message.
            trigger = 'field_evidence_gap'
            gap = True
        elif self.progress and not uncertain and (request_evidence or gap):
            # Unverified progress remains a request for evidence, not proof of a
            # reusable component failure.
            trigger = ''
            gap = True
        if self.pending and event['kind'] == 'verification' and not uncertain:
            if event.get('verdict') == 'pass' and not gap:
                record, _ = self.pending
                self.store.event({"kind": "behavior_confirmed", "version": record['version'],
                                  "evidence": clean, "source": "existing_verifier",
                                  "scope": "component_behavior_observed",
                                  "environment_rollback": "not_performed"})
                self._promote_after_confirmation(record)
                self.pending = None
            elif trigger:
                feedback = self._rollback('Failure persisted after candidate activation')
                return Decision('RETRY', trigger, feedback + '\n' + fallback.feedback).as_dict()
        if self.pending and trigger and not uncertain:
            feedback = self._rollback('Execution still stalled after candidate activation')
            return Decision('RETRY' if gap else 'CONTINUE', trigger, feedback).as_dict()
        if not trigger or not self.config.evolution_enabled:
            self.save()
            result = fallback.as_dict()
            if event['kind'] == 'look':
                result['image_paths'] = self.last_action_image_paths
            return result
        if event['kind'] == 'attempt_end' and self.segment >= self.max_resumes:
            self.store.event({"kind": "evolution_skipped", "reason": "no_resume_segment_left"})
            return fallback.as_dict()
        if duplicate_diagnosis:
            self.store.event({"kind": "diagnosis_skipped", "iters": self.last_iters,
                              "reason": "same_report_without_new_execution"})
            self.save()
            return fallback.as_dict()
        staged_attribution = getattr(self.model, 'staged_attribution', False) is True
        planned_selection = self.post_score_selection if post_score_failure else None
        required_diagnosis_calls = 2 if staged_attribution and not planned_selection else 1
        if (not planned_selection
                and getattr(self.model, 'attribution_mode', '') in ('parallel_experts', 'cognition_first')):
            # Reserve all selected expert requests plus the existing Router.
            required_diagnosis_calls = self.model.attribution_call_count + 1
        if not self.budget.can_diagnose(clean['remaining'],
                                        required_calls=required_diagnosis_calls):
            self.store.event({"kind": "diagnosis_skipped", "reason": "insufficient_budget"})
            self.save()
            return fallback.as_dict()
        if self.progress and review:
            self.progress.ledger.mark_diagnosed(review['goal_ids'], self.last_iters)
        if diagnosis_key is not None:
            self.diagnosed_reports.add(diagnosis_key)
        if not planned_selection:
            self.budget.diagnoses += 1
        started = time.monotonic()
        diagnosis_finished = False
        diagnosis_feedback = fallback.feedback
        evolution_started = None
        candidate = None
        try:
            router_prompt = (
                "Analyze two separate questions from the supplied trajectory. A first-stage "
                "attribution_result is supplied in attribution. Classify EACH distinct "
                "conclusion about the failure mechanism and report classified_attributions "
                "with its exact statement, layer, and reason. Use memory for missing or "
                "incorrect knowledge, a business rule, or a decision premise that the "
                "trajectory shows contributing to the deviation; skill for a missing or "
                "incorrect reusable comparison, operation, or investigation method; harness "
                "for a runtime defect; environment for an external fault; none for an "
                "ordinary local error or an unsupported mechanism. Classify why the task "
                "goal was missed, not merely what kind of knowledge a source contains. "
                "A rule already applied correctly is not a missing Memory just because it "
                "is reusable. Choose the best-supported primary mechanism without giving "
                "any class automatic priority. Treat confidence as support for both the "
                "causal hypothesis and classification; preserve unresolved impact in reason. "
                "Use the first-stage interpretation_checks to examine whether cited evidence "
                "actually supports the inferred restriction. Preserve real requirements. "
                "Echo the exact attribution_result in your JSON response. "
                "Never infer a task field answer merely from its knowledge type. "
                "First reconstruct the source-defined causal rule for each disputed outcome: "
                "what is being decided or computed, which observed facts feed that rule, and "
                "what each cited document or action actually establishes. Quote the governing "
                "source text. Only when attribution remains unresolved and the sources genuinely "
                "admit competing interpretations, compare the necessary plausible mechanisms "
                "against the sources. For an already supported direct cause, classify that "
                "mechanism without restarting a deeper hypothesis search or requiring "
                "alternative causes. Do not infer a rule from "
                "the label, a filename, or a familiar workflow alone. If a requested item of "
                "evidence would matter under one mechanism but not another, settle the governing "
                "mechanism before calling that item missing. If the source does not settle it, "
                "state the exact unresolved premise rather than choosing the convenient one. "
                "Separate observed facts, interpretations of those facts, and requirements actually "
                "imposed by the task or source instructions. A Verifier's request for more evidence "
                "is itself a reasoning claim to examine, not an additional authoritative requirement. "
                "Identify what the available materials already establish and the specific necessary "
                "fact, if any, that remains unknown. Distinguish a missing fact from a missing explicit "
                "statement connecting facts that are already present. An absent definition or explicit "
                "mapping does not by itself establish that more materials are necessary: assess whether "
                "a justified contextual interpretation resolves the claim, and identify concrete "
                "counterevidence rather than merely possible alternative readings. Conversely, "
                "interpretation cannot invent an unobserved payment, action, event, or submission. "
                "Do not add downstream workflow conditions or a complete-package requirement unless "
                "the task or applicable instructions actually require them for the current claim. "
                "If a decision-relevant fact is absent, preserve that uncertainty in reason "
                "and actor_feedback; a Memory must not substitute for a missing fact. "
                "A Memory classification must connect the knowledge distinction to an "
                "actual consequential decision, not only identify a reusable fact. "
                "Generic advice to inspect more files or be careful is a procedure, not "
                "a knowledge claim. "
                "An external aggregate failure signal, if supplied, establishes a discrepancy "
                "but not which field or interpretation is wrong. Use source and candidate "
                "evidence to locate a cause; absence of an original WRONG report does not by "
                "itself rule out a knowledge gap. Never treat an aggregate score as a field answer. "
                "Explain the blocking premise, its source or lack of support, the facts already "
                "established, and why additional evidence is or is not necessary within reason. "
                "Keep any root cause an evidence-grounded hypothesis, not a task verdict. "
                "Separately inspect earlier WRONG reports for a shared reusable "
                "method or knowledge gap, and report it in reusable_layer, reusable_hypothesis, and "
                "supporting_report_iters. "
                "Do not treat network/Relay/VM faults as learned skill deficiencies. "
                "Repeated actions and completed programs are risk signals, not proof that "
                "a goal-specific repair failed; keep failed-repair counts separate by exact issue. "
                "One original Verifier WRONG permits analysis; it does not prove a reusable "
                "Memory/Skill defect. For an ordinary omission or local correction, current layer may be none. "
                "However, different local defects can still reveal one reusable method gap: for example, "
                "several different visual boundaries chosen without source-frame confirmation. A local "
                "repair succeeding does not disprove that shared method gap. When the reports support "
                "one, set reusable_layer to memory or skill, state the transferable rule in "
                "reusable_hypothesis, list at least two distinct WRONG report iteration numbers in "
                "supporting_report_iters, and include exact evidence quotes from every listed report. "
                "Use reusable_layer none and an empty report list when no supported common pattern exists. "
                "Never merge failed-repair counts or invent actions. "
                "An uncertainty_after_investigation trigger means the original Verifier still cannot "
                "decide the same claim after additional observed investigation; it is NOT a WRONG "
                "or a failed repair. Check whether the supplemental observations actually address "
                "that claim. Distinguish genuinely missing materials, external faults, missing or "
                "incorrect knowledge/premises, and inability to apply available knowledge. "
                "Choose memory/skill only for an evidence-supported reusable gap; uncertainty or "
                "an irrelevant supplemental action alone does not establish one. Otherwise use "
                "none or environment and explain the unresolved need. Do not invent a field "
                "definition, prescribe an answer, or lower an explicit task requirement. "
                "For an uncertainty trigger also return same_unresolved_claim:boolean and "
                "supplement_addresses_claim:boolean. Compare the previous and current reports "
                "and actual supplemental observations before setting either true. Different issues "
                "or an unrelated action must not be treated as persistent uncertainty on one claim. "
                "Schema: attribution_result:string, classified_attributions:list of objects "
                "with statement:string, layer:string, reason:string; layer:string, "
                "confidence:number 0..1, reason:string, "
                "evidence:list of exact quotes from supplied events (at least 8 characters each), "
                "prediction:string describing observable improvement, "
                "reusable_layer:string (memory, skill, or none), reusable_hypothesis:string, "
                "supporting_report_iters:list of original WRONG iteration integers, "
                "actor_feedback:string with a concise, concrete instruction to the Actor. "
                "For a field evidence gap, name the material and field to re-check, "
                "identify which assertion, if any, lacks support, and explain whether additional "
                "evidence is actually necessary before changing it. Do not assume a missing "
                "definition requires new source material. Do not reveal official scores or GT."
            )
            router_data = {"instruction": self.instruction, "trigger": trigger,
                           "events": self._model_diagnosis_events(), "remaining": clean['remaining'],
                           **({'uncertainty_review': uncertainty_review} if uncertain else {}),
                           "previous_diagnoses": list(self.diagnosis_history),
                           "candidate_validation_history": list(self.candidate_validation_history),
                           **({"requirement_evidence": alignment} if direct_violation else {}),
                           **({"goal_progress": self.progress.ledger.snapshot()} if self.progress else {})}
            if inspection_attribution:
                router_data['hypothesis_generation_policy']='EXPLORE_BEFORE_EXECUTION'
            output_constraints = getattr(self, 'candidate_output_constraints', None)
            if isinstance(output_constraints, list) and output_constraints:
                router_data['candidate_output_constraints'] = list(output_constraints)
            if post_score_failure:
                router_data['external_aggregate_feedback'] = event['external_aggregate_feedback']
                if self.config.post_score_candidate_direct_score:
                    router_data['isolated_execution_trial'] = True
            if planned_selection and planned_selection.get('candidate_clarification'):
                router_data['candidate_clarification'] = planned_selection['candidate_clarification']
            if staged_attribution:
                if planned_selection:
                    from mam.attribution import source_only_attribution_input
                    selected = planned_selection['candidate']
                    attribution = planned_selection['attribution']
                    raw = planned_selection.get('diagnosis')
                    if raw is not None:
                        if raw.get('selected_hypothesis', {}).get('id') != selected['id']:
                            raise ValueError('Prepared plan belongs to a different candidate')
                    else:
                        raw = self.model.classify_candidate_hypothesis(
                            source_only_attribution_input(router_data), attribution, [selected])
                else:
                    raw, attribution = self.model.route_attribution(router_prompt, router_data)
                    self.store.event({'kind': 'attribution_extracted', 'iters': self.last_iters,
                                      'attribution': attribution})
                for excluded in attribution.get('validation_history_exclusions', []):
                    self.store.event({'kind': 'candidate_validation_skipped',
                                      'iters': self.last_iters, **excluded})
            else:
                raw = self.model.json(router_prompt, router_data, 'mam_router')
            # The trial planner may return its own envelope (route, probe,
            # component draft). Preserve that full response in the audit log,
            # but pass only diagnosis fields to the typed controller boundary.
            diagnosis_fields = Diagnosis.__dataclass_fields__
            extra_fields = sorted(set(raw) - set(diagnosis_fields))
            if extra_fields:
                self.store.event({'kind': 'diagnosis_router_extra_fields',
                                  'iters': self.last_iters, 'fields': extra_fields})
            diagnosis = Diagnosis(**{key: value for key, value in raw.items()
                                     if key in diagnosis_fields})
            if diagnosis.selected_hypothesis:
                self.store.event({'kind': 'candidate_validation_prioritized',
                                  'iters': self.last_iters,
                                  'selected_hypothesis': diagnosis.selected_hypothesis,
                                  'hypothesis_queue': diagnosis.hypothesis_queue,
                                  'reason': 'unvalidated_only_then_primary_evidence_and_fact_dependency'})
            common_method_supported, supporting_reports = (
                self._supported_shared_method(diagnosis, self._diagnosis_events())
                if diagnosis.trial_route != 'actor_action' else (False, []))
            if common_method_supported:
                local_layer = diagnosis.layer
                diagnosis.layer = diagnosis.reusable_layer
                self.store.event({"kind": "shared_method_hypothesis_accepted",
                                  "iters": self.last_iters,
                                  "local_layer": local_layer,
                                  "layer": diagnosis.layer,
                                  "hypothesis": diagnosis.reusable_hypothesis,
                                  "supporting_report_iters": supporting_reports,
                                  "assessment": "evidence_anchored_hypothesis_not_verified_root_cause"})
            if not planned_selection:
                self.budget.completed_diagnoses += 1
            self.budget.diagnosis_seconds += time.monotonic() - started
            diagnosis_finished = True
            if not planned_selection:
                self.diagnosis_history.append({"iters": self.last_iters, "diagnosis": raw,
                                               "assessment": "hypothesis_not_verified_root_cause"})
            self.store.event({"kind": "candidate_planned" if planned_selection else "root_cause_diagnosed", "iters": self.last_iters,
                              "trigger": trigger, "diagnosis": raw})
            if post_score_failure and self.post_score_analysis_only:
                return {'action': 'ATTRIBUTED', 'reason': trigger, 'feedback': '',
                        'diagnosis': raw, 'attribution': attribution,
                        'hypothesis_queue': diagnosis.hypothesis_queue}
            if uncertain and not (diagnosis.same_unresolved_claim is True
                                  and diagnosis.supplement_addresses_claim is True):
                self.store.event({'kind': 'uncertainty_learning_skipped',
                                  'iters': self.last_iters,
                                  'reason': 'same_claim_and_targeted_supplement_not_established'})
                return Decision().as_dict()
            diagnosis_feedback = diagnosis.actor_feedback.strip() or (
                "MAM diagnosis: " + diagnosis.reason +
                "\nExpected observable improvement: " + diagnosis.prediction
            )
            if direct_violation:
                diagnosis_feedback = (self._evidence_violation_feedback(alignment) +
                                      '\n\nRoot-cause model repair instruction:\n' +
                                      diagnosis_feedback)
            if diagnosis.trial_route == 'direct_edit':
                from mam.trial_execution import validate_direct_edit_plan
                if not (post_score_failure and self.config.post_score_candidate_direct_score
                        and diagnosis.candidate_trial and diagnosis.selected_hypothesis):
                    raise ValueError('Direct edit requires an admitted post-score trial')
                plan = validate_direct_edit_plan(diagnosis.direct_edit_plan)
                anchors = self.evidence.anchor(
                    plan['source_basis'] + plan['effect_probe']['source_basis'],
                    self._diagnosis_events(), instruction=self.instruction)
                if getattr(self.evidence, 'last_rejected_quotes', []):
                    raise ValueError('Direct edit source basis was not fully anchored')
                self.pending_direct_trial = {
                    'selected_hypothesis': diagnosis.selected_hypothesis,
                    'attribution_result': diagnosis.attribution_result,
                    'plan': plan, 'anchors': anchors}
                self.store.event({'kind': 'direct_edit_trial_admitted',
                                  'iters': self.last_iters,
                                  'selected_hypothesis': diagnosis.selected_hypothesis,
                                  'plan': plan, 'component_generated': False})
                return Decision('DIRECT_EDIT', trigger, plan['edit_instruction']).as_dict()
            if diagnosis.trial_route == 'actor_action':
                from mam.trial_execution import validate_actor_action_plan
                if not (post_score_failure and self.config.post_score_candidate_direct_score
                        and diagnosis.candidate_trial and diagnosis.selected_hypothesis):
                    raise ValueError('Actor action requires an admitted isolated post-score trial')
                if diagnosis.precondition_scope != 'environment_observable':
                    raise ValueError('Actor action requires environment-observable preconditions')
                plan = validate_actor_action_plan(diagnosis.actor_action_plan)
                anchors = self.evidence.anchor(
                    plan['source_basis'] + plan['effect_probe']['source_basis'],
                    self._diagnosis_events(), instruction=self.instruction)
                if getattr(self.evidence, 'last_rejected_quotes', []):
                    raise ValueError('Actor action source basis was not fully anchored')
                self.pending_actor_trial = {
                    'selected_hypothesis': diagnosis.selected_hypothesis,
                    'attribution_result': diagnosis.attribution_result,
                    'precondition_scope': diagnosis.precondition_scope,
                    'plan': plan, 'anchors': anchors}
                self.store.event({'kind': 'actor_action_trial_admitted',
                                  'iters': self.last_iters,
                                  'selected_hypothesis': diagnosis.selected_hypothesis,
                                  'precondition_scope': diagnosis.precondition_scope,
                                  'plan': plan, 'component_generated': False})
                return Decision('RETRY', trigger, diagnosis_feedback).as_dict()
            if diagnosis.layer == 'harness':
                anchors = self.evidence.anchor(diagnosis.evidence, self._diagnosis_events())
                self.store.event({"kind": "HARNESS_EVOLUTION_DEFERRED",
                                  "iters": self.last_iters, "diagnosis": raw,
                                  "anchors": anchors, "evolution_supported": False,
                                  "rejected_evidence": getattr(self.evidence, 'last_rejected_quotes', []),
                                  "root_cause_confirmed": False,
                                  "assessment": "anchored_router_hypothesis_requires_audit"})
                return Decision('RETRY', trigger, diagnosis_feedback).as_dict()
            if (diagnosis.layer not in {'memory', 'skill'}
                    or not self.config.__dict__[diagnosis.layer + '_enabled']
                    or not (0 <= diagnosis.confidence <= 1 if diagnosis.candidate_trial
                            else self.config.min_confidence <= diagnosis.confidence <= 1)
                    or not diagnosis.prediction.strip()):
                self.store.event({"kind": "diagnosis_only", "diagnosis": raw})
                return Decision('RETRY', trigger, diagnosis_feedback).as_dict()
            anchors = self.evidence.anchor(diagnosis.evidence, self._diagnosis_events())
            self.store.event({"kind": "diagnosis_evidence_anchored", "iters": self.last_iters,
                              "layer": diagnosis.layer, "anchors": anchors,
                              "rejected_evidence": getattr(self.evidence, 'last_rejected_quotes', [])})
            previous = self.store.active()[diagnosis.layer]
            if diagnosis.layer == 'memory' and self.config.memory_candidate_path:
                return self._reuse_memory_candidate(
                    diagnosis, previous, trigger, diagnosis_feedback, clean['remaining'])
            evolution_mode = "refine_existing" if previous else "create_new"
            refinement_base = previous
            if diagnosis.layer == 'skill':
                if (previous or self.config.seed_roots) and not self.budget.can_diagnose(
                        clean['remaining'], required_calls=2):
                    self.store.event({'kind': 'skill_matching_skipped',
                                      'reason': 'insufficient_shared_task_budget'})
                    return Decision('RETRY', trigger, diagnosis_feedback).as_dict()
                match = match_skill(self.config, self.model, self.store, self.instruction,
                    diagnosis, self._model_diagnosis_events(), previous,
                    self.store.root / 'skill_matching' / str(self.budget.diagnoses))
                self.store.event({'kind': 'skill_matching_completed', 'iters': self.last_iters,
                    'route': match['route'], 'selected_id': match['selected_id'],
                    'reasoning': match['reasoning'], 'native_action': match.get('native_action')})
                if match['route'] == 'defer':
                    return Decision('RETRY', trigger, diagnosis_feedback + '\n' +
                                    match.get('guidance', '')).as_dict()
                if match['route'] == 'reuse':
                    return self._reuse_matched_skill(match, diagnosis, previous, trigger,
                                                    diagnosis_feedback)
                evolution_mode = 'refine_existing' if match['route'] == 'refine' else 'create_new'
                refinement_base = None
                if match['route'] == 'refine':
                    if previous and match['selected_id'] == 'active:' + previous['version']:
                        refinement_base = previous
                    else:
                        refinement_base = self.store.candidate('skill', match['files'], {
                            'refinement_input_only': True, 'source_id': match['selected_id']})
            evolution_started = time.monotonic()
            candidate = self._generate_gated_candidate(
                diagnosis, raw, anchors, previous, refinement_base, evolution_mode,
                clean['remaining'], isolated_trial=(
                    self.config.post_score_candidate_direct_score and post_score_failure))
            if candidate is None:
                return Decision(fallback_action, trigger, diagnosis_feedback).as_dict()
            if candidate is previous:
                return Decision('RETRY', trigger,
                                diagnosis_feedback + '\n' + self.feedback()).as_dict()
            if self.offline_validation_only:
                self.store.event({"kind": "offline_candidate_validated",
                                  "version": candidate['version'], "iters": self.last_iters,
                                  "installed": False, "actor_use_proven": False,
                                  "behavior_improvement_proven": False})
                return Decision(fallback_action, trigger, diagnosis_feedback).as_dict()
            candidate['receipt'] = self.installer.install(candidate)
            self.store.event({"kind": "candidate_installed", "iters": self.last_iters,
                              "version": candidate['version'], "receipt": candidate['receipt']})
            self._activate(candidate, previous)
            self.activation_iters[diagnosis.layer] = self.last_iters
            self.store.event({"kind": "actor_feedback_prepared", "segment": self.segment,
                              "iters": self.last_iters,
                              "active_versions": {diagnosis.layer: candidate['version']},
                              "feedback_delivered": False, "semantic_use_proven": False,
                              "delivery_boundary": "next_actor_request"})
            feedback = diagnosis_feedback + '\n' + self.feedback()
            if self.config.post_score_candidate_direct_score and post_score_failure:
                from mam.trial_execution import ISOLATED_SUBMISSION_POLICY
                feedback += '\nHost submission protocol:\n' + ISOLATED_SUBMISSION_POLICY
            return Decision('EVOLVE_' + diagnosis.layer.upper(), trigger, feedback).as_dict()
        except InsufficientMemoryEvidence as error:
            self.store.event({'kind': 'memory_candidate_deferred',
                              'iters': self.last_iters, 'reason': str(error),
                              'diagnosis': raw})
            return Decision(fallback_action, trigger, diagnosis_feedback).as_dict()
        except Exception as error:
            import traceback
            from mam.attribution_coverage import AttributionCoverageError
            if isinstance(error, AttributionCoverageError):
                self.store.event({'kind': 'attribution_coverage_incomplete',
                                  'iters': self.last_iters,
                                  'issues': error.coverage_issues,
                                  'partial_attribution': error.partial_attribution,
                                  'classification_admitted': False,
                                  'task_verdict': None})
            # Transport/adapter errors do not become evidence that the task failed.
            self.store.event({"kind": "evolution_error", "error_type": type(error).__name__,
                              "error": str(error),
                              "missing_fields": getattr(error, 'missing', []),
                              "traceback": traceback.format_exc(),
                              "candidate": candidate['version'] if candidate else None})
            if diagnosis_finished:
                return Decision(fallback_action, trigger, diagnosis_feedback).as_dict()
            return fallback.as_dict()
        finally:
            if not diagnosis_finished:
                self.budget.diagnosis_seconds += time.monotonic() - started
            if evolution_started is not None:
                self.budget.evolution_seconds += time.monotonic() - evolution_started
            self.save()

    def save(self):
        atomic_json(self.store.root / 'state.json', {
            "actor_iters": self.last_iters, "active": self.store.active(),
            "pending_behavior_validation": self.pending,
            "candidate_validation_history": self.candidate_validation_history,
            "budget": self.budget.summary(), "resume_scope": "same_live_vm",
            "cold_restart_supported": False,
            "environment_rollback_supported": bool(getattr(self, 'task_checkpoint_scope', None)),
            "rollback_scope": getattr(self, 'task_checkpoint_scope', 'component_pointer_only')})
        if self.progress:
            self.progress.ledger.save()
            atomic_json(self.store.root / 'progress_cost.json', self.progress.summary())

    def finish(self, result):
        if self.pending and result.status != 'done':
            self._rollback('Task ended without Verifier confirmation')
        self.last_iters = result.iters
        self.save()
        summary = {**self.budget.summary(), "actor_iters": result.iters,
                   "actor_turns": result.turns,
                   "programs_run": result.programs_run, "look_requests": result.looks,
                   "status": result.status, "resume_count": result.resumes,
                   "active": self.store.active(),
                   "pending_behavior_validation": bool(self.pending),
                   "environment_rollback_supported": bool(getattr(self, 'task_checkpoint_scope', None)),
                   "rollback_scope": getattr(self, 'task_checkpoint_scope', 'component_pointer_only')}
        if self.progress:
            summary['progress'] = self.progress.summary()
        summary['evidence_aware_verifier'] = self.config.evidence_aware_verifier
        atomic_json(self.store.root / 'summary.json', summary)
        return summary
