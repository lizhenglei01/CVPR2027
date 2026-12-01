"""Evidence-bound progress accounting; never a replacement for the Verifier."""
import ast
import hashlib
import json
import re
import time

from core.run_budget import current_budget
from mam.store import atomic_json
from mam.repair_evidence import exit_code, recorded_change, verifier_effect_confirmed, problem_key, linked_problem_key


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def program_identity(code):
    try:
        return ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        return re.sub(r'\s+', ' ', code).strip()


def requirement_goals(instruction):
    # Keep compound requirements intact rather than inventing atomic conditions.
    parts = [part.strip() for part in re.split(
        r'(?<=[.!?])\s+(?=[A-Z])|(?<=[。！？])|\n+', instruction) if part.strip()]
    return {f'G{i}': dict(goal_id=f'G{i}', requirement=quote, instruction_quote=quote,
                          source='user_instruction', inferred=False, status='unknown',
                          evidence=[], last_confirmed_progress=None, last_check=0,
                          failed_attempts=[], diagnosis=None, generation=0)
            for i, quote in enumerate(parts, 1) if quote}


class ProgressLedger:
    association_field = 'attempt'
    def __init__(self, instruction, config, root=None):
        self.instruction, self.config, self.root = instruction, config, root
        self.goals = requirement_goals(instruction)
        self.events = {}
        self.sequence = 0
        self.rejections = []
        self.reports = []
        self.last = {}

    def observe(self, event):
        self.sequence += 1
        ref = f'E{self.sequence}'
        row = {key: event[key] for key in (
            'kind', 'iters', 'code', 'stdout', 'infra_fail', 'observation', 'path',
            'image_paths', 'verdict', 'findings', 'doubts', 'items', 'exit_code',
            'action_event_id', 'artifact_changes') if key in event}
        row['ref'] = ref
        self.events[ref] = row
        if row['kind'] == 'verification':
            self.reports.append(row)
            if self.root:
                atomic_json(self.root / 'verifier_reports' / (ref + '.json'), row)
        return ref

    def _anchor(self, binding, fields, before=None):
        ref, quote = binding.get('ref'), binding.get('quote')
        row = self.events.get(ref)
        if (not row or not isinstance(quote, str) or len(quote.strip()) < 8
                or not any(quote in str(row.get(field, '')) for field in fields)
                or (before is not None and int(ref[1:]) > int(before[1:]))):
            raise ValueError('Missing, future, or nonliteral evidence binding')
        return row, quote

    def association_gaps(self, ref, annotations):
        """Incomplete fields may be completed; explicit uncertainty is respected."""
        if self.events[ref].get('verdict') != 'wrong':
            return []
        gaps = []
        for claim in annotations:
            if not isinstance(claim, dict):
                continue
            goal = self.goals.get(claim.get('goal_id'))
            if not goal or goal['status'] != 'unsatisfied' or claim.get('status') != 'unsatisfied' \
                    or claim.get('category', 'task') != 'task' \
                    or claim.get('instruction_quote') != goal['instruction_quote']:
                continue
            try:
                self._anchor({'ref': ref, 'quote': claim.get('report_quote')}, ('findings',), ref)
            except ValueError:
                continue
            field = claim.get(self.association_field)
            if not isinstance(field, dict) or not field or (
                    field.get('is_repair', True) is True
                    and problem_key(field.get('problem_binding'), self.events[ref]) is None):
                gaps.append(goal['goal_id'])
        return list(dict.fromkeys(gaps))

    def complete_associations(self, original, supplement, gaps):
        """Only fill the missing association, preserving the first report mapping."""
        additions = {}
        for row in supplement:
            if isinstance(row, dict) and row.get('goal_id') in gaps:
                additions.setdefault(row['goal_id'], []).append(row)
        merged = []
        for row in original:
            value = dict(row) if isinstance(row, dict) else row
            matches = additions.get(row.get('goal_id'), []) if isinstance(row, dict) else []
            if len(matches) == 1:
                extra = matches[0]
                if (extra.get('status') == row.get('status')
                        and extra.get('category', 'task') == row.get('category', 'task')
                        and extra.get('instruction_quote') == row.get('instruction_quote')
                        and isinstance(extra.get(self.association_field), dict)):
                    value[self.association_field] = extra[self.association_field]
            merged.append(value)
        return merged

    def update(self, ref, annotations):
        report = self.events[ref]
        if report['kind'] != 'verification':
            raise ValueError('Only original Verifier reports may update goal status')
        result = dict(goals=[], unknown=[], environment=[], failed_attempts=[], rejected=[],
                      signals=[])
        seen = set()
        for claim in annotations:
            try:
                goal = self.goals.get(claim.get('goal_id'))
                if not goal or claim.get('instruction_quote') != goal['instruction_quote']:
                    raise ValueError('Goal is not an exact original requirement')
                if goal['goal_id'] in seen:
                    raise ValueError('Duplicate goal annotation')
                seen.add(goal['goal_id'])
                status = claim.get('status')
                if status not in {'satisfied', 'unsatisfied', 'unknown'}:
                    raise ValueError('Invalid goal status')
                quote = claim.get('report_quote')
                self._anchor({'ref': ref, 'quote': quote}, ('findings',), before=ref)
                category = claim.get('category', 'task')
                if category not in {'task', 'environment'}:
                    raise ValueError('Invalid issue category')
                if ((report['verdict'] == 'unverified' and status == 'unsatisfied')
                        or category == 'environment'):
                    status = 'unknown'
                elif report['verdict'] == 'pass' and status == 'unsatisfied':
                    status = 'unknown'
                old = goal['status']
                goal['status'] = status
                goal['evidence'].append(dict(ref=ref, quote=quote, status=status,
                                             category=category))
                if status == 'satisfied':
                    if old != status:
                        goal['last_confirmed_progress'] = report['iters']
                        result['signals'].append(dict(kind='confirmed_goal_progress',
                                                      goal_id=goal['goal_id'], report_ref=ref))
                    goal['failed_attempts'] = []
                    goal['diagnosis'] = None
                    goal['generation'] += old != status
                elif status == 'unknown':
                    result['unknown'].append(goal['goal_id'])
                    if category == 'environment':
                        result['environment'].append(goal['goal_id'])
                    # Unknown evidence breaks a claim of continuously observed failure.
                    goal['failed_attempts'] = []
                elif old == 'unsatisfied':
                    try:
                        attempt = self._attempt(goal, claim.get('attempt') or {}, ref)
                        goal['failed_attempts'].append(attempt)
                        result['failed_attempts'].append(goal['goal_id'])
                        result['signals'].append(dict(kind='action_outcome_mismatch',
                            goal_id=goal['goal_id'], repair_ref=attempt['repair_ref'],
                            outcome_ref=attempt['outcome_ref'], report_ref=ref,
                            authority='original_verifier_not_actor_claim'))
                    except ValueError as error:
                        result['rejected'].append(dict(goal_id=goal['goal_id'], reason=str(error)))
                goal['last_check'] = report['iters']
                result['goals'].append(goal['goal_id'])
            except (ValueError, AttributeError, TypeError) as error:
                result['rejected'].append(dict(reason=str(error), annotation=claim))
        self.rejections.extend(result['rejected'])
        self.last = result
        self.save()
        return result

    def _attempt(self, goal, attempt, report_ref):
        repair, repair_quote = self._anchor(attempt.get('repair', {}), ('code',), report_ref)
        outcome, outcome_quote = self._anchor(
            attempt.get('outcome', {}), ('observation', 'stdout', 'findings'), report_ref)
        report = self.events[report_ref]
        verifier_outcome = outcome['kind'] == 'verification'
        if verifier_outcome and (outcome['ref'] != report_ref or outcome.get('verdict') != 'wrong'):
            raise ValueError('Verifier outcome must be the current failed inspection')
        if (repair['kind'] != 'program' or repair.get('infra_fail')
                or outcome['kind'] not in {'look', 'program', 'verification'}
                or outcome.get('infra_fail')
                or not goal['last_check'] < repair['iters'] <= outcome['iters'] <= report['iters']
                or int(repair['ref'][1:]) >= int(outcome['ref'][1:])):
            raise ValueError('Need a repair after the previous check and a later observed outcome')
        effect_quote = attempt.get('effect_report_quote')
        code = exit_code(repair)
        if code not in (None, 0) and not (recorded_change(repair)
                or verifier_effect_confirmed(effect_quote, report)):
            raise ValueError('Failed program has no recorded or Verifier-observed repair effect')
        problem = problem_key(attempt.get('problem_binding'), report)
        if problem is None:
            raise ValueError('Inspected target and failed property are not bound to the current report')
        prior_report = self.reports[-2] if len(self.reports) > 1 else {}
        observed_problem = problem
        problem = linked_problem_key(attempt, report, prior_report,
                                     goal['failed_attempts'][-1] if goal['failed_attempts'] else None)
        if problem is None:
            raise ValueError('This object/property failure was not established by the prior Verifier')
        method = attempt.get('method', '').strip().lower()
        if len(method) < 8:
            raise ValueError('Missing substantive repair method description')
        # Reject re-use of the same observation text or image, even with a new event id.
        observation = (outcome.get('findings') if verifier_outcome else
                       outcome.get('observation') or outcome.get('stdout')) or ''
        fingerprints = {digest(observation.strip())}
        fingerprints.update(str(path).rsplit('/', 1)[-1] for path in outcome.get('image_paths', []))
        previous = goal['failed_attempts']
        changed_problem = bool(previous and tuple(previous[-1].get('problem_key', ())) != problem)
        if changed_problem:
            previous = []
        identity = program_identity(repair['code'])
        for prior in previous:
            if (prior['method'] == method or prior['program_identity'] == identity
                    or fingerprints.intersection(prior['outcome_fingerprints'])):
                raise ValueError('Repeated method/code or reused outcome evidence')
        if previous:
            contrast = attempt.get('distinct_from_previous') or {}
            prior = previous[-1]
            prior_row, _ = self._anchor(contrast.get('prior_repair', {}), ('code',), report_ref)
            if (prior_row['ref'] != prior['repair_ref']
                    or not isinstance(contrast.get('reason'), str)
                    or len(contrast['reason'].strip()) < 16):
                raise ValueError('Need a grounded explanation of the substantive method change')
        if changed_problem:
            goal.setdefault('failure_history', []).extend(goal['failed_attempts'])
            goal['failed_attempts'] = []
            goal['diagnosis'] = None
        return dict(method=method, repair_ref=repair['ref'], repair_quote=repair_quote,
                    outcome_ref=outcome['ref'], outcome_quote=outcome_quote,
                    report_ref=report_ref, iters=report['iters'], program_identity=identity,
                    outcome_source='original_verifier' if verifier_outcome else outcome['kind'],
                    outcome_fingerprints=sorted(fingerprints),
                    distinct_from_previous=attempt.get('distinct_from_previous'),
                    effect_report_quote=effect_quote,
                    problem_key=list(problem),
                    observed_problem_key=list(observed_problem),
                    interpretation_source='bounded_report_extraction_not_independent_verification')

    def risk(self, event):
        updated = self.last.get('goals', []) if event['kind'] == 'verification' else []
        goals = [g for g in self.goals.values() if g['status'] == 'unsatisfied'
                 and len(g['failed_attempts']) >= self.config.goal_failed_attempts]
        allowed, suppressed = [], []
        for goal in goals:
            prior = goal['diagnosis']
            if prior and (event['iters'] - prior['iters'] < self.config.diagnosis_cooldown_iters
                          or len(goal['failed_attempts']) <= prior['attempts']):
                suppressed.append(goal['goal_id'])
            elif goal['goal_id'] in updated:
                allowed.append(goal['goal_id'])
        return dict(goal_ids=allowed, suppressed_goal_ids=suppressed,
                    request_evidence=self.last.get('unknown', []),
                    environment_goal_ids=self.last.get('environment', []),
                    signals=self.last.get('signals', []))

    def mark_diagnosed(self, ids, iters):
        for goal_id in ids:
            goal = self.goals[goal_id]
            goal['diagnosis'] = dict(iters=iters, attempts=len(goal['failed_attempts']))
        self.save()

    def payload(self, ref):
        # Include only already-observed events since the oldest relevant failure.
        checks = [g['last_check'] for g in self.goals.values() if g['last_check']]
        floor = min(checks, default=0)
        history = [row for row in self.events.values()
                   if row['iters'] >= floor or any(
                       row['ref'] == a['repair_ref'] for g in self.goals.values()
                       for a in g['failed_attempts'][-1:])]
        history = history[-40:]
        # Bound extraction context; literal anchors still refer to the retained originals.
        history = [{key: value[:self.config.evidence_chars] if isinstance(value, str)
                    else value for key, value in row.items()} for row in history]
        return dict(goals=list(self.goals.values()), events=history,
                    current_report_ref=ref, instruction=self.instruction)

    def snapshot(self):
        return dict(goals=list(self.goals.values()), last=self.last,
                    rejected_annotations=self.rejections,
                    report_refs=[row['ref'] for row in self.reports],
                    status_authority='original_verifier', environment_rollback=False)

    def save(self):
        if self.root:
            atomic_json(self.root / 'progress_ledger.json', self.snapshot())


EXTRACTION_PROMPT = '''Extract, do not independently judge, the original Verifier's report.
Return JSON {"annotations": [...]} using only the supplied prefix. An annotation is:
{"goal_id":"G1", "instruction_quote":"exact entire goal quote", "status":
"satisfied|unsatisfied|unknown", "category":"task|environment", "report_quote":
"exact current findings quote", "attempt": {"method":"substantive mechanism",
"repair":{"ref":"E1","quote":"exact executed code"}, "outcome":{"ref":"E2",
"quote":"exact later observed result supporting the current Verifier failure"},
"distinct_from_previous":{"prior_repair":{"ref":"E0","quote":"exact prior code"},
"reason":"why mechanisms differ, not variable names, formatting or parameters"}}}.
Do not add requirements, infer missing inspection, equate an Actor assertion with
verification, or claim unknown evidence proves failure. Network/VM/tool availability
faults are environment, not Skill defects. Unconfirmed requirements use unknown;
an overall unverified verdict cannot certify a failed repair.
Omit attempt if its execution or later failure evidence cannot be grounded. A changed
program alone is insufficient. A distinct method requires a semantic difference in
mechanism, not a paraphrased label. All quotes must be literal. Do not use future
events or scores. This extraction is evidence interpretation, not behavioral proof.
For outcome, use either a later Program.stdout/Look.observation, or the CURRENT
original Verifier's findings if verdict is wrong and it inspected the result after
the executed repair. A current failed inspection is valid outcome evidence; do not
reuse a previous report. report_quote must be from CURRENT findings, never copy a
quote from goal history. Use short exact quote spans, not entire programs/reports.
Only describe an attempt when the current failed inspection supports it. Unknown
or unavailable evidence is not a failed repair. Do not treat repeated no-op changes
as substantively different methods. A nonzero program exit does not erase captured
artifact_changes. Count such an action only when its change is tied to this goal
and the current Verifier inspected the resulting target. Historical actions without
captured changes require effect_report_quote: a literal CURRENT Verifier observation
confirming the resulting edited target, not an Actor stdout success assertion.
Each attempt must include problem_binding:{target_quote:string,property_quote:string}.
Both are short literal spans from CURRENT findings identifying the inspected object
and required property. Reuse spans also present in the preceding original WRONG
report. If the same object/property is described with different words, also give
previous_problem_binding:{target_quote,property_quote} from that preceding report,
same_problem_as_previous:true and problem_comparison_reason explaining how BOTH
objects and properties correspond. Match the prior accepted observed_problem_key
when it is the same defect. A new defect after fixing the earlier one is not a failed
repair of the earlier one. Different objects or properties are separate failures.'''


class ProgressTracker:
    """Optional extraction at Verifier boundaries only; all calls share MAM budget."""
    def __init__(self, instruction, config, root, model, budget):
        self.ledger = ProgressLedger(instruction, config, root)
        self.prompt = EXTRACTION_PROMPT
        if config.trigger_policy == 'event':
            from mam.event_progress import EventProgressLedger, SEMANTIC_PROMPT
            self.ledger = EventProgressLedger(instruction, config, root)
            self.prompt = SEMANTIC_PROMPT
        self.config, self.root, self.model, self.budget = config, root, model, budget
        self.calls, self.seconds, self.errors = 0, 0.0, 0
        self.skipped = []
        self.last_review = {}

    def observe(self, event, *, allow_model=True):
        ref = self.ledger.observe(event)
        if event['kind'] == 'verification':
            annotations = event.get('goal_annotations')
            unavailable_reason = 'structured_mapping_unavailable'
            if annotations is None and self.config.progress_parse_reports and allow_model:
                active = current_budget()
                rounds = active.rounds - active.turns if active and active.rounds else float('inf')
                can_parse = (event['remaining'] >= self.config.min_actor_remaining
                        and rounds >= self.config.min_actor_remaining + 5)
                unavailable_reason = 'insufficient_budget'
                if can_parse:
                    started = time.monotonic()
                    try:
                        payload = self.ledger.payload(ref)
                        gaps = []
                        for attempt in range(2):
                            if (active and active.rounds is not None and
                                    active.rounds - active.turns < self.config.min_actor_remaining + 5):
                                break
                            self.calls += 1
                            try:
                                request = (dict(payload, association_completion={
                                    'goal_ids': gaps, 'previous_annotations': annotations,
                                    'instruction': 'Fill only the missing repair association from these existing '
                                                   'actions and the CURRENT original report. Preserve goal status '
                                                   'and instruction quotes. If no repair is established, explicitly '
                                                   'state that; do not invent effects or decide task correctness.'})
                                           if gaps else payload)
                                raw = self.model.json(self.prompt, request, 'mam_progress_extract')
                                extracted = raw['annotations']
                                if not isinstance(extracted, list):
                                    raise ValueError('annotations must be a list')
                                annotations = (self.ledger.complete_associations(annotations, extracted, gaps)
                                               if gaps else extracted)
                                atomic_json(self.root / 'progress_parsing' / (ref + '.json'),
                                            dict(input=payload, output={'annotations': annotations}, attempts=attempt+1))
                                if gaps:
                                    atomic_json(self.root / 'progress_parsing' / (ref + '_association_completion.json'),
                                                dict(input=request, output=raw, attempts=attempt+1))
                                    break
                                gaps = self.ledger.association_gaps(ref, annotations)
                                if gaps and attempt == 0:
                                    continue
                                break
                            except Exception as error:
                                # An incomplete but valid first mapping remains
                                # available when its bounded completion fails.
                                if not gaps:
                                    annotations = None
                                self.errors += 1
                                unavailable_reason = 'parse_error'
                                failure = dict(error_type=type(error).__name__, error=str(error),
                                    attempt=attempt+1, raw_response=getattr(error, 'raw_response', None))
                                atomic_json(self.root / 'progress_parsing' /
                                            (ref + f'_attempt{attempt+1}_error.json'), failure)
                                atomic_json(self.root / 'progress_parsing' / (ref + '_error.json'), failure)
                    finally:
                        self.seconds += time.monotonic() - started
            if isinstance(annotations, list):
                self.ledger.update(ref, annotations)
            else:
                # Missing parsing is not new verification evidence. Preserve history,
                # but do not authorize a diagnosis using a stale goal mapping.
                self.ledger.last = dict(goals=[], unknown=[], environment=[], signals=[],
                    parsing_unavailable=True, reason=unavailable_reason, report_ref=ref)
                if event['verdict'] == 'unverified':
                    for goal in self.ledger.goals.values():
                        if goal['status'] == 'unsatisfied':
                            goal.setdefault('failure_history', []).extend(goal['failed_attempts'])
                            goal['status'] = 'unknown'
                            goal['failed_attempts'] = []
                            if 'failed_repairs' in goal:
                                goal['failed_repairs'] = 0
                            goal['last_check'] = event['iters']
                record = dict(report_ref=ref, iters=event['iters'], reason=unavailable_reason,
                              failure_records_preserved=event['verdict'] != 'unverified')
                self.skipped.append(record)
                atomic_json(self.root / 'progress_parsing' / (ref + '_unavailable.json'), record)
                self.ledger.save()
        self.last_review = self.ledger.risk(event)
        return self.last_review

    def summary(self):
        return dict(parser_calls=self.calls, parser_seconds=self.seconds,
                    parser_errors=self.errors, extra_calls_per_program=0,
                    unavailable_reports=self.skipped,
                    review=self.last_review,
                    goal_statuses={key: goal['status'] for key, goal in self.ledger.goals.items()})
