"""One source-grounded counter-hypothesis per premise of a historical claim.

This is an opt-in alternative to the legacy free-form basis challenger.  The
model identifies atomic operands; code validates their quotes and constructs
the counter-hypotheses.  It never treats the claim's conclusion as an operand.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

from mam.decision_premise_probe import (
    MAX_QUERIES, MAX_TESTS, _search_run_transcript, _valid_literal_query,
    recover_judgment_basis,
)
from mam.offline import instruction_from_run


ATOMIC_PREMISE_PROMPT = """Extract only the distinct factual operands that the
Verifier actually used to reach the supplied decision. Do not propose new
reasons, exceptions, extensions, alternative documents, or hypotheses. A
conclusion is never one of its own premises. For a comparison, extract each
value used in the comparison separately, including the value chosen as the
comparison reference. The value's applicability is a question to investigate,
not an additional invented premise. Keep only operands stated in the quoted
Verifier record; if an operand is missing, report it in missing_operands.

Return JSON:
{"conclusion_marker_quote": "short exact substring expressing the conclusion",
 "premises": [{"basis_index": integer, "value_quote": "exact substring of that
 basis's quote containing one asserted value", "subject": string,
 "attribute": string, "challenge_kind": "value|applicability|inference|support",
 "search_queries": ["literal search strings"]}],
 "missing_operands": [string]}

Each premise must point to one supplied basis_index and one asserted value.
Choose challenge_kind=value when the source value or document identity is the
key uncertainty; choose applicability when the key uncertainty is whether a
stated value is authorized for this task. A verbatim quotation of the original
task is a fixed requirement anchor, not a value to doubt. If the Verifier's
factual basis and that task anchor do not by themselves entail the decision,
select the factual basis span and challenge_kind=inference: the needed bridge
from that fact to the decision is what must be checked. One basis quote may
contain both a premise and a conclusion; select only the premise span as
value_quote. Search queries are for retrieval only. Do not include the
decision itself as a premise.
Choose challenge_kind=support when the Verifier accepts that a field was filled
but says the filled value lacks independent evidence. The counter-question is
whether the original task or authorized sources actually support that value,
not whether the value has already been proved false.
"""


ATOMIC_ASSESSMENT_PROMPT = """For each fixed, premise-specific counter-
hypothesis, assess only the supplied same-run history excerpts. Do not invent
another counter-hypothesis or treat a partial answer as settling a wider
question. Direct tool output may establish what a historical file contained;
an Agent assertion cannot establish that a date, file, or rule was authorized
for this task. Return JSON:
{"assessments":[{"basis_index":integer,
 "status":"SUPPORTED|REFUTED|UNRESOLVED", "finding":string,
 "missing_fact":string,
 "citations":[{"message_index":integer,"quote":"exact substring"}]}]}
Only return REFUTED when the cited observation settles the entire fixed
counter-hypothesis. If it settles only one aspect, return UNRESOLVED.
"""


PREMISE_REVIEW_PROMPT = """You are the pre-investigation Judge. Audit the
atomic decomposition against the COMPLETE original Verifier record and the
selected decision. Do this BEFORE any counter-hypothesis or evidence probe.
The proposed premises and recovered basis are fallible suggestions, not facts.

Identify every independent material judgment within the selected decision.
For each, preserve the object, field or relation, asserted value, and the
Verifier's reason. If one sentence judges two independently checkable fields,
return two rows. A clipped conjunction, generic phrase such as 'based on
assumptions', or a statement with no identifiable object and field is not an
atomic judgment. Repair it using exact spans of the full Verifier record.
If several field judgments share a reason, attach that reason to the field
rows; do not create extra rows that challenge the reason as if it were a
third field value.
Separate a reported field value from the Verifier's judgment about that value:
"value was entered" is an observation; "value lacks support" is an
evidence-gap judgment, not a claim that the value is wrong. Mark such rows
challenge_kind=support so the later investigation tests the missing-support
judgment for each field.
Do not add a claim the Verifier did not make; do not decide whether it is true.

Return JSON:
{"review_status":"COMPLETE|UNCERTAIN",
 "conclusion_marker_quote":"exact short conclusion span in verifier_record",
 "shared_reason_quote":"exact reason span in verifier_record, or empty string",
 "corrected_premises":[
   {"judgment_quote":"exact span of verifier_record expressing the full
      judgment to investigate",
    "premise_quote":"exact span of verifier_record expressing the factual
      operand or asserted value to investigate",
    "field_quote":"exact field or relation name within judgment_quote",
    "value_quote":"exact non-conclusion value span within premise_quote",
    "verifier_basis_quotes":["exact Verifier-record spans cited as reasons
      for this field judgment; empty if none stated; these are assertions,
      not verified facts"],
    "basis_gaps":["specific direct evidence still needed to test those reasons"],
    "subject":string,"attribute":string,
    "challenge_kind":"value|applicability|inference|support",
    "search_queries":[string]}],
 "initial_premise_reviews":[{"proposal_index":integer,
    "disposition":"retained|repaired|discarded","reason":string}],
 "uncovered_judgments":["exact spans still not represented"],
 "reason":string}

Every initial proposed premise must receive a review entry. COMPLETE requires
one separate corrected row for every independently checkable judgment in the
selected decision and an empty uncovered_judgments list. If you cannot make
that determination from this record, return UNCERTAIN; do not guess.
"""


PREMISE_REVIEW_REPAIR_PROMPT = PREMISE_REVIEW_PROMPT + """
Your prior review failed the program's source/atomicity gate. Correct the
entire review using the original Verifier record. The validation error is a
constraint, not evidence that any judgment is true or false. Return the same
JSON schema; do not add a new target just to replace a rejected reason row.
"""


def _review_premises(raw: dict, initial_rows: list[dict],
                     verifier_text: str, task_instruction: str,
                     verifier_path: Path, run_id: str) -> tuple[dict, list[dict], list[dict]]:
    """Validate Judge corrections against the record before producing probes."""
    review = {'status': 'UNKNOWN', 'reason': 'invalid_review', 'raw': raw}
    if not isinstance(raw, dict):
        return review, [], []
    marker = raw.get('conclusion_marker_quote')
    shared_reason = raw.get('shared_reason_quote')
    rows = raw.get('corrected_premises')
    pending = raw.get('uncovered_judgments')
    dispositions = raw.get('initial_premise_reviews')
    if (raw.get('review_status') != 'COMPLETE'
            or not isinstance(marker, str) or not marker.strip()
            or marker not in verifier_text
            or not isinstance(shared_reason, str)
            or (shared_reason and shared_reason not in verifier_text)
            or not isinstance(rows, list)
            or not rows or len(rows) > MAX_TESTS
            or not isinstance(pending, list) or pending
            or not isinstance(dispositions, list)):
        review['reason'] = 'review_incomplete_or_unanchored'
        return review, [], []
    expected = set(range(len(initial_rows)))
    seen_indices = set()
    for item in dispositions:
        if (not isinstance(item, dict) or type(item.get('proposal_index')) is not int
                or item['proposal_index'] not in expected
                or item['proposal_index'] in seen_indices
                or item.get('disposition') not in {'retained', 'repaired', 'discarded'}
                or not isinstance(item.get('reason'), str)):
            review['reason'] = 'initial_premise_review_invalid'
            return review, [], []
        seen_indices.add(item['proposal_index'])
    if seen_indices != expected:
        review['reason'] = 'initial_premise_not_accounted_for'
        return review, [], []
    digest = sha256(verifier_path.read_bytes()).hexdigest()
    corrected_basis, corrected_selection, seen = [], [], set()
    for item in rows:
        if not isinstance(item, dict):
            review['reason'] = 'invalid_corrected_row'
            return review, [], []
        judgment, premise, field, value = (item.get('judgment_quote'),
            item.get('premise_quote'), item.get('field_quote'),
            item.get('value_quote'))
        subject, attribute = item.get('subject'), item.get('attribute')
        kind = item.get('challenge_kind')
        basis_quotes = item.get('verifier_basis_quotes')
        basis_gaps = item.get('basis_gaps')
        if (not all(isinstance(x, str) and x.strip() for x in
                    (judgment, premise, field, value, subject, attribute))
                or judgment not in verifier_text or premise not in verifier_text
                or field not in judgment or value not in premise
                or re.match(r'(?i)^\s*(?:and|or)\b', value)
                or marker.casefold() in value.casefold()
                or kind not in {'value', 'applicability', 'inference', 'support'}
                or not isinstance(basis_quotes, list)
                or any(not isinstance(q, str) or not q.strip()
                       or q not in verifier_text for q in basis_quotes)
                or not isinstance(basis_gaps, list)
                or any(not isinstance(g, str) or not g.strip()
                       for g in basis_gaps)
                or not (basis_quotes or basis_gaps)
                or (subject.casefold(), attribute.casefold(), value.casefold()) in seen):
            review['reason'] = 'corrected_row_not_atomic_or_unanchored'
            return review, [], []
        if shared_reason and value in shared_reason:
            review['reason'] = 'shared_reason_used_as_independent_target'
            return review, [], []
        seen.add((subject.casefold(), attribute.casefold(), value.casefold()))
        corrected_basis.append({'role': f'{subject}: {field}', 'value': value,
                                'quote': premise, 'judgment_quote': judgment,
                                'reviewer_attribute': attribute,
                                'verifier_basis_quotes': basis_quotes,
                                'basis_gaps': basis_gaps,
                                'source_path': str(verifier_path), 'sha256': digest,
                                'run_id': run_id,
                                'source_type': 'verifier_assertion'})
        corrected_selection.append({
            'basis_index': len(corrected_basis) - 1, 'value_quote': value,
            'subject': subject, 'attribute': field, 'challenge_kind': kind,
            'search_queries': item.get('search_queries', [])})
    accepted, rejected = _atomic_premises(
        {'conclusion_marker_quote': marker, 'premises': corrected_selection},
        corrected_basis, verifier_text, task_instruction)
    if rejected or len(accepted) != len(rows):
        review['reason'] = 'corrected_rows_failed_atomic_gate'
        review['rejected'] = rejected
        return review, [], []
    review = {'status': 'COMPLETE', 'reason': raw.get('reason', ''),
              'conclusion_marker_quote': marker,
              'shared_reason_quote': shared_reason,
              'initial_premise_reviews': dispositions,
              'corrected_premises': rows, 'uncovered_judgments': []}
    return review, corrected_basis, accepted


def _verifier_text(path: Path) -> str:
    payload = path.read_bytes()
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return payload.decode('utf-8', 'replace')
    findings = parsed.get('findings') if isinstance(parsed, dict) else None
    return findings if isinstance(findings, str) and findings else payload.decode('utf-8', 'replace')


def _decision_message_index(run: Path, verifier_text: str) -> int | None:
    """Prevent post-decision observations from entering this shadow check."""
    data = json.loads((run / 'transcript.json').read_text())
    messages = data.get('messages', [])
    if not isinstance(messages, list):
        return None
    marker = verifier_text[:120].strip()
    if len(marker) < 20:
        return None
    for index, message in enumerate(messages):
        if isinstance(message, dict) and marker in str(message.get('content', '')):
            return index
    return None


def _atomic_premises(raw: dict, basis: list[dict], verifier_text: str,
                     task_instruction: str) -> tuple[list[dict], list[dict]]:
    marker = raw.get('conclusion_marker_quote') if isinstance(raw, dict) else None
    if not isinstance(marker, str) or len(marker.strip()) < 3 or marker not in verifier_text:
        return [], [{'reason': 'missing_anchored_conclusion_marker'}]
    rows = raw.get('premises', [])
    if not isinstance(rows, list):
        return [], [{'reason': 'invalid_premises_list'}]
    accepted, rejected, seen = [], [], set()
    for row in rows[:MAX_TESTS + 3]:
        if not isinstance(row, dict):
            rejected.append({'reason': 'invalid_premise', 'row': row})
            continue
        index = row.get('basis_index')
        value = row.get('value_quote')
        subject = row.get('subject')
        attribute = row.get('attribute')
        kind = row.get('challenge_kind')
        if (type(index) is not int or index < 0 or index >= len(basis)
                or index in seen or not isinstance(value, str) or not value.strip()
                or value not in basis[index]['quote']
                or marker.casefold() in value.casefold()
                or value.casefold() in task_instruction.casefold()
                or not isinstance(subject, str) or not subject.strip()
                or not isinstance(attribute, str) or not attribute.strip()
                or kind not in {'value', 'applicability', 'inference', 'support'}):
            rejected.append({'reason': 'unanchored_duplicate_or_conclusion', 'row': row})
            continue
        # If the cited basis sentence contains the conclusion, a selected
        # non-conclusion span can only challenge the inference, not that whole
        # sentence as if it were an independent observation.
        if marker.casefold() in basis[index]['quote'].casefold():
            kind = 'inference'
        seen.add(index)
        queries = row.get('search_queries', [])
        if not isinstance(queries, list):
            queries = []
        queries = list(dict.fromkeys(q.strip() for q in [value, *queries]
                                         if _valid_literal_query(q)))[:MAX_QUERIES]
        accepted.append({'premise_id': f'p{len(accepted) + 1}',
                         'basis_index': index, 'basis': basis[index],
                         'value_quote': value, 'subject': subject.strip(),
                         'attribute': attribute.strip(), 'challenge_kind': kind,
                         'search_queries': queries})
        if len(accepted) >= MAX_TESTS:
            break
    return accepted, rejected


def investigate_atomic_judgment_basis(decision: str, verifier_record_path: Path,
                                      run: Path, model_json, *,
                                      assess_history: bool = True,
                                      review_premises: bool = True) -> dict:
    """Keep the old basis recovery; constrain subsequent hypotheses to operands."""
    run = run.resolve(strict=True)
    record = verifier_record_path.resolve(strict=True)
    recovered = recover_judgment_basis(
        decision, record, run, model_json, search_history=assess_history)
    verifier_text = _verifier_text(record)
    task_instruction = instruction_from_run(run)
    raw = model_json(ATOMIC_PREMISE_PROMPT,
                     {'decision': decision, 'verifier_record': verifier_text,
         'task_instruction': task_instruction,
                      'extracted_basis': recovered['verifier_basis']},
                     'mam_atomic_premise_selection')
    initial_premises, rejected = _atomic_premises(
        raw, recovered['verifier_basis'], verifier_text, task_instruction)
    premise_review = {'status': 'SKIPPED', 'reason': 'legacy_atomic_baseline'}
    reviewed_basis = []
    if review_premises:
        reviewed = model_json(PREMISE_REVIEW_PROMPT,
            {'decision': decision, 'verifier_record': verifier_text,
             'task_instruction': task_instruction,
             'recovered_basis': recovered['verifier_basis'],
             'proposed_premises': raw.get('premises', []) if isinstance(raw, dict) else [],
             'initial_gate_accepted': initial_premises,
             'initial_gate_rejected': rejected},
            'mam_atomic_premise_judge_review')
        premise_review, reviewed_basis, premises = _review_premises(
            reviewed, raw.get('premises', []) if isinstance(raw, dict)
            and isinstance(raw.get('premises'), list) else [],
            verifier_text, task_instruction, record, run.name)
        if (premise_review['status'] != 'COMPLETE'
                and isinstance(reviewed, dict)
                and reviewed.get('review_status') == 'COMPLETE'):
            retry = model_json(PREMISE_REVIEW_REPAIR_PROMPT,
                {'decision': decision, 'verifier_record': verifier_text,
                 'task_instruction': task_instruction,
                 'recovered_basis': recovered['verifier_basis'],
                 'proposed_premises': raw.get('premises', []) if isinstance(raw, dict) else [],
                 'previous_review': reviewed,
                 'validation_error': premise_review['reason']},
                'mam_atomic_premise_judge_review_repair')
            premise_review, reviewed_basis, premises = _review_premises(
                retry, raw.get('premises', []) if isinstance(raw, dict)
                and isinstance(raw.get('premises'), list) else [],
                verifier_text, task_instruction, record, run.name)
            premise_review['repair_attempted'] = True
        if premise_review['status'] != 'COMPLETE':
            premises = []
    else:
        premises = initial_premises
    cutoff = _decision_message_index(run, verifier_text)
    challenges = []
    for premise in premises:
        value = premise['value_quote']
        if premise['challenge_kind'] == 'value':
            counter = (f'The Verifier\'s asserted value {value} may not match '
                       'the relevant source for this task.')
            supports = f'Direct source evidence for the same object shows a different value from {value}.'
            refutes = f'Direct source evidence for the same object confirms the value {value}.'
        else:
            if premise['challenge_kind'] == 'support':
                counter = (f'The Verifier\'s claim that the recorded '
                           f'{premise["attribute"]} value {value} lacks independent '
                           'support may be wrong.')
                supports = (f'Task-authorized source evidence or the actual field '
                            f'meaning supports recording {value} for '
                            f'{premise["attribute"]}.')
                refutes = (f'A sufficiently complete check of the relevant '
                           f'authorized sources finds no support for {value} '
                           f'in {premise["attribute"]}; missing evidence alone '
                           'does not establish that the value is false.')
            elif premise['challenge_kind'] == 'applicability':
                counter = f'The Verifier\'s use of {value} may not be applicable to this task.'
                supports = f'Task-authorized context specifies a different applicable value from {value}.'
                refutes = f'Task-authorized context explicitly makes {value} applicable to this premise.'
            else:
                counter = (f'The cited premise {value} may not entail the decision '
                           f'{decision} under the original task requirement.')
                supports = 'The original requirement permits the target outcome despite the cited premise.'
                refutes = 'The original requirement explicitly makes the cited premise disqualifying.'
        hits = (_search_run_transcript(run, premise['search_queries'])
                if assess_history and cutoff is not None else [])
        hits = [hit for hit in hits if hit['message_index'] <= cutoff]
        challenges.append({'basis_index': premise['basis_index'],
                           'premise_id': premise['premise_id'],
                           'basis': premise['basis'],
                           'counter_hypothesis': counter,
                           'challenge_kind': premise['challenge_kind'],
                           'search_queries': premise['search_queries'],
                           'supports_counter_if': supports,
                           'refutes_counter_if': refutes,
                           'history_hits': hits, 'status': 'UNRESOLVED'})
    if challenges and assess_history:
        assessed = model_json(ATOMIC_ASSESSMENT_PROMPT,
            {'decision': decision, 'challenges': challenges},
            'mam_atomic_premise_evidence_assessment')
        assessments = assessed.get('assessments', []) if isinstance(assessed, dict) else []
        for row in assessments if isinstance(assessments, list) else []:
            if not isinstance(row, dict):
                continue
            target = next((x for x in challenges if x['basis_index'] == row.get('basis_index')), None)
            if target is None:
                continue
            citations = []
            for citation in row.get('citations', []):
                if not isinstance(citation, dict):
                    continue
                hit = next((h for h in target['history_hits']
                            if h['message_index'] == citation.get('message_index')
                            and isinstance(citation.get('quote'), str)
                            and citation['quote'] in h['excerpt']), None)
                if hit:
                    citations.append({'message_index': hit['message_index'],
                                      'quote': citation['quote'],
                                      'role': hit['role'],
                                      'direct_tool_output': hit['direct_tool_output'],
                                      'source_path': hit['source_path'],
                                      'sha256': hit['sha256']})
            if citations:
                requested = row.get('status')
                # A historical assertion can raise a question, but cannot close it.
                decisive = any(c['direct_tool_output'] for c in citations)
                target['status'] = (requested if requested in {'SUPPORTED', 'REFUTED'} and decisive
                                    else 'UNRESOLVED')
                target['finding'] = str(row.get('finding', ''))
                target['missing_fact'] = str(row.get('missing_fact', ''))
                target['citations'] = citations
    return {'status': ('ASSESSED' if assess_history else 'GENERATED')
                      if challenges else 'UNKNOWN',
            'mode': 'atomic_premises', 'basis_recovery': recovered,
            'premise_review': premise_review,
            'reviewed_basis': reviewed_basis,
            'initial_atomic_premises': initial_premises,
            'atomic_premises': premises, 'rejected_premises': rejected,
            'missing_operands': raw.get('missing_operands', []) if isinstance(raw, dict) else [],
            'challenges': challenges, 'decision_message_index': cutoff,
            'history_scope': ('through_decision' if assess_history and cutoff is not None
                              else 'not_searched'),
            'judgment_correctness_evaluated': False, 'same_run_only': True}
