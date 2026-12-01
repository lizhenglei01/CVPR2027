"""Record the Verifier's report without making a second task judgment."""
import json
import re


MARKER = 'REQUIREMENT_EVIDENCE_JSON:'
REPORT_CONTRACT = '''
VERIFIER REQUIREMENT NOTES
You remain the original independent Verifier. Use your existing investigation tools;
do not create a second reviewer or consult a grader. Inventory every material
requirement in the original task and authoritative source materials. Distinguish
explicit requirements from interpretation. Do not invent exact values, editability
rules, formatting rules or an exhaustive-testing standard. Check the actual target
and required property. Existence of a capability, a global style, a valid package
or successful delivery does not prove a target's content or applied property.
Representative, proportionate checks can suffice. Ambiguous instructions and
incomplete observations are UNKNOWN, never automatically VIOLATED.

Include this JSON in your final findings/report after the literal marker
REQUIREMENT_EVIDENCE_JSON:
{"requirements":[{"instruction_quote":"literal original task excerpt",
"issue_id":"stable identifier for this specific issue",
"target":"actual object checked", "property":"required property checked",
"method":"actual investigation method", "status":"SATISFIED|UNKNOWN|VIOLATED",
"reason":"why the observation supports or does not support this property",
"evidence":[{"quote":"observed result or a faithful description of what you saw"}],
"next_check":"targeted missing check, or empty when resolved"}],
"uncovered_requirements":[]}
Keep your usual terminal verdict transport. A JSON verdict response may instead
put the same object in its top-level requirement_evidence field.
Link instruction_quote to the original task. Conditions
derived from a source document must cite its observed content in evidence and
remain linked to the original task. Describe actual tool/Look results from THIS
candidate inspection, not assertions, prior candidates, the opening or a report.
Include a short textual observation for visual findings. List untested material
requirements by their literal task excerpts in uncovered_requirements; declaring
an empty list is not itself proof of full coverage. SATISFIED needs affirmative
evidence; VIOLATED needs an observed contradiction; UNKNOWN names a missing check
and is not proof of a faulty Skill. PASS only when all material requirements are
SATISFIED; FAIL/wrong for a concrete VIOLATED requirement, otherwise UNVERIFIED.
You alone decide the task verdict. These notes support diagnosis; their format
or literal quotation matching cannot override your terminal verdict.
Keep issue_id stable when rechecking the same specific issue, even if its target
description changes. Use different IDs for different defects within one requirement.
An issue fixed and later replaced by a different problem needs a new ID.
'''


def report_text(obj):
    text = str(obj.get('findings', ''))
    if isinstance(obj.get('requirement_evidence'), dict):
        text += '\n' + MARKER + '\n' + json.dumps(obj['requirement_evidence'])
    return text


def observation_payload(text):
    """Remove harness reminders/counters; they are not new source observations."""
    if text.startswith('PROGRAM OUTPUT ('):
        if not re.match(r'PROGRAM OUTPUT \(exit 0, (?![^)]*TIMED OUT)', text):
            return ''
        text = text.partition(':\n')[2]
    tail = text.rsplit('\n\n', 1)
    if len(tail) == 2 and 'Reply with ONE JSON object:' in tail[1]:
        text = tail[0]
    text = text.split('\n\nYOUR PLAN:', 1)[0]
    return '' if text.strip() == '(no output)' else text


def current_observations(transcript, *, payload_only=False):
    """Only results delivered after an investigation action are witnesses."""
    from core.actor import Look, Program, parse_turn
    from llm.client import parse_object
    witnesses = []
    for previous, message in zip(transcript, transcript[1:]):
        if previous.get('role') != 'assistant' or message.get('role') != 'user':
            continue
        content = previous.get('content')
        if not isinstance(content, str):
            continue
        action = parse_turn(content)
        obj = parse_object(content) or {}
        observed = (isinstance(action, Look) or
                    (isinstance(action, Program) and action.lang != 'verifier-report') or
                    bool(obj.get('probes')) or bool(obj.get('look')))
        if not observed:
            continue
        text = message.get('content', '')
        if isinstance(text, list):
            text = '\n'.join(block.get('text', '') for block in text
                             if isinstance(block, dict) and block.get('type') == 'text')
        if isinstance(text, str):
            if payload_only:
                text = observation_payload(text)
                hashes = [item.get('sha256', '') for item in message.get('_rsiagent_images', [])
                          if isinstance(item, dict)]
                if hashes:
                    text += '\nObserved image digests: ' + json.dumps(hashes)
                if not text.strip() or text.strip() == '(no output)':
                    continue
            witnesses.append(text)
    return witnesses


def record_report(raw_verdict, text):
    """Parse optional notes for logging; never synthesize task judgments."""
    raw, errors = {}, []
    try:
        if text.count(MARKER) != 1:
            raise ValueError('Expected one requirement-evidence JSON section')
        raw, _ = json.JSONDecoder().raw_decode(text.split(MARKER, 1)[1].lstrip())
        if not isinstance(raw, dict) or not isinstance(raw.get('requirements'), list):
            raise ValueError('Missing requirement list')
    except (ValueError, TypeError) as error:
        errors.append(str(error))
        raw = {}
    return {'raw_verdict': raw_verdict, 'verdict': raw_verdict,
            'requirements': [row for row in raw.get('requirements', [])
                             if isinstance(row, dict)],
            'raw_report': text, 'raw_alignment': raw, 'parse_errors': errors,
            'verdict_source': 'verifier', 'coverage_verified': False,
            'semantic_correctness_verified_by_code': False}


def assess_report(instruction, raw_verdict, text, observations):
    """Offline citation diagnostics only. Not used by the online Verifier."""
    errors, rows, raw, uncovered = [], [], {}, []
    try:
        if text.count(MARKER) != 1:
            raise ValueError('Expected one requirement-evidence JSON section')
        raw, _ = json.JSONDecoder().raw_decode(text.split(MARKER, 1)[1].lstrip())
        if not isinstance(raw, dict) or not isinstance(raw.get('requirements'), list):
            raise ValueError('Missing requirement list')
        uncovered = raw.get('uncovered_requirements')
        if not isinstance(uncovered, list) or not all(
                isinstance(q, str) and q.strip() and q in instruction for q in uncovered):
            uncovered = []
            raise ValueError('Missing or invalid coverage declaration')
        for index, claim in enumerate(raw['requirements']):
            row = dict(claim) if isinstance(claim, dict) else {}
            problems = []
            quote = row.get('instruction_quote')
            if not isinstance(quote, str) or not quote.strip() or quote not in instruction:
                problems.append('Requirement is not anchored in the original task')
            if row.get('status') not in {'SATISFIED', 'UNKNOWN', 'VIOLATED'}:
                problems.append('Invalid requirement status')
            for field in ('target', 'property', 'method', 'reason'):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    problems.append('Missing ' + field)
            bindings = row.get('evidence', [])
            if not isinstance(bindings, list):
                bindings = []
                problems.append('Invalid evidence list')
            validated = []
            for binding in bindings:
                value = binding.get('quote') if isinstance(binding, dict) else None
                matches = [i for i, witness in enumerate(observations)
                           if isinstance(value, str) and len(value.strip()) >= 8
                           and value in witness]
                validated.append({'quote': value, 'observation_indices': matches,
                                  'literal_anchor_valid': bool(matches)})
            if any(not binding['literal_anchor_valid'] for binding in validated):
                problems.append('Evidence quote is not in a current tool observation')
            if row.get('status') != 'UNKNOWN' and not validated:
                problems.append('Resolved status has no observed evidence')
            if row.get('status') == 'UNKNOWN' and not str(row.get('next_check', '')).strip():
                problems.append('Unknown requirement has no targeted next check')
            row['evidence'], row['validation_errors'] = validated, problems
            if problems:
                errors.extend({'row': index, 'error': error} for error in problems)
            rows.append(row)
        if not rows:
            raise ValueError('Empty requirement inventory')
    except (ValueError, TypeError) as error:
        errors.append({'row': None, 'error': str(error)})
    return {'raw_verdict': raw_verdict, 'verdict': raw_verdict, 'requirements': rows,
            'validation_errors': errors, 'raw_report': text, 'raw_alignment': raw,
            'uncovered_requirements': uncovered, 'verdict_source': 'verifier',
            'coverage_verified': False, 'semantic_correctness_verified_by_code': False}


def aligned_findings(instruction, verdict, findings, observations=()):
    """Compatibility entry point: attach notes, preserve all Verifier decisions."""
    from core.verifier import carry_findings
    output = carry_findings(str(findings), findings)
    output.requirement_evidence = record_report(verdict, str(findings))
    output.investigation_observations = list(observations)
    return verdict, output


class EvidenceSink:
    """Record optional notes without validating or changing the Verifier report."""
    def __init__(self, sink, instruction, session, history_start):
        self.sink, self.instruction = sink, instruction
        self.session, self.history_start = session, history_start

    def __getattr__(self, name):
        return getattr(self.sink, name)

    def save_verify2(self, n, verdict, findings, transcript=None):
        observations = current_observations(
            (transcript if transcript is not None else self.session)[self.history_start:],
            payload_only=True)
        verdict, findings = aligned_findings(self.instruction, verdict, findings, observations)
        self.last_report = verdict, findings
        self.sink.save_verify2(n, verdict, findings, transcript)
