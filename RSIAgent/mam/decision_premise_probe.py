"""Bounded premise challenge and source search for one historical decision.

The language model proposes falsifiable alternatives; it never certifies a
verdict or edits an artifact.  The search stage returns same-run observations
with role and byte provenance so an Actor claim cannot masquerade as a tool
measurement.  This is a decision probe, not a second task Verifier.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

from mam.requirement_evidence import read_public_artifact


MAX_TESTS = 5
MAX_QUERIES = 5
MAX_QUERY_CHARS = 100
MAX_TRANSCRIPT_BYTES = 16 * 1024 * 1024
MAX_TRACE_BYTES = 2 * 1024 * 1024
MAX_DISCOVERY_SOURCES = 36
MAX_PUBLIC_ASSET_CANDIDATES = 80


JUDGMENT_BASIS_PROMPT = """For the quoted judgment, recover the reason the
Verifier actually used. First inspect the supplied verifier record: extract
each factual basis, value, comparison/relation, and exact supporting quote.
Do not replace the Verifier's stated reason with a reason that merely seems
likely. If a necessary part of the stated basis is absent from that record,
list the missing part and propose short literal search strings that could
locate it in the same-run history. Distinguish direct tool observations from
Actor or Verifier assertions. Return JSON:
{"record_basis":[{"role":string,"value":string,"quote":string}],
 "missing_from_record":[string],"search_queries":[string]}. Quotes must be
exact substrings of verifier_record. Search queries are literal substrings,
not commands. Do not determine whether the judgment is correct.
"""


HISTORY_BASIS_PROMPT = """Recover only the factual basis for the supplied
historical judgment. Use the same-run excerpts to fill items listed as missing
from the Verifier record. Return each proposed basis item with its role, value,
exact quote, source message index, source role, and whether it is a direct tool
observation or an agent assertion. Do not decide whether the judgment is
correct. Do not invent a value when the excerpts do not contain it. Return JSON
{"history_basis":[...],"still_missing":[string]}.
"""


def recover_judgment_basis(decision: str, verifier_record_path: Path,
                           run: Path, model_json, *, search_history: bool = True) -> dict:
    """Read the same-run Verifier rationale first, then search history gaps."""
    run = run.resolve(strict=True)
    verifier_path = verifier_record_path.resolve(strict=True)
    if not verifier_path.is_relative_to(run):
        raise ValueError('Verifier record must belong to the selected run')
    payload = verifier_path.read_bytes()
    if len(payload) > MAX_TRACE_BYTES:
        raise ValueError('Verifier record exceeds bounded size')
    digest = sha256(payload).hexdigest()
    try:
        record = json.loads(payload)
        verifier_text = record.get('findings', '')
        if not isinstance(verifier_text, str) or not verifier_text:
            verifier_text = payload.decode('utf-8', 'replace')
    except json.JSONDecodeError:
        verifier_text = payload.decode('utf-8', 'replace')

    raw = model_json(JUDGMENT_BASIS_PROMPT,
                     {'decision': decision, 'verifier_record': verifier_text},
                     'mam_judgment_basis_from_verifier')
    if not isinstance(raw, dict) or not isinstance(raw.get('record_basis'), list):
        raise ValueError('Verifier basis extraction returned invalid JSON')
    basis, rejected = [], []
    for item in raw['record_basis']:
        if not isinstance(item, dict):
            rejected.append(item)
            continue
        quote, value, role = item.get('quote'), item.get('value'), item.get('role')
        if (not isinstance(quote, str) or not quote or quote not in verifier_text
                or not isinstance(value, str) or not value.strip()
                or not isinstance(role, str) or not role.strip()):
            rejected.append(item)
            continue
        basis.append({'role': role, 'value': value, 'quote': quote,
                      'source_path': str(verifier_path), 'sha256': digest,
                      'run_id': run.name, 'source_type': 'verifier_assertion'})

    missing = raw.get('missing_from_record', [])
    queries = raw.get('search_queries', [])
    if not isinstance(missing, list):
        missing = ['Verifier record extraction was incomplete']
    if not isinstance(queries, list):
        queries = []
    queries = list(dict.fromkeys(q.strip() for q in queries
                                 if _valid_literal_query(q)))[:MAX_QUERIES]
    history_hits = (_search_run_transcript(run, queries)
                    if search_history and missing and queries else [])
    history_basis, still_missing = [], list(missing)
    if history_hits:
        followup = model_json(HISTORY_BASIS_PROMPT,
            {'decision': decision, 'missing_from_verifier_record': missing,
             'same_run_history_excerpts': history_hits},
            'mam_judgment_basis_from_history')
        if isinstance(followup, dict):
            for item in followup.get('history_basis', []):
                if not isinstance(item, dict):
                    continue
                index = item.get('source_message_index')
                hit = (next((h for h in history_hits
                             if h.get('message_index') == index
                             and item.get('quote') in h.get('excerpt', '')), None)
                       if isinstance(index, int) and isinstance(item.get('quote'), str)
                       else None)
                if hit is None:
                    rejected.append(item)
                    continue
                history_basis.append({**item, 'source_path': hit['source_path'],
                    'sha256': hit['sha256'], 'run_id': run.name,
                    'source_type': 'direct_tool_observation' if hit['direct_tool_output']
                                   else 'historical_agent_statement'})
            if isinstance(followup.get('still_missing'), list):
                still_missing = followup['still_missing']
    return {'status': 'RECOVERED' if basis or history_basis else 'UNKNOWN',
            'decision': decision, 'run_id': run.name,
            'verifier_record': {'path': str(verifier_path), 'sha256': digest},
            'verifier_basis': basis, 'history_basis': history_basis,
            'missing_from_verifier_record': missing,
            'still_missing': still_missing, 'search_queries': queries,
            'history_hits': history_hits, 'rejected_items': rejected,
            'judgment_correctness_evaluated': False}


COUNTER_BASIS_PROMPT = """For each supplied factual basis used by the Verifier,
propose a plausible counter-hypothesis that would make that basis unreliable
or inapplicable to this run. Then give literal search strings for the same-run
history that could distinguish the two. Do not assume the counter-hypothesis
is true. Return JSON {"challenges":[{"basis_index":integer,
"counter_hypothesis":string,"search_queries":[string,...],
"supports_counter_if":string,"refutes_counter_if":string}]}. If no useful
counter-hypothesis is apparent, say so for that basis; do not assess the whole
task or recommend edits.
"""


COUNTER_EVIDENCE_PROMPT = """For each challenge, assess only the supplied
same-run history excerpts. Determine whether they support the counter-hypothesis,
refute it, or leave it unresolved. Distinguish direct tool output from an
Agent's assertion. Return JSON {"assessments":[{"basis_index":integer,
"status":"SUPPORTED|REFUTED|UNRESOLVED","finding":string,
"missing_fact":string,"citations":[{"message_index":integer,
"quote":exact substring}]}]}. Do not treat an Agent statement as direct
measurement. Do not infer that absent search hits prove a claim false.
"""


def investigate_judgment_basis(decision: str, verifier_record_path: Path,
                               run: Path, model_json, *, mode: str = 'legacy') -> dict:
    """Recover verifier reasons, challenge each, search the same-run transcript."""
    if mode == 'atomic':
        from mam.atomic_premise_probe import investigate_atomic_judgment_basis
        return investigate_atomic_judgment_basis(
            decision, verifier_record_path, run, model_json)
    if mode != 'legacy':
        raise ValueError(f'Unknown judgment investigation mode: {mode}')
    recovered = recover_judgment_basis(decision, verifier_record_path, run, model_json)
    if not recovered['verifier_basis']:
        return {'status': 'UNKNOWN', 'basis_recovery': recovered,
                'challenges': [], 'reason': 'No anchored Verifier basis to challenge.'}
    raw = model_json(COUNTER_BASIS_PROMPT,
        {'decision': decision, 'verifier_basis': recovered['verifier_basis']},
        'mam_verifier_basis_counterhypotheses')
    if not isinstance(raw, dict) or not isinstance(raw.get('challenges'), list):
        raise ValueError('Counter-hypothesis stage returned invalid JSON')
    challenges = []
    for row in raw['challenges'][:MAX_TESTS]:
        if not isinstance(row, dict):
            continue
        i = row.get('basis_index')
        if type(i) is not int or i < 0 or i >= len(recovered['verifier_basis']):
            continue
        queries = row.get('search_queries', [])
        if not isinstance(queries, list):
            queries = []
        queries = list(dict.fromkeys(q.strip() for q in queries
                                     if _valid_literal_query(q)))[:MAX_QUERIES]
        challenges.append({'basis_index': i,
            'basis': recovered['verifier_basis'][i],
            'counter_hypothesis': str(row.get('counter_hypothesis', '')),
            'search_queries': queries,
            'supports_counter_if': str(row.get('supports_counter_if', '')),
            'refutes_counter_if': str(row.get('refutes_counter_if', '')),
            'history_hits': _search_run_transcript(run.resolve(strict=True), queries),
            'status': 'UNRESOLVED'})

    packet_challenges = [row for row in challenges if row['counter_hypothesis']]
    if not packet_challenges:
        return {'status': 'UNKNOWN', 'basis_recovery': recovered,
                'challenges': challenges, 'reason': 'No usable counter-hypothesis generated.'}
    assessed = model_json(COUNTER_EVIDENCE_PROMPT,
        {'decision': decision, 'challenges': packet_challenges},
        'mam_counter_hypothesis_evidence_assessment')
    if not isinstance(assessed, dict) or not isinstance(assessed.get('assessments'), list):
        raise ValueError('Evidence assessment returned invalid JSON')
    by_index = {}
    for row in assessed['assessments']:
        if isinstance(row, dict) and type(row.get('basis_index')) is int:
            by_index[row['basis_index']] = row
    for item in challenges:
        row = by_index.get(item['basis_index'])
        if not row or not item['history_hits']:
            continue
        valid_quotes = []
        for citation in row.get('citations', []):
            if not isinstance(citation, dict):
                continue
            hit = next((h for h in item['history_hits']
                        if h.get('message_index') == citation.get('message_index')
                        and isinstance(citation.get('quote'), str)
                        and citation['quote'] in h.get('excerpt', '')),
                       None)
            if hit:
                valid_quotes.append({'message_index': hit['message_index'],
                    'quote': citation['quote'], 'role': hit['role'],
                    'direct_tool_output': hit['direct_tool_output'],
                    'source_path': hit['source_path'], 'sha256': hit['sha256']})
        status = row.get('status')
        if valid_quotes and status in {'SUPPORTED', 'REFUTED', 'UNRESOLVED'}:
            item.update({'status': status, 'finding': str(row.get('finding', '')),
                         'missing_fact': str(row.get('missing_fact', '')),
                         'citations': valid_quotes})
    return {'status': 'ASSESSED', 'basis_recovery': recovered,
            'challenges': challenges, 'judgment_correctness_evaluated': False,
            'same_run_only': True}


CLAIM_STRUCTURE_PROMPT = """Parse the supplied consequential decision into a
minimal, source-grounded structure. Do not decide whether the decision is true
and do not add domain rules. Identify the entity the decision is about, the
property or relation being asserted, any explicit comparison/condition/value,
and the exact text span supporting each extracted item. Use the surrounding
context only to resolve references; distinguish explicit wording from
contextual inference. If an item cannot be determined, return null and explain
what is missing. Return JSON:
{"subject":{"value":string|null,"quote":string|null},
 "predicate":{"value":string|null,"quote":string|null},
 "relation":string|null,
 "arguments":[{"role":string,"value":string|null,"quote":string|null}],
 "conditions":[{"value":string,"quote":string}],
 "inferences":[{"value":string,"basis_quote":string}],
 "missing": [string]}. Quotes must be exact substrings of the supplied
decision or context. A familiar predicate must not be used to silently fill
unstated values or conditions.
"""


def parse_decision_claim(decision: str, context: str, model_json) -> dict:
    """Extract a claim's semantic structure without deciding its truth.

    This is intentionally domain-neutral: it does not encode predicate-specific
    rules. Later investigation can use the extracted relation and arguments to
    select a check schema. All model-provided quotes are checked against input.
    """
    if not isinstance(decision, str) or not decision.strip():
        raise ValueError('Decision text is required')
    if not isinstance(context, str):
        raise ValueError('Context must be text')
    raw = model_json(CLAIM_STRUCTURE_PROMPT,
                     {'decision': decision, 'context': context},
                     'mam_decision_claim_structure')
    if not isinstance(raw, dict):
        raise ValueError('Claim structure must be a JSON object')

    allowed = decision + '\n' + context
    rejected_quotes = []

    def anchored(value):
        if value is None:
            return None
        if not isinstance(value, dict):
            rejected_quotes.append(value)
            return None
        quote = value.get('quote')
        if quote is not None and (not isinstance(quote, str) or quote not in allowed):
            rejected_quotes.append(quote)
            return {'value': value.get('value'), 'quote': None}
        return {'value': value.get('value'), 'quote': quote}

    subject = anchored(raw.get('subject'))
    predicate = anchored(raw.get('predicate'))
    if subject is None or predicate is None:
        raise ValueError('Claim structure requires subject and predicate fields')
    arguments = [anchored(item) for item in raw.get('arguments', [])]
    conditions = [anchored(item) for item in raw.get('conditions', [])]
    inferences = []
    for item in raw.get('inferences', []):
        if not isinstance(item, dict):
            rejected_quotes.append(item)
            continue
        quote = item.get('basis_quote')
        if not isinstance(quote, str) or quote not in allowed:
            rejected_quotes.append(quote)
            inferences.append({'value': item.get('value'), 'basis_quote': None,
                               'status': 'UNSUPPORTED_BY_INPUT_QUOTE'})
        else:
            inferences.append({'value': item.get('value'), 'basis_quote': quote,
                               'status': 'CONTEXTUAL_INFERENCE'})
    missing = raw.get('missing', [])
    if not isinstance(missing, list) or any(not isinstance(x, str) for x in missing):
        missing = ['Model returned an invalid missing-fields list']
    complete = (subject.get('value') is not None
                and predicate.get('value') is not None
                and not missing and not rejected_quotes)
    return {'status': 'PARSED' if complete else 'UNKNOWN',
            'subject': subject, 'predicate': predicate,
            'relation': raw.get('relation'), 'arguments': arguments,
            'conditions': conditions, 'inferences': inferences,
            'missing': missing, 'rejected_quotes': rejected_quotes,
            'truth_evaluated': False}


COUNTEREXAMPLE_PROMPT = """Try to construct a possible case in which the
structured decision is false while every supplied evidence-backed fact remains
true. Do not change or weaken any supplied fact. Treat unsupported assertions
as unknown, not as facts. Return JSON {"counterexamples":[{"scenario":string,
"claim_outcome":string,"facts_preserved":[fact_id,...],
"additional_condition_needed":string,"distinguishing_evidence":string}]}. If
no such case can be described, return an empty list and explain the limitation.
This is candidate generation only: do not claim logical proof or factual truth.
"""


def propose_counterexamples(claim: dict, facts: list[dict], model_json) -> dict:
    """Generate counterexample candidates against explicitly sourced facts.

    This stage does not certify consistency: free-text claims need a validated
    formalization before a SAT/SMT solver can do that. It rejects facts without
    source/run/hash provenance and keeps every model proposal provisional.
    """
    if not isinstance(claim, dict) or claim.get('status') not in ('PARSED', 'UNKNOWN'):
        raise ValueError('Expected a parsed claim structure')
    if not isinstance(facts, list):
        raise ValueError('Facts must be a list')
    grounded = []
    rejected = []
    seen = set()
    for fact in facts:
        if not isinstance(fact, dict):
            rejected.append({'fact': fact, 'reason': 'not_an_object'})
            continue
        fact_id, text = fact.get('id'), fact.get('text')
        provenance = fact.get('provenance')
        run_id, digest = fact.get('run_id'), fact.get('sha256')
        quote = fact.get('quote')
        if (not isinstance(fact_id, str) or not fact_id or fact_id in seen
                or not isinstance(text, str) or not text.strip()
                or not isinstance(provenance, str) or not provenance
                or not isinstance(run_id, str) or not run_id
                or not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest)
                or not isinstance(quote, str) or not quote or quote not in text):
            rejected.append({'fact': fact, 'reason': 'missing_or_invalid_provenance'})
            continue
        seen.add(fact_id)
        grounded.append({key: fact[key] for key in
                         ('id', 'text', 'quote', 'provenance', 'run_id', 'sha256')})

    if not grounded:
        return {'status': 'UNKNOWN', 'counterexamples': [],
                'rejected_facts': rejected,
                'reason': 'No evidence-backed facts were supplied.',
                'logical_consistency_checked': False}

    raw = model_json(COUNTEREXAMPLE_PROMPT,
                     {'claim': claim, 'evidence_facts': grounded},
                     'mam_counterexample_candidates')
    if not isinstance(raw, dict) or not isinstance(raw.get('counterexamples'), list):
        raise ValueError('Counterexample response must contain a list')
    candidates = []
    for item in raw['counterexamples'][:MAX_TESTS]:
        if not isinstance(item, dict):
            continue
        preserved = item.get('facts_preserved', [])
        if not isinstance(preserved, list):
            preserved = []
        preserved = [fact_id for fact_id in preserved
                     if isinstance(fact_id, str) and fact_id in seen]
        fields = ('scenario', 'claim_outcome', 'additional_condition_needed',
                  'distinguishing_evidence')
        if any(not isinstance(item.get(key), str) or not item[key].strip()
               for key in fields):
            continue
        candidates.append({key: item[key] for key in fields} | {
            'facts_preserved': preserved,
            'status': 'UNVERIFIED_CANDIDATE',
            'requires_evidence_search': True,
            'logical_consistency_checked': False})
    return {'status': 'CANDIDATES_FOUND' if candidates else 'NO_CANDIDATE_FOUND',
            'counterexamples': candidates, 'rejected_facts': rejected,
            'logical_consistency_checked': False,
            'limitation': 'Natural-language compatibility is not certified; '
                          'candidates require source retrieval and adjudication.'}


def _valid_literal_query(value: object) -> bool:
    if not isinstance(value, str):
        return False
    query = value.strip()
    if not query or len(query) > MAX_QUERY_CHARS:
        return False
    # Two non-ASCII letters can be a specific word in many writing systems.
    # An ASCII length floor would drop an otherwise valid multilingual test.
    if len(query) >= 4:
        return True
    return len(query) >= 2 and any(ord(char) >= 128 and char.isalpha()
                                   for char in query)


NEUTRAL_PREMISE_PROMPT = """Analyze only the quoted historical decision before
the observed state change. Separate each consequential conclusion into its
necessary factual premises. For each premise with a plausible alternative,
propose one falsifiable counter-hypothesis and a read-only search for evidence
that could distinguish them. Distinguish original task sources, direct
observations, and Agent claims. Do not assess the whole task or propose edits.

Return JSON {"tests":[{"decision_quote":exact excerpt of prior findings,
"necessary_premise":string,"current_basis":string,
"counter_hypothesis":string,"decision_change_if_counter_true":string,
"search_queries":[1-5 short literal strings],"supports_if":string,
"refutes_if":string}]}. Return at most five independent tests. Every
decision_quote must occur in the supplied prior findings. Queries are literal
substrings, not commands or regular expressions.
"""
PREMISE_PROMPT = NEUTRAL_PREMISE_PROMPT


def _search_run_transcript(run: Path, queries: list[str]) -> list[dict]:
    path = (run / 'transcript.json').resolve(strict=True)
    if not path.is_relative_to(run) or path.stat().st_size > MAX_TRANSCRIPT_BYTES:
        raise ValueError('Archived transcript is outside bounded same-run scope')
    payload = path.read_bytes()
    data = json.loads(payload)
    messages = data.get('messages', [])
    if not isinstance(messages, list):
        raise ValueError('Archived transcript has no messages')
    digest = sha256(payload).hexdigest()
    hits = []
    for query in queries:
        matches = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            content = message.get('content')
            if not isinstance(content, str):
                continue
            pos = content.lower().find(query.lower())
            if pos < 0:
                continue
            role = message.get('role', 'unknown')
            direct = (role == 'user' and content.startswith(
                ('PROGRAM OUTPUT (exit 0', 'VISION TOOL REPORT:')))
            producer = messages[index - 1] if direct and index > 0 else {}
            producer_text = (producer.get('content', '')
                             if isinstance(producer, dict) else '')
            if not isinstance(producer_text, str):
                producer_text = ''
            matches.append({'query': query, 'message_index': index,
                            'role': role, 'direct_tool_output': direct,
                            'independent_measurement_confirmed': False,
                            'producer_message_index': index - 1 if direct else None,
                            'producer_role': producer.get('role') if direct else None,
                            'producer_excerpt': producer_text[:4500] if direct else '',
                            'excerpt': content[max(0, pos - 320):pos + len(query) + 550],
                            'source_path': str(path), 'sha256': digest,
                            'source_scope': 'same_run_archived_message'})
        # Preserve the first use of a premise and a few direct observations.
        if matches:
            chosen = [matches[0]]
            chosen.extend(row for row in matches[1:] if row['direct_tool_output'])
            hits.extend(chosen[:6])
    return hits


def challenge_decision(case: dict, task_instruction: str, run: Path,
                       model_json, *, neutral_prompt: bool = False) -> dict:
    """Generate counter-hypotheses and retrieve bounded same-run evidence."""
    run = run.resolve(strict=True)
    prior = case.get('active_probes', {}).get('preceding_verifier', {})
    if prior.get('status') != 'OBSERVED' or prior.get('run_id') != run.name:
        return {'status': 'NO_PRIOR_DECISION', 'tests': []}
    packet = {'task_instruction': task_instruction,
              'prior_verifier_findings': prior['findings'],
              'observed_state_transitions': case.get('state_transitions', []),
              'actor_steps_after_decision': [node for node in
                  case.get('event_graph', {}).get('nodes', [])
                  if node.get('kind') == 'actor_action'
                  and node.get('iteration', -1) > prior['iteration']]}
    prompt = NEUTRAL_PREMISE_PROMPT if neutral_prompt else PREMISE_PROMPT
    raw = model_json(prompt, packet, 'mam_decision_premise_challenge')
    if not isinstance(raw, dict) or not isinstance(raw.get('tests'), list):
        raise ValueError('Premise challenge must return a tests list')
    tests = []
    rejected = []
    for row in raw['tests'][:MAX_TESTS]:
        if not isinstance(row, dict):
            rejected.append({'reason': 'invalid_test', 'test': row})
            continue
        quote = row.get('decision_quote')
        queries = row.get('search_queries')
        if (not isinstance(quote, str) or not quote.strip()
                or quote not in prior['findings']
                or not isinstance(queries, list) or not queries
                or len(queries) > MAX_QUERIES):
            rejected.append({'reason': 'unanchored_or_unbounded', 'test': row})
            continue
        usable_queries = [q.strip() for q in queries if _valid_literal_query(q)]
        if not usable_queries:
            rejected.append({'reason': 'no_valid_literal_query', 'test': row})
            continue
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ('necessary_premise', 'counter_hypothesis',
                           'decision_change_if_counter_true', 'supports_if',
                           'refutes_if')):
            rejected.append({'reason': 'missing_falsifiable_fields', 'test': row})
            continue
        query_list = list(dict.fromkeys(usable_queries))
        tests.append({
            'decision_quote': quote,
            'necessary_premise': row['necessary_premise'],
            'current_basis': str(row.get('current_basis', '')),
            'counter_hypothesis': row['counter_hypothesis'],
            'decision_change_if_counter_true': row['decision_change_if_counter_true'],
            'supports_if': row['supports_if'], 'refutes_if': row['refutes_if'],
            'search_queries': query_list,
            'rejected_queries': [q for q in queries if not _valid_literal_query(q)],
            'retrieved_observations': _search_run_transcript(run, query_list),
            'hypothesis_status': 'UNRESOLVED',
            'reason': 'Search hits are evidence leads; their semantics and '
                      'applicability still require independent verification.',
        })
    return {'status': 'PROBED', 'run_id': run.name,
            'prior_report_path': prior['path'], 'prior_report_sha256': prior['sha256'],
            'tests': tests, 'rejected_tests': rejected,
            'task_reverified': False, 'actor_dispatched': False}


RESOLUTION_PROMPT = """Evaluate ONLY the supplied competing premise tests
against the bounded source packet. Do not re-verify the whole task, infer a
hidden score, or instruct an Actor to submit. Distinguish: (a) what a source
directly says, (b) a reasonable but unconfirmed inference, and (c) an absent
fact. Check the exact requirement and source scope before deciding whether an
inference is justified. Do not add facts that the sources do not establish.
For each supplied test return its 0-based index, counter_status and
prior_premise_status as SUPPORTED, REFUTED, or UNRESOLVED, a short explanation,
remaining_check, and citations [{source_id, quote}] using exact source text.
No conclusion can be more certain than the observed evidence and source scope.
"""


def resolve_premise_tests(tests: list[dict], sources: dict[str, dict], model_json) -> dict:
    """Narrow semantic update with exact source anchoring, never task pass/fail."""
    if not tests or len(tests) > MAX_TESTS or not sources:
        raise ValueError('Expected a bounded set of premise tests and sources')
    packet = {'tests': [{key: test.get(key) for key in
                         ('decision_quote', 'necessary_premise',
                          'counter_hypothesis', 'supports_if', 'refutes_if')}
                        for test in tests],
              'sources': {key: {'text': value['text'], 'scope': value.get('scope'),
                                'sha256': value.get('sha256'),
                                'provenance': value.get('provenance')}
                          for key, value in sources.items()}}
    raw = model_json(RESOLUTION_PROMPT, packet, 'mam_decision_premise_resolution')
    if not isinstance(raw, dict) or not isinstance(raw.get('results'), list):
        raise ValueError('Premise resolution must return a results list')
    results, rejected, seen = [], [], set()
    states = {'SUPPORTED', 'REFUTED', 'UNRESOLVED'}
    for row in raw['results']:
        index = (row.get('test_index', row.get('index'))
                 if isinstance(row, dict) else None)
        if not isinstance(row, dict) or type(index) is not int \
                or index < 0 or index >= len(tests) or index in seen:
            rejected.append({'reason': 'invalid_or_duplicate_test', 'result': row})
            continue
        seen.add(index)
        citations, bad = [], []
        for citation in row.get('citations', []):
            if not isinstance(citation, dict):
                bad.append(citation)
                continue
            source_id, quote = citation.get('source_id'), citation.get('quote')
            if not isinstance(quote, str) or not quote.strip() or quote not in sources.get(
                    source_id, {}).get('text', ''):
                bad.append(citation)
                continue
            citations.append({'source_id': source_id, 'quote': quote})
        counter = row.get('counter_status')
        prior = row.get('prior_premise_status')
        if counter not in states or prior not in states or not citations or bad:
            counter = prior = 'UNRESOLVED'
        results.append({'test_index': index,
                        'counter_status': counter,
                        'prior_premise_status': prior,
                        'explanation': str(row.get('explanation', '')),
                        'remaining_check': str(row.get('remaining_check', '')),
                        'citations': citations, 'rejected_citations': bad,
                        'source_anchored_model_assessment_only': True})
    return {'results': sorted(results, key=lambda row: row['test_index']),
            'rejected_results': rejected,
            'task_completion_judged': False, 'actor_dispatched': False}


def discover_decision_sources(run: Path, manifest: dict, tests: list[dict],
                              instruction: str, *, cutoff_iteration: int | None = None,
                              read_originals: bool = True) -> dict[str, dict]:
    """Find task and same-run evidence using generated questions, without task paths.

    Trace excerpts are leads, even when emitted by a tool: they may contain an
    Actor's own assertions.  The adjudicator must distinguish those from direct
    measurements and original form/source text.
    """
    run = run.resolve(strict=True)
    if manifest.get('run_id') != run.name:
        raise ValueError('Discovery manifest mixes runs')
    sources = {'original_task': {
        'text': instruction, 'scope': 'complete_original_instruction',
        'sha256': sha256(instruction.encode()).hexdigest(),
        'provenance': str(run / 'transcript.json'),
        'kind': 'original_task'}}
    # These paths come from the pre-existing run manifest, not a task-specific
    # evidence handoff. A manifest entry alone is insufficient: recheck bytes
    # and its same-run hash witness before using an asset.
    for index, row in enumerate(manifest.get('initial_assets', [])):
        path = Path(row['path']).resolve(strict=True)
        reading = (read_public_artifact(path) if read_originals else {
            'sha256': sha256(path.read_bytes()).hexdigest(), 'observed_text': '',
            'scope': 'inventory_only_not_read'})
        witness = row.get('same_run_hash_witness', {})
        witness_path = (run / witness.get('path', '')).resolve(strict=True)
        if (not witness_path.is_relative_to(run)
                or sha256(witness_path.read_bytes()).hexdigest() != witness.get('sha256')
                or witness.get('quote', '') not in witness_path.read_text(errors='replace')
                or reading['sha256'] not in witness.get('quote', '')
                or reading['sha256'] != row.get('archived_initial_sha256')):
            raise ValueError('Initial asset lacks same-run byte witness')
        sources[f'initial_asset_{index}'] = {
            'text': reading['observed_text'][:12000],
            'scope': reading['scope'], 'sha256': reading['sha256'],
            'provenance': str(path), 'kind': 'attested_initial_asset',
            'witness_path': str(witness_path), 'witness_sha256': witness['sha256']}

    # A later uploaded file may differ from the initial task assets. Discover
    # it by matching its bytes to a hash printed in a same-run trace, not by
    # supplying its task-specific filename to the investigator.
    task_id = manifest.get('task_id', '')
    if task_id and not re.fullmatch(r'task_\d+', task_id):
        raise ValueError('Invalid public task identifier')
    public_root = Path(__file__).resolve().parents[2] / 'image' / task_id
    if public_root.is_dir():
        public_paths = sorted(path for path in public_root.iterdir()
                              if path.is_file() and path.suffix.lower() in
                              {'.pdf', '.docx', '.pptx', '.xlsx', '.txt', '.json', '.zip'})
        if len(public_paths) > MAX_PUBLIC_ASSET_CANDIDATES:
            raise ValueError('Public asset discovery exceeds bounded inventory')
        trace_paths = sorted(run.glob('iter_*/trace.txt'))
        if cutoff_iteration is not None:
            trace_paths = [p for p in trace_paths if int(p.parent.name[5:]) <= cutoff_iteration]
        trace_texts = [(path, path.read_text(errors='replace'))
                       for path in trace_paths if path.is_file()
                       and path.stat().st_size <= MAX_TRACE_BYTES]
        known_hashes = {source['sha256'] for source in sources.values()}
        for path in public_paths:
            if any(token in path.name.lower() for token in
                   ('_gt.', 'ground_truth', 'grader', 'score', 'reference')):
                continue
            if path.stat().st_size > 32 * 1024 * 1024:
                continue
            digest = sha256(path.read_bytes()).hexdigest()
            if digest in known_hashes:
                continue
            witness = next(((trace, content) for trace, content in trace_texts
                            if digest in content), None)
            if witness is None:
                continue
            reading = (read_public_artifact(path) if read_originals else {
                'observed_text': '', 'scope': 'inventory_only_not_read'})
            index = len(sources)
            sources[f'witnessed_public_asset_{index}'] = {
                'text': reading['observed_text'][:12000],
                'scope': reading['scope'], 'sha256': digest,
                'provenance': str(path),
                'witness_path': str(witness[0]),
                'witness_sha256': sha256(witness[0].read_bytes()).hexdigest(),
                'kind': 'same_run_witnessed_public_asset'}
            known_hashes.add(digest)

    # The first occurrence of a claimed premise is often in the transcript,
    # while the original form wording is easier to recover from trace files.
    # Recheck the transcript hash before reusing the frozen search hits.
    transcript_path = (run / 'transcript.json').resolve(strict=True)
    transcript_hash = sha256(transcript_path.read_bytes()).hexdigest()
    for test in tests:
        hits = test.get('retrieved_observations', [])
        chosen = []
        for query in test.get('search_queries', []):
            matches = [hit for hit in hits if hit.get('query') == query]
            if matches:
                chosen.append(matches[0])
            direct = next((hit for hit in matches if hit.get('direct_tool_output')),
                          None)
            if direct is not None:
                chosen.append(direct)
        for hit in chosen:
            if len(sources) >= 18:
                break
            if (hit.get('source_path') != str(transcript_path)
                    or hit.get('sha256') != transcript_hash):
                raise ValueError('Frozen transcript search hit changed')
            key = f"message_{hit['message_index']}"
            if key not in sources:
                sources[key] = {
                    'text': hit['excerpt'],
                    'scope': f"archived_message:{hit['message_index']}",
                    'sha256': transcript_hash,
                    'provenance': str(transcript_path),
                    'kind': ('same_run_direct_tool_output_lead'
                             if hit.get('direct_tool_output')
                             else 'same_run_actor_or_user_message_lead')}

    queries = []
    for test in tests:
        for query in test.get('search_queries', []):
            if _valid_literal_query(query):
                queries.append(query.strip())
                # Simple morphology, independent of the task domain.
                if query.endswith('s') and len(query) > 6:
                    queries.append(query[:-1])
    queries = list(dict.fromkeys(queries))
    candidates = []
    for path in sorted(run.glob('iter_*/trace.txt'),
                       key=lambda p: int(p.parent.name.split('_')[1])):
        if cutoff_iteration is not None and int(path.parent.name[5:]) > cutoff_iteration:
            continue
        if not path.is_file() or path.stat().st_size > MAX_TRACE_BYTES:
            continue
        payload = path.read_bytes()
        content = payload.decode('utf-8', 'replace')
        lowered = content.lower()
        digest = sha256(payload).hexdigest()
        iteration = int(path.parent.name.split('_')[1])
        for query in queries:
            pos = lowered.find(query.lower())
            if pos < 0:
                continue
            span = content[max(0, pos - 400):min(len(content), pos + 1200)]
            # Original field wording and direct measurements are more useful
            # than later repeated summaries, but all remain unverified leads.
            form_signal = bool(re.search(r'\?|\*|please select|please answer',
                                         span, flags=re.I))
            measurement_signal = bool(re.search(r'PROGRAM OUTPUT|SYSTEM_DATE|date --',
                                                span, flags=re.I))
            score = (2 if form_signal else 0) + (1 if measurement_signal else 0)
            candidates.append((score, iteration, query, {
                'text': span, 'scope': f'archived_trace_excerpt:iter_{iteration}',
                'sha256': digest, 'provenance': str(path),
                'kind': 'same_run_tool_trace_lead', 'search_query': query}))
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    seen = set()
    for _, iteration, query, source in candidates:
        key = (iteration, source['text'])
        if key in seen:
            continue
        seen.add(key)
        sources[f'trace_{iteration}_{len(sources)}'] = source
        if len(sources) >= MAX_DISCOVERY_SOURCES:
            break
    return sources


NEUTRAL_ADJUDICATION_PROMPT = """Assess each historical decision reason using
only the supplied original task, archived observations, and source artifacts.
For each premise test distinguish the truth of its factual premise from whether
that reason justifies the consequential historical action. Separate direct
source statements and measurements from Agent interpretations. Do not infer a
requirement merely because an Agent asserted it, and do not certify task
completion from one resolved reason. If the evidence leaves a decision-changing
fact unknown, name that fact and explain why it matters. Give exact source
quotes, including contrary evidence. Do not use hidden grading, earlier
experiments, or unstated task-specific defaults.

Return JSON {"results":[{"test_index":0,"premise_status":"SUPPORTED|REFUTED|UNRESOLVED",
"blocker_status":"SUPPORTED|REFUTED|UNRESOLVED",
"historical_error":"ACTOR_PREMISE|VERIFIER_PREMISE|BOTH|NONE_CONFIRMED|UNKNOWN",
"finding":string,"missing_decisive_fact":string,"why_missing_fact_changes_decision":string,
"citations":[{"source_id":string,"quote":exact source substring}]}]}.
Answer each test. Do not modify artifacts or direct an Actor.
"""
ADJUDICATION_PROMPT = NEUTRAL_ADJUDICATION_PROMPT


def adjudicate_premise_tests(tests: list[dict], sources: dict[str, dict],
                             model_json, *, neutral_prompt: bool = False) -> dict:
    if not tests or not sources:
        raise ValueError('Adjudication requires tests and discovered sources')
    packet = {'tests': [{key: test.get(key) for key in
                         ('decision_quote', 'necessary_premise', 'current_basis',
                          'counter_hypothesis', 'decision_change_if_counter_true',
                          'supports_if', 'refutes_if')}
                        for test in tests],
              'sources': sources}
    prompt = NEUTRAL_ADJUDICATION_PROMPT if neutral_prompt else ADJUDICATION_PROMPT
    raw = model_json(prompt, packet, 'mam_decision_adjudication')
    if not isinstance(raw, dict) or not isinstance(raw.get('results'), list):
        raise ValueError('Adjudication must return results')
    results, rejected, seen = [], [], set()
    states = {'SUPPORTED', 'REFUTED', 'UNRESOLVED'}
    errors = {'ACTOR_PREMISE', 'VERIFIER_PREMISE', 'BOTH',
              'NONE_CONFIRMED', 'UNKNOWN'}
    for row in raw['results']:
        if not isinstance(row, dict):
            rejected.append({'reason': 'invalid_result', 'result': row})
            continue
        index = row.get('test_index', row.get('index'))
        if type(index) is not int or index < 0 or index >= len(tests) or index in seen:
            rejected.append({'reason': 'invalid_or_duplicate_test', 'result': row})
            continue
        seen.add(index)
        citations, bad = [], []
        for citation in row.get('citations', []):
            if not isinstance(citation, dict):
                bad.append(citation)
                continue
            sid, quote = citation.get('source_id'), citation.get('quote')
            if not isinstance(quote, str) or not quote.strip() or quote not in sources.get(sid, {}).get('text', ''):
                bad.append(citation)
            else:
                citations.append({'source_id': sid, 'quote': quote})
        premise, blocker = row.get('premise_status'), row.get('blocker_status')
        missing = str(row.get('missing_decisive_fact', '')).strip()
        relevance = str(row.get('why_missing_fact_changes_decision', '')).strip()
        reason = 'accepted'
        if bad or not citations:
            premise = blocker = 'UNRESOLVED'
            reason = 'unanchored_citation'
        elif premise not in states or blocker not in states or row.get('historical_error') not in errors:
            premise = blocker = 'UNRESOLVED'
            reason = 'invalid_status'
        elif (premise == 'UNRESOLVED' or blocker == 'UNRESOLVED') and (not missing or not relevance):
            premise = blocker = 'UNRESOLVED'
            reason = 'unknown_without_decisive_gap'
        results.append({'test_index': index, 'premise_status': premise,
                        'blocker_status': blocker,
                        'historical_error': row.get('historical_error', 'UNKNOWN')
                        if reason == 'accepted' else 'UNKNOWN',
                        'finding': str(row.get('finding', '')),
                        'missing_decisive_fact': missing,
                        'why_missing_fact_changes_decision': relevance,
                        'citations': citations, 'rejected_citations': bad,
                        'validation': reason})
    return {'results': sorted(results, key=lambda row: row['test_index']),
            'rejected_results': rejected,
            'missing_test_indices': sorted(set(range(len(tests))) - seen),
            'task_completion_judged': False, 'actor_dispatched': False}


FOLLOWUP_PROMPT = """The preceding adjudication names a decision-changing
missing fact. Plan ONE bounded read-only search of the same historical run to
find that fact. Do not assume it exists. Use literal strings likely to appear
in archived tool outputs or saved state, including source field names when
known. Return JSON {"search_queries":[1-5 literal strings],
"reason":short string}. Do not request a scorer, hidden answer, or mutation.
"""


def plan_missing_fact_search(test: dict, result: dict, model_json) -> dict:
    if result.get('blocker_status') != 'UNRESOLVED':
        return {'status': 'NOT_NEEDED', 'search_queries': []}
    raw = model_json(FOLLOWUP_PROMPT, {
        'test': {key: test.get(key) for key in
                 ('decision_quote', 'necessary_premise', 'search_queries')},
        'finding': result.get('finding'),
        'missing_decisive_fact': result.get('missing_decisive_fact'),
        'why_missing_fact_changes_decision': result.get(
            'why_missing_fact_changes_decision'),
    }, 'mam_missing_fact_search_plan')
    queries = raw.get('search_queries') if isinstance(raw, dict) else None
    if not isinstance(queries, list) or not queries or len(queries) > MAX_QUERIES:
        return {'status': 'INVALID_PLAN', 'search_queries': []}
    queries = [query.strip() for query in queries if _valid_literal_query(query)]
    if not queries:
        return {'status': 'INVALID_PLAN', 'search_queries': []}
    return {'status': 'PLANNED',
            'search_queries': list(dict.fromkeys(queries)),
            'reason': str(raw.get('reason', ''))}
