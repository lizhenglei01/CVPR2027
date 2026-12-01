"""Evidence-grounded premise sufficiency checks over a small logic AST.

This module is deliberately independent from the Actor/Verifier path. It does
not parse natural language and does not claim completeness beyond the supplied
formalization and finite candidate domains.
"""
from __future__ import annotations

from datetime import date, timedelta
from itertools import product
import json
import re


OPS = {'and', 'or', 'not', 'eq', 'ne', 'lt', 'le', 'gt', 'ge', 'implies'}


def _unique(values):
    out, seen = [], set()
    for value in values:
        key = json.dumps(value, sort_keys=True, allow_nan=False)
        if key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _verified(row):
    return (row.get('status') in {'SUPPORTED', 'REFUTED'} and row.get('source')
            and row.get('quote') and row.get('provenance_valid') is True
            and row.get('applicability_valid') is True
            and row.get('check_executed') is True and 'value' in row)


def _fixed_values(variable, evidence):
    return _unique(row['value'] for row in evidence
                   if row.get('variable') == variable and _verified(row))


def _vars(expr):
    if not isinstance(expr, dict):
        return set()
    if expr.get('op') == 'var':
        name = expr.get('name')
        if not isinstance(name, str) or not name:
            raise ValueError('Variable node requires a name')
        return {name}
    out = set()
    for value in expr.values():
        if isinstance(value, dict):
            out |= _vars(value)
        elif isinstance(value, list):
            for item in value:
                out |= _vars(item)
    return out


def _validate(expr):
    if not isinstance(expr, dict):
        if isinstance(expr, (str, int, float, bool)) or expr is None:
            return
        raise ValueError('Unsupported expression literal')
    op = expr.get('op')
    if op == 'var':
        if not isinstance(expr.get('name'), str) or not expr['name']:
            raise ValueError('Malformed variable')
        return
    if op not in OPS:
        raise ValueError(f'Unsupported logic operator: {op}')
    args = expr.get('args')
    if not isinstance(args, list):
        raise ValueError(f'{op} requires an args list')
    expected = {'not': (1, 1), 'implies': (2, 2), 'and': (1, 100),
                'or': (1, 100), 'eq': (2, 2), 'ne': (2, 2),
                'lt': (2, 2), 'le': (2, 2), 'gt': (2, 2), 'ge': (2, 2)}[op]
    if not expected[0] <= len(args) <= expected[1]:
        raise ValueError(f'Wrong number of arguments for {op}')
    for arg in args:
        _validate(arg)


def _eval(expr, env):
    if not isinstance(expr, dict):
        return expr
    op = expr['op']
    if op == 'var':
        return env[expr['name']]
    a = [_eval(x, env) for x in expr['args']]
    if op == 'and': return all(a)
    if op == 'or': return any(a)
    if op == 'not': return not a[0]
    if op == 'implies': return (not a[0]) or a[1]
    if op == 'eq': return a[0] == a[1]
    if op == 'ne': return a[0] != a[1]
    if op == 'lt': return a[0] < a[1]
    if op == 'le': return a[0] <= a[1]
    if op == 'gt': return a[0] > a[1]
    if op == 'ge': return a[0] >= a[1]
    raise ValueError(op)


def generate_proof_obligations(formula: dict, evidence: list[dict]) -> dict:
    """List every variable used by the formal claim and its evidence status."""
    _validate(formula)
    facts = {}
    for fact in evidence:
        if not isinstance(fact, dict) or not isinstance(fact.get('variable'), str):
            continue
        facts.setdefault(fact['variable'], []).append(fact)
    obligations = []
    for variable in sorted(_vars(formula)):
        rows = facts.get(variable, [])
        grounded = [row for row in rows if _verified(row)]
        values = _unique(row['value'] for row in grounded)
        obligations.append({'variable': variable,
            'status': ('CONFLICTING_VERIFIED_VALUES' if len(values) > 1 else
                       'GROUNDED' if grounded else 'MISSING_OR_UNGROUNDED'),
            'evidence_ids': [row.get('id') for row in grounded]})
    return {'obligations': obligations,
            'all_variables_accounted_for': all(x['status'] == 'GROUNDED'
                                               for x in obligations),
            'scope_note': 'Completeness is relative to the supplied formula; '
                          'variables omitted during formalization cannot be detected here.'}


def _candidate_domain(variable, evidence, declared_domains, formula=None):
    fixed = _fixed_values(variable, evidence)
    if fixed:
        # All verified facts are conjunctive constraints. Contradictions are
        # reported by the caller; they are never treated as alternative worlds.
        return fixed if len(fixed) == 1 else []
    if _is_boolean_variable(variable, formula):
        return [False, True]
    if variable in declared_domains:
        return _unique(declared_domains[variable])
    values = [row['value'] for row in evidence
              if row.get('variable') == variable and 'value' in row
              and row.get('source_kind') == 'hypothetical_candidate']
    domain = list(values)
    # Add immediate neighbors for ordered values, yielding boundary witnesses
    # without asserting that this finite set exhausts the real domain.
    for value in values:
        if isinstance(value, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
            day = date.fromisoformat(value)
            domain.extend([(day - timedelta(days=1)).isoformat(),
                           (day + timedelta(days=1)).isoformat()])
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            domain.extend([value - 1, value + 1])
    if not domain and _is_boolean_variable(variable, formula):
        domain = [False, True]
    return _unique(domain)


def _is_boolean_variable(name, expr):
    """Infer Boolean use from the formula's logical positions and literals."""
    if not isinstance(expr, dict):
        return False
    op = expr.get('op')
    args = expr.get('args', [])
    if op in {'and', 'or', 'not', 'implies'}:
        return any(isinstance(arg, dict) and arg.get('op') == 'var'
                   and arg.get('name') == name for arg in args) or any(
                       _is_boolean_variable(name, arg) for arg in args)
    if op in {'eq', 'ne'}:
        if any(isinstance(arg, dict) and arg.get('op') == 'var'
               and arg.get('name') == name for arg in args):
            return any(type(arg) is bool for arg in args)
    return any(_is_boolean_variable(name, arg) for arg in args if isinstance(arg, dict))


def _coerce_domains(formula, domains):
    kinds = {}
    def walk(node):
        if not isinstance(node, dict): return
        op = node.get('op')
        if op == 'var': return
        args = node.get('args', [])
        if op in {'lt', 'le', 'gt', 'ge'}:
            for arg in args:
                if isinstance(arg, dict) and arg.get('op') == 'var':
                    kinds[arg['name']] = 'ordered'
        for arg in args: walk(arg)
    walk(formula)
    # ISO-8601 calendar dates compare lexicographically in chronological order;
    # retain JSON-safe strings in outputs rather than converting to date objects.
    return domains


def search_countermodels(formula: dict, evidence: list[dict],
                         declared_domains: dict | None = None,
                         *, max_worlds: int = 10000) -> dict:
    """Boundedly search K∧C and K∧¬C over evidence-supported finite domains."""
    _validate(formula)
    declared_domains = declared_domains or {}
    variables = sorted(_vars(formula))
    conflicting = [name for name in variables if len(_fixed_values(name, evidence)) > 1]
    if conflicting:
        return {'status': 'INCONSISTENT_EVIDENCE', 'conflicting_variables': conflicting,
                'worlds_checked': 0, 'factual_proof': False}
    domains = {name: _candidate_domain(name, evidence, declared_domains, formula)
               for name in variables}
    domains = _coerce_domains(formula, domains)
    if any(not values for values in domains.values()):
        return {'status': 'UNKNOWN', 'reason': 'At least one variable has no candidate values.',
                'domains': domains, 'worlds_checked': 0}
    total = 1
    for values in domains.values(): total *= len(values)
    if total > max_worlds:
        return {'status': 'UNKNOWN', 'reason': 'Finite search budget exceeded.',
                'domains': domains, 'worlds_checked': 0}
    satisfying, falsifying = [], []
    for values in product(*(domains[name] for name in variables)):
        env = dict(zip(variables, values))
        try: outcome = bool(_eval(formula, env))
        except (TypeError, ValueError): continue
        (satisfying if outcome else falsifying).append(env)
    if satisfying and falsifying:
        status = 'UNDERDETERMINED'
    elif satisfying:
        status = 'TRUE_ON_BOUNDED_DOMAIN'
    elif falsifying:
        status = 'FALSE_ON_BOUNDED_DOMAIN'
    else:
        status = 'UNKNOWN'
    return {'status': status, 'satisfying_worlds': satisfying[:20],
            'falsifying_worlds': falsifying[:20], 'domains': domains,
            'worlds_checked': total,
            'fixed_facts': {name: _fixed_values(name, evidence)[0] for name in variables
                            if len(_fixed_values(name, evidence)) == 1},
            'factual_proof': False,
            'completeness': 'bounded candidate-domain search; not a complete SMT proof'}


def identify_pivotal_premises(formula: dict, evidence: list[dict],
                              declared_domains: dict | None = None) -> dict:
    """Find ungrounded variables whose candidate values flip the formula."""
    _validate(formula)
    declared_domains = declared_domains or {}
    variables = sorted(_vars(formula))
    fixed = {}
    open_vars = []
    for variable in variables:
        vals = _fixed_values(variable, evidence)
        if len(vals) == 1: fixed[variable] = vals[0]
        else: open_vars.append(variable)
    pivots = []
    for target in open_vars:
        domains = _coerce_domains(formula, {v: _candidate_domain(v, evidence, declared_domains, formula)
                                           for v in variables})
        if any(not d for d in domains.values()): continue
        other_vars = [v for v in variables if v != target]
        other_domains = [([fixed[v]] if v in fixed else domains[v]) for v in other_vars]
        target_domain = domains[target]
        flips = False
        base = None
        for other_values in product(*other_domains):
            env = dict(zip(other_vars, other_values))
            outcomes = set()
            for value in target_domain:
                try: outcomes.add(bool(_eval(formula, {**env, target: value})))
                except (TypeError, ValueError): pass
            if len(outcomes) > 1:
                flips, base = True, env
                break
        if flips:
            pivots.append({'variable': target, 'status': 'PIVOTAL_UNRESOLVED',
                           'example_context': base,
                           'candidate_values': target_domain})
    return {'pivotal_premises': pivots,
            'priority_order': [row['variable'] for row in pivots],
            'note': 'Pivotality is relative to the supplied formula and finite domains.'}


def adjudicate_claim(formula, evidence):
    """Evaluate the claim only from unique, fixed, context-checked facts."""
    obligations = generate_proof_obligations(formula, evidence)
    if not _vars(formula) or not obligations['all_variables_accounted_for']:
        return {'status': 'UNKNOWN', 'reason': 'Some required facts are missing or conflicting.'}
    env = {name: _fixed_values(name, evidence)[0] for name in _vars(formula)}
    try:
        result = _eval(formula, env)
        if type(result) is not bool:
            raise ValueError('Conclusion must evaluate to a Boolean')
    except (TypeError, ValueError, KeyError) as error:
        return {'status': 'UNKNOWN', 'reason': f'Fixed-fact evaluation failed: {error}'}
    return {'status': 'SUPPORTED' if result else 'REFUTED',
            'formula_status': 'TRUE_FROM_FIXED_FACTS' if result else 'FALSE_FROM_FIXED_FACTS',
            'fixed_facts': env, 'reason': 'Evaluated from fixed evidence, independent of finite domains.'}


FORMALIZATION_PROMPT = """Formalize the supplied historical claim using only the
provided claim, its contemporaneous explanation, and same-run evidence. Do not
judge whether it is true. Return a JSON object with:
"formula": a Boolean AST using only and/or/not/implies/eq/ne/lt/le/gt/ge and
var nodes {"op":"var","name":"..."}; literals may be strings, numbers,
booleans, or null;
"variables": [{"name":string,"meaning":string,
"dimension":"source_content|contextual","evidence":[{"value":string,
"quote":exact quote,"source_id":string,"source_kind":string,
"applicability":"SUPPORTED|REFUTED|UNKNOWN"}],"candidate_values":[string]}];
"verification_probes": [{"id":string,"variable":string,
"dimension":"source_content","relation":"bytes_equal|field_value|field_equal|field_correspondence",
"operands":[{"source_ref":string,"selector":optional safe check AST,
"member":optional ZIP member name} or {"archived_member":string} or
{"archived_observation":{"target":string,"iteration":integer},
"selector":optional safe check AST}],
"target":string,"state_scope":string,"decision_impact":integer}];
"claim_definition": a short statement of what would make the conclusion true;
"uncertainties": [string]. Identify variables required by the conclusion's
meaning even if the historical explanation omitted them. Do not invent values.
If the claim cannot be represented faithfully with the supported operators,
return formula null and explain in uncertainties.
Propose probes only for facts about observable source bytes or fields. Source
refs must come from the supplied source inventory; archived_member names must
appear in same-run history. A date's applicability to the task is contextual,
not established merely by reading a source. Never claim a probe has run.
An archived ZIP member hash can establish byte identity, but is not itself the
PDF text or layout. For an unknown field selector, omit selector; the program
will first read a source preview and ask for a bounded selector.
"""


SELECTOR_PROMPT = """For each unresolved field preview, propose at most one
bounded selector that extracts the requested field from the actual observed
source text. Return JSON {"selectors":[{"obligation_id":string,
"source_quote":exact substring from the preview,
"selector":a bounded expression using regex/json_pointer/number/date_candidates}]}.
The quote must contain the field label or enough nearby context to identify
what the number means. Do not guess missing or damaged characters. If a date
format is ambiguous, preserve the ambiguity rather than selecting one date.
Omit a selector when the preview does not support a reliable field mapping.
Do not state that the task itself is complete or that an unobserved document
is valid.
"""


def _extract_dates(text: str) -> list[str]:
    """Extract date-shaped strings as search candidates, never as authority."""
    patterns = [r'\b\d{4}-\d{2}-\d{2}\b',
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
                r'\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b']
    values = []
    for pattern in patterns:
        values.extend(re.findall(pattern, text, flags=re.I))
    return list(dict.fromkeys(values))


def _value_matches_formula_literals(formula: dict, variable: str, value) -> bool:
    """Do not turn an unnormalized field string into a false logical fact."""
    literals = []

    def walk(node):
        if not isinstance(node, dict):
            return
        op = node.get('op')
        args = node.get('args', [])
        if op in {'eq', 'ne', 'lt', 'le', 'gt', 'ge'} and len(args) == 2:
            for side, other in ((args[0], args[1]), (args[1], args[0])):
                if (isinstance(side, dict) and side.get('op') == 'var'
                        and side.get('name') == variable
                        and not isinstance(other, dict)):
                    literals.append(other)
        if op in {'and', 'or', 'not', 'implies'}:
            if any(isinstance(arg, dict) and arg.get('op') == 'var'
                   and arg.get('name') == variable for arg in args):
                literals.append(True)
        for arg in args:
            walk(arg)

    walk(formula)
    if isinstance(value, (list, dict)):
        return False
    for literal in literals:
        if type(value) is not type(literal):
            return False
        if (isinstance(literal, str)
                and re.fullmatch(r'\d{4}-\d{2}-\d{2}', literal)
                and not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value)):
            return False
    return True


def investigate_claim(claim_text: str, verifier_record_path, run_path,
                      model_json, *, run_manifest: dict | None = None,
                      evidence_output=None, max_probes: int = 5) -> dict:
    """End-to-end shadow investigation for one archived historical judgment.

    It recovers the Verifier's stated basis, proposes counter-hypotheses, searches
    only the same-run transcript, formalizes the claim, and runs bounded logic
    checks. It never edits the task or dispatches an Actor.
    """
    from pathlib import Path
    from mam.decision_premise_probe import (investigate_judgment_basis,
                                           discover_decision_sources)
    from mam.evidence_context import contract_from_run_manifest
    from mam.offline import instruction_from_run
    from mam.bounded_evidence import EvidenceReader
    from mam.evidence_planner import (Obligation, compile_model_probes,
                                      normalize_selector, run_verification_loop)

    run = Path(run_path).resolve(strict=True)
    investigation = investigate_judgment_basis(
        claim_text, Path(verifier_record_path), run, model_json)
    record = Path(verifier_record_path).resolve(strict=True)
    report = record.read_text(encoding='utf-8', errors='replace')
    sources = {'verifier_record': report}
    for challenge in investigation.get('challenges', []):
        for hit in challenge.get('history_hits', []):
            sources[f"history_{hit['message_index']}"] = hit.get('excerpt', '')
    contract = contract_from_run_manifest(run_manifest or {'run_id': run.name},
                                          run.name, sources)
    source_discovery_error = None
    try:
        instruction = instruction_from_run(run)
        discovered = discover_decision_sources(
            run, run_manifest or {'run_id': run.name},
            investigation.get('challenges', []), instruction,
            cutoff_iteration=(int(record.parent.name[5:])
                              if re.fullmatch(r'iter_\d+', record.parent.name) else None),
            read_originals=False)
    except (ValueError, OSError, KeyError, TypeError) as error:
        discovered = {}
        source_discovery_error = str(error)
    source_inventory = {sid: {'kind': item['kind'], 'scope': item['scope'],
                              'path': item['provenance']}
                        for sid, item in discovered.items()}

    raw = model_json(FORMALIZATION_PROMPT,
        {'claim': claim_text, 'verifier_basis': investigation['basis_recovery'].get('verifier_basis', []),
         'counter_hypothesis_results': investigation.get('challenges', []),
         'same_run_source_excerpts': sources,
         'witnessed_source_inventory': source_inventory},
        'mam_egpst_claim_formalization')
    if not isinstance(raw, dict) or not isinstance(raw.get('variables'), list):
        return {'status': 'UNKNOWN', 'reason': 'Formalizer returned invalid structure.',
                'investigation': investigation}
    formula = raw.get('formula')
    if formula is None:
        return {'status': 'UNKNOWN', 'reason': 'Claim could not be faithfully formalized.',
                'claim_definition': raw.get('claim_definition'),
                'uncertainties': raw.get('uncertainties', []),
                'investigation': investigation}
    try:
        _validate(formula)
    except ValueError as error:
        return {'status': 'UNKNOWN', 'reason': f'Unsupported formal expression: {error}',
                'investigation': investigation}

    evidence, formal_vars, grounding_errors = [], [], []
    for var in raw['variables']:
        if not isinstance(var, dict) or not isinstance(var.get('name'), str):
            grounding_errors.append(var)
            continue
        name = var['name']
        formal_vars.append({'name': name, 'meaning': str(var.get('meaning', '')),
                            'dimension': var.get('dimension', 'contextual')})
        for index, item in enumerate(var.get('evidence', [])):
            if not isinstance(item, dict):
                grounding_errors.append(item)
                continue
            source_id, quote = item.get('source_id'), item.get('quote')
            source_text = sources.get(source_id, '')
            if not isinstance(quote, str) or not quote or quote not in source_text:
                grounding_errors.append(item)
                continue
            value = item.get('value')
            if isinstance(value, str) and value.strip().lower() in {'true', 'false'}:
                value = value.strip().lower() == 'true'
            evidence.append({'id': f'{name}_{index}', 'variable': name,
                'value': value, 'status': item.get('applicability', 'UNKNOWN'),
                'observed_value': value is not None,
                'source': source_id, 'quote': quote,
                'source_kind': item.get('source_kind', 'unknown'),
                'run_id': run.name})
        for index, value in enumerate(var.get('candidate_values', [])):
            if isinstance(value, str) and value.strip().lower() in {'true', 'false'}:
                value = value.strip().lower() == 'true'
            evidence.append({'id': f'{name}_candidate_{index}', 'variable': name,
                'value': value, 'status': 'UNKNOWN', 'observed_value': True,
                'source': None, 'quote': None, 'source_kind': 'hypothetical_candidate',
                'run_id': run.name})

    verification = {'records': [], 'unexamined': [], 'stop_reason': 'no_valid_probes'}
    rejected_probes = []
    fact_binding_rejections = []
    selector_output = None
    probe_rows = raw.get('verification_probes', [])
    if isinstance(probe_rows, list) and discovered and probe_rows:
        output = (Path(evidence_output) if evidence_output is not None else
                  Path(__file__).resolve().parents[1] / 'runtime_runs' /
                  'eg_pst_shadow' / run.name)
        allowed = [item['provenance'] for item in discovered.values()
                   if item['kind'] in {'attested_initial_asset',
                                       'same_run_witnessed_public_asset'}]
        reader = EvidenceReader(output, run.name, allowed)
        cutoff = (int(record.parent.name[5:])
                  if re.fullmatch(r'iter_\d+', record.parent.name) else 10**9)
        compiled = compile_model_probes(
            probe_rows, discovered, reader, formula_variables=_vars(formula),
            run=run, cutoff=cutoff)
        rejected_probes = compiled['rejected']
        verification = run_verification_loop(
            compiled['obligations'], reader, contract=contract,
            max_probes=max_probes)
        previews = [entry for entry in verification['records']
                    if entry['obligation']['relation'] == 'field_preview'
                    and entry['state'] == 'UNKNOWN'
                    and entry['observation'].get('source_binding', {}).get('valid')]
        remaining_budget = max(0, max_probes - len(verification['records']))
        if previews and remaining_budget:
            preview_packet = {'claim': claim_text,
                'variables': formal_vars,
                'previews': [{'obligation_id': entry['obligation']['id'],
                    'variable': entry['obligation']['variable'],
                    'text_preview': entry['observation']['text_preview'],
                    'source_method': entry['observation']['source_method']}
                    for entry in previews]}
            selector_output = model_json(
                SELECTOR_PROMPT, preview_packet,
                'mam_egpst_field_selector_after_probe')
            selections = (selector_output.get('selectors', [])
                          if isinstance(selector_output, dict) else [])
            by_id = {entry['obligation']['id']: entry for entry in previews}
            followups = []
            for selection in selections[:len(previews)]:
                if not isinstance(selection, dict):
                    continue
                old = by_id.get(selection.get('obligation_id'))
                quote = selection.get('source_quote')
                selector = selection.get('selector')
                if (old is None or not isinstance(quote, str) or not quote
                        or quote not in old['observation']['text_preview']):
                    rejected_probes.append({'index': 'selector_followup',
                        'reason': 'Selector lacks an exact source quote'})
                    continue
                try:
                    selector = normalize_selector(selector)
                except (ValueError, SyntaxError) as error:
                    rejected_probes.append({'index': 'selector_followup',
                        'reason': f'Invalid bounded selector: {error}'})
                    continue
                operand = {**old['obligation']['operands'][0],
                           'observation_id': old['observation']['source_ids'][0],
                           'selector': selector}
                followups.append(Obligation(
                    id=old['obligation']['id'] + '_selected',
                    relation='field_value', operands=(operand,),
                    target=old['obligation']['target'],
                    state_scope=old['obligation']['state_scope'],
                    decision_impact=old['obligation']['decision_impact'],
                    variable=old['obligation']['variable']))
            if followups:
                continued = run_verification_loop(
                    followups, reader, contract=contract,
                    max_probes=remaining_budget)
                verification['records'].extend(continued['records'])
                verification['unexamined'].extend(continued['unexamined'])
                verification['stop_reason'] = continued['stop_reason']
        source_content_vars = {v['name'] for v in formal_vars
                               if v['dimension'] == 'source_content'}
        for result in verification['records']:
            item = result['observation']
            variable = result['obligation']['variable']
            if (variable not in source_content_vars or
                    item['status'] not in {'SUPPORTED', 'REFUTED'} or
                    not item.get('source_binding', {}).get('valid')):
                continue
            value = (item['value'] if result['obligation']['relation'] == 'field_value'
                     else item['status'] == 'SUPPORTED')
            if not _value_matches_formula_literals(formula, variable, value):
                item['value_binding'] = 'UNKNOWN_INCOMPATIBLE_WITH_FORMULA'
                fact_binding_rejections.append({
                    'obligation_id': result['obligation']['id'],
                    'variable': variable,
                    'reason': 'Extracted value is not normalized to the formula value type'})
                continue
            evidence.append({'id': result['obligation']['id'] + '_verified',
                'variable': variable, 'value': value, 'status': 'SUPPORTED',
                'source': ','.join(item['source_ids']),
                'quote': ' | '.join(x['quote'] for x in
                                  item['source_binding']['sources']),
                'source_kind': 'checked_source_content', 'run_id': run.name,
                'provenance_valid': True, 'applicability_valid': True,
                'check_executed': True, 'scope': item['scope']})

    obligations = generate_proof_obligations(formula, evidence)
    domains = {var['name']: [row['value'] for row in evidence
                             if row['variable'] == var['name']
                             and row.get('observed_value')]
               for var in formal_vars}
    worlds = search_countermodels(formula, evidence, domains)
    pivotal = identify_pivotal_premises(formula, evidence, domains)
    decision = adjudicate_claim(formula, evidence)
    grounded_claim = decision['status']
    return {'status': grounded_claim, 'claim': claim_text,
        'claim_definition': raw.get('claim_definition'), 'formula': formula,
        'variables': formal_vars, 'evidence': evidence,
        'proof_obligations': obligations, 'countermodels': worlds,
        'pivotal_premises': pivotal, 'uncertainties': raw.get('uncertainties', []),
        'grounding_errors': grounding_errors, 'investigation': investigation,
        'source_inventory': source_inventory,
        'source_discovery_error': source_discovery_error,
        'verification': verification, 'rejected_probes': rejected_probes,
        'fact_binding_rejections': fact_binding_rejections,
        'formalization_raw': raw, 'selector_followup_raw': selector_output,
        'adjudication': decision,
        'context_contract': {'run_id': contract.run_id,
            'dimension_authorities': contract.dimension_authorities,
            'source_quotes': contract.source_quotes,
            'authorized_sources': contract.authorized_sources,
            'reference_date_authority': contract.dimension_authorities.get('reference_date', 'UNSPECIFIED')},
        'limitation': 'Results are bounded by LLM formalization, extracted same-run '
                      'sources, and finite domains; no general completeness guarantee.',
        'actor_dispatched': False, 'hidden_grading_used': False}
