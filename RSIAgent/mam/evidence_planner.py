"""Bounded read-only verification loop for relation-level proof obligations.

The planner selects an operation from the relation being checked. A probe
failure is recorded separately from an unknown fact; neither proves a claim.
"""
from __future__ import annotations

import ast
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path

from mam.bounded_evidence import EvidenceReader, digest_file, evaluate_evidence_check
from mam.evidence_context import (ContextContract, Evidence,
                                  register_content_observations,
                                  resolve_applicability)


@dataclass(frozen=True)
class Obligation:
    id: str
    relation: str
    operands: tuple[dict, ...]
    target: str
    state_scope: str
    decision_impact: int = 1
    variable: str | None = None


CAPABILITIES = {
    'bytes_equal': ('hash_compare', 1),
    'field_preview': ('read_source', 2),
    'field_value': ('read_field', 2),
    'field_equal': ('read_and_compare', 2),
    'field_correspondence': ('pdf_layout', 3),
}


def normalize_selector(value) -> dict:
    """Accept a JSON check AST or a tiny function-call DSL, never Python code."""
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or len(value) > 1200:
        raise ValueError('Selector must be a bounded expression')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        tree = ast.parse(value.strip(), mode='eval')

    def convert(node):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise ValueError('Selector uses an unsupported expression')
        name = node.func.id
        if name == 'regex':
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
                raise ValueError('regex needs one literal pattern')
            pattern = node.args[0].value
            if not isinstance(pattern, str) or not 0 < len(pattern) <= 500:
                raise ValueError('Invalid regex pattern')
            group = 0
            for kw in node.keywords:
                if kw.arg != 'group' or not isinstance(kw.value, ast.Constant):
                    raise ValueError('Unsupported regex keyword')
                group = kw.value.value
            if type(group) is not int or group < 0 or group > 20:
                raise ValueError('Invalid regex group')
            return {'op': 'regex', 'pattern': pattern, 'group': group}
        if name in {'number', 'date_candidates'}:
            if len(node.args) != 1:
                raise ValueError(f'{name} needs one selector')
            if any(kw.arg != 'formats' for kw in node.keywords):
                raise ValueError('Unsupported date format keyword')
            # date_candidates always returns every valid calendar reading;
            # model supplied format hints cannot silently choose one.
            return {'op': name, 'args': [convert(node.args[0])]}
        raise ValueError('Selector function is not allowlisted')

    return convert(tree.body)


def _bind_selector(selector: dict, source_id: str) -> dict:
    if not isinstance(selector, dict):
        raise ValueError('Field selector must be an expression')
    if selector.get('op') in {'regex', 'json_pointer', 'file_sha256'}:
        return {**selector, 'source_id': source_id}
    return {**selector, 'args': [_bind_selector(arg, source_id)
            if isinstance(arg, dict) else arg for arg in selector.get('args', [])]}


def choose_probe(obligations: list[Obligation], completed: set[str]) -> dict | None:
    available = [o for o in obligations if o.id not in completed
                 and o.relation in CAPABILITIES]
    if not available:
        return None
    chosen = max(available, key=lambda o: (o.decision_impact / CAPABILITIES[o.relation][1],
                                           -CAPABILITIES[o.relation][1], o.id))
    tool, cost = CAPABILITIES[chosen.relation]
    return {'obligation_id': chosen.id, 'tool': tool, 'cost': cost,
            'reason': f'{chosen.relation} requires {tool}'}


def _hash_operand(reader: EvidenceReader, operand: dict) -> dict:
    if 'observation_id' in operand:
        source_id = operand['observation_id']
        source = reader.sources.get(source_id)
        if (not source or source.get('method') not in
                {'archived_computed_zip_member_hash', 'fresh_file_hash',
                 'fresh_zip_inventory'}):
            raise ValueError('No computed hash observation for this operand')
        data = source['data']
        if source['method'] == 'fresh_zip_inventory':
            matches = [row for row in data if row['member'] == operand.get('member')]
            if len(matches) != 1:
                raise ValueError('ZIP member absent or ambiguous')
            data = matches[0]
        elif operand.get('member') and operand['member'] != data.get('member'):
            raise ValueError('Hash observation is for another ZIP member')
        return {'hash': data['sha256'], 'source_ids': [source_id]}
    path = Path(operand['path']).resolve(strict=True)
    if str(path) not in reader.allowed:
        raise ValueError('Operand path is not allowlisted')
    member = operand.get('member')
    if member is None:
        source_id = reader.hash_file(path)
        return {'hash': reader.sources[source_id]['data']['sha256'],
                'source_ids': [source_id]}
    source_id = reader.read_zip(path, dependencies=[{'path': str(path),
        'sha256': digest_file(path)}], inventory_only=True)
    rows = reader.sources[source_id]['data']
    found = [row for row in rows if row['member'] == member]
    if len(found) != 1:
        raise ValueError('ZIP member absent or ambiguous')
    return {'hash': found[0]['sha256'], 'source_ids': [source_id]}


def _read_operand(reader: EvidenceReader, operand: dict, *,
                  render=False, layout=False) -> tuple[str, list[str]]:
    if 'observation_id' in operand:
        source_id = operand['observation_id']
        if source_id not in reader.sources:
            raise ValueError('Archived observation was not measured')
        return source_id, ['archived_observation']
    path = Path(operand['path']).resolve(strict=True)
    if str(path) not in reader.allowed:
        raise ValueError('Operand path is not allowlisted')
    tried = []
    try:
        source_id = reader.read_file(path, render=render, layout=layout)
        if source_id is None:
            raise ValueError('Operand format cannot be read')
        return source_id, ['primary_reader']
    except (ValueError, OSError, ImportError) as primary_error:
        tried.append(f'primary_reader:{type(primary_error).__name__}')
        if path.suffix.lower() != '.pdf':
            raise
        digest = digest_file(path)
        try:
            source_id = reader.read_pdf(path,
                dependencies=[{'path': str(path), 'sha256': digest}],
                target='sha256:' + digest, state_scope='bytes:' + digest,
                render=render, layout=False, backend='mupdf')
            return source_id, tried + ['mupdf_fallback']
        except (ValueError, OSError, ImportError) as fallback_error:
            raise ValueError(
                f'PDF readers failed: {primary_error}; {fallback_error}') from fallback_error


def execute_probe(obligation: Obligation, plan: dict, reader: EvidenceReader) -> dict:
    if plan['obligation_id'] != obligation.id:
        raise ValueError('Probe plan targets another obligation')
    if obligation.relation == 'bytes_equal' and plan['tool'] == 'hash_compare':
        if len(obligation.operands) != 2:
            raise ValueError('bytes_equal needs two operands')
        left, right = [_hash_operand(reader, x) for x in obligation.operands]
        return {'status': 'SUPPORTED' if left['hash'] == right['hash'] else 'REFUTED',
                'observed_relation': 'bytes_equal', 'source_ids': left['source_ids'] + right['source_ids'],
                'values': [left['hash'], right['hash']],
                'scope': 'byte_identity_only'}
    if obligation.relation == 'field_preview' and plan['tool'] == 'read_source':
        if len(obligation.operands) != 1:
            raise ValueError('field_preview needs one operand')
        operand = obligation.operands[0]
        source_id, backends = _read_operand(reader, operand,
                                            render=True, layout=True)
        source_ids = [source_id]
        if 'identity_observation_id' in operand:
            source_ids.append(operand['identity_observation_id'])
        source = reader.sources[source_id]
        return {'status': 'UNKNOWN', 'observed_relation': 'field_preview',
                'source_ids': source_ids, 'readers': backends,
                'text_preview': source['text'][:6000],
                'source_method': source['method'],
                'scope': 'source_preview_only',
                'remaining_check': 'Select and verify a specific field.'}
    if obligation.relation == 'field_value' and plan['tool'] == 'read_field':
        if len(obligation.operands) != 1:
            raise ValueError('field_value needs one operand')
        operand = obligation.operands[0]
        source_id, backends = _read_operand(reader, operand)
        value, leaves = evaluate_evidence_check(
            _bind_selector(operand['selector'], source_id), reader.sources)
        return {'status': 'SUPPORTED', 'observed_relation': 'field_value',
                'source_ids': [x['source_id'] for x in leaves] +
                              ([operand['identity_observation_id']]
                               if 'identity_observation_id' in operand else []),
                'value': value,
                'quotes': [x['quote'] for x in leaves],
                'scope': 'selected_field_only', 'readers': backends}
    if obligation.relation == 'field_equal' and plan['tool'] == 'read_and_compare':
        if len(obligation.operands) != 2:
            raise ValueError('field_equal needs two operands')
        values, source_ids, readers = [], [], []
        for operand in obligation.operands:
            source_id, tried = _read_operand(reader, operand)
            expr = _bind_selector(operand['selector'], source_id)
            value, leaves = evaluate_evidence_check(expr, reader.sources)
            values.append(value)
            source_ids.extend(x['source_id'] for x in leaves)
            if 'identity_observation_id' in operand:
                source_ids.append(operand['identity_observation_id'])
            readers.extend(tried)
        return {'status': 'SUPPORTED' if type(values[0]) == type(values[1])
                and values[0] == values[1] else 'REFUTED',
                'observed_relation': 'field_equal', 'source_ids': source_ids,
                'values': values, 'scope': 'selected_fields_only',
                'readers': readers}
    if obligation.relation == 'field_correspondence' and plan['tool'] == 'pdf_layout':
        if not 1 <= len(obligation.operands) <= 2:
            raise ValueError('field_correspondence needs one or two documents')
        source_ids, readers = [], []
        for operand in obligation.operands:
            source_id, tried = _read_operand(reader, operand,
                                            render=True, layout=True)
            source_ids.append(source_id)
            if 'identity_observation_id' in operand:
                source_ids.append(operand['identity_observation_id'])
            readers.extend(tried)
        return {'status': 'UNKNOWN', 'observed_relation': 'field_correspondence',
                'source_ids': source_ids, 'scope': 'layout_and_render_available',
                'readers': readers,
                'remaining_check': 'Determine whether selected labels refer to the same field.'}
    raise ValueError('Unsupported obligation or probe tool')


def validate_observation_sources(observed: dict, reader: EvidenceReader,
                                 contract: ContextContract) -> dict:
    scoped = register_content_observations(contract, reader.sources)
    checks = []
    for source_id in observed.get('source_ids', []):
        source = reader.sources[source_id]
        quote = source['text'][:min(len(source['text']), 128)]
        if not quote:
            checks.append({'source_id': source_id, 'status': 'UNKNOWN',
                           'reason': 'No readable source quote'})
            continue
        evidence = Evidence(
            evidence_id=source_id, run_id=source['run_id'], claim='source content',
            value=source['data'], source_kind='original_observation',
            source_path=source['provenance'], source_sha256=source['sha256'],
            quote=quote, dimension='source_content', target=source['target'],
            state_scope=source['state_scope'], direct_observation=True,
            source_format='observation_json')
        resolution = resolve_applicability(
            question_dimension='source_content', target=source['target'],
            state_scope=source['state_scope'], candidates=[evidence],
            contract=scoped)
        checks.append({'source_id': source_id, 'quote': quote,
                       'status': resolution['status'],
                       'reason': resolution['reason'],
                       'rejected': resolution['rejected']})
    return {'valid': bool(checks) and all(x['status'] == 'SUPPORTED' for x in checks),
            'sources': checks}


def run_verification_loop(obligations: list[Obligation], reader: EvidenceReader,
                          *, contract: ContextContract | None = None,
                          max_probes: int = 5) -> dict:
    completed: set[str] = set()
    records = []
    by_id = {o.id: o for o in obligations}
    for _ in range(max_probes):
        plan = choose_probe(obligations, completed)
        if plan is None:
            break
        obligation = by_id[plan['obligation_id']]
        try:
            observed = execute_probe(obligation, plan, reader)
            if contract is not None:
                binding = validate_observation_sources(observed, reader, contract)
                observed['source_binding'] = binding
                if not binding['valid'] and observed['status'] in {'SUPPORTED', 'REFUTED'}:
                    observed['status'] = 'UNKNOWN'
                    observed['remaining_check'] = 'Source provenance or applicability is unresolved.'
            state = observed['status']
        except Exception as error:
            observed = {'status': 'PROBE_ERROR', 'error': str(error),
                        'error_type': type(error).__name__}
            state = 'PROBE_ERROR'
        completed.add(obligation.id)
        records.append({'obligation': asdict(obligation), 'plan': plan,
                        'observation': observed, 'state': state})
    return {'records': records, 'unexamined': [o.id for o in obligations
            if o.id not in completed], 'reader_errors': reader.errors,
            'stop_reason': 'budget_exhausted' if len(records) == max_probes else 'no_more_supported_probes',
            'task_completion_judged': False}


def compile_model_probes(rows: list[dict], discovered: dict, reader: EvidenceReader,
                         *, formula_variables: set[str], run, cutoff: int) -> dict:
    """Bind proposed relations to witnessed sources; reject invented paths/values.

    The model chooses what relation could answer an unresolved formula variable.
    Program control decides which read-only capability executes and when to stop.
    """
    from mam.bounded_evidence import (acquire_archived_measurements,
                                      verify_discovered_original)
    accepted, rejected = [], []
    archived_loaded = False
    verified_sources = set()
    for index, row in enumerate(rows[:16]):
        try:
            if not isinstance(row, dict) or row.get('relation') not in CAPABILITIES:
                raise ValueError('Unsupported relation')
            variable = row.get('variable')
            if variable not in formula_variables:
                raise ValueError('Probe does not bind a formula variable')
            if row.get('dimension') != 'source_content':
                raise ValueError('Context-dependent facts need separate task authority')
            operands = row.get('operands')
            if not isinstance(operands, list) or not 1 <= len(operands) <= 2:
                raise ValueError('Invalid operands')
            bound = []
            for operand in operands:
                if not isinstance(operand, dict):
                    raise ValueError('Invalid operand')
                ref = operand.get('source_ref')
                member = operand.get('archived_member')
                archived = operand.get('archived_observation')
                if sum(bool(x) for x in (ref, member, archived)) != 1:
                    raise ValueError('Operand needs one source reference')
                if ref:
                    source = discovered.get(ref, {})
                    if source.get('kind') not in {'attested_initial_asset',
                                                   'same_run_witnessed_public_asset'}:
                        raise ValueError('Source is not a witnessed original asset')
                    path = str(Path(source['provenance']).resolve(strict=True))
                    if path not in reader.allowed:
                        raise ValueError('Source path not allowlisted')
                    if path not in verified_sources:
                        verify_discovered_original(run, source, cutoff)
                        verified_sources.add(path)
                    bound.append({'path': path, **({'member': operand['member']}
                        if 'member' in operand else {}),
                        **({'selector': operand['selector']}
                        if 'selector' in operand else {})})
                elif member:
                    if not archived_loaded:
                        acquire_archived_measurements(Path(run), reader, cutoff)
                        archived_loaded = True
                    matches = [sid for sid, source in reader.sources.items()
                        if source.get('method') == 'archived_computed_zip_member_hash'
                        and source.get('data', {}).get('member') == member]
                    if len(matches) != 1:
                        raise ValueError('Archived member hash absent or ambiguous')
                    if row['relation'] == 'bytes_equal':
                        bound.append({'observation_id': matches[0], 'member': member})
                    else:
                        digest = reader.sources[matches[0]]['data']['sha256']
                        originals = [item for item in discovered.values()
                            if item.get('kind') in {'attested_initial_asset',
                                'same_run_witnessed_public_asset'}
                            and item.get('sha256') == digest]
                        if len(originals) != 1:
                            raise ValueError('No unique witnessed source matches archived bytes')
                        original_path = originals[0]['provenance']
                        if original_path not in verified_sources:
                            verify_discovered_original(run, originals[0], cutoff)
                            verified_sources.add(original_path)
                        bound.append({'path': originals[0]['provenance'],
                                      'identity_observation_id': matches[0],
                                      **({'selector': operand['selector']}
                                         if 'selector' in operand else {})})
                else:
                    if not isinstance(archived, dict) or not isinstance(
                            archived.get('target'), str) or type(
                            archived.get('iteration')) is not int:
                        raise ValueError('Archived observation needs target and iteration')
                    if archived['iteration'] > cutoff:
                        raise ValueError('Archived observation is after the decision')
                    if not archived_loaded:
                        acquire_archived_measurements(Path(run), reader, cutoff)
                        archived_loaded = True
                    matches = [sid for sid, source in reader.sources.items()
                        if source.get('method') == 'archived_browser_json_read'
                        and source.get('target') == archived['target']
                        and source.get('state_scope') == f"iter_{archived['iteration']}"]
                    if len(matches) != 1:
                        raise ValueError('Archived browser observation absent or ambiguous')
                    bound.append({'observation_id': matches[0],
                                  **({'selector': operand['selector']}
                                     if 'selector' in operand else {})})
            relation = row['relation']
            if relation == 'field_value' and len(bound) != 1:
                raise ValueError('field_value requires one operand')
            if relation in {'bytes_equal', 'field_equal'} and len(bound) != 2:
                raise ValueError('Comparison requires two operands')
            if relation == 'field_value' and not isinstance(
                    bound[0].get('selector'), dict):
                relation = 'field_preview'
            if relation == 'field_equal' and any(
                    not isinstance(item.get('selector'), dict) for item in bound):
                raise ValueError('Field read requires a bounded selector')
            if relation == 'field_correspondence' and any(
                    'path' not in item or Path(item['path']).suffix.lower() != '.pdf'
                    for item in bound):
                raise ValueError('Field correspondence requires a witnessed PDF')
            accepted.append(Obligation(id=str(row.get('id') or f'probe_{index}'),
                relation=relation, operands=tuple(bound),
                target=str(row.get('target') or variable),
                state_scope=str(row.get('state_scope') or 'source_bytes'),
                decision_impact=max(1, min(5, int(row.get('decision_impact', 1)))),
                variable=variable))
        except (ValueError, KeyError, TypeError, OSError) as error:
            rejected.append({'index': index, 'reason': str(error)})
    return {'obligations': accepted, 'rejected': rejected}
