"""Task-context and provenance checks for Evidence Investigator.

No source class is globally preferred. Applicability requires an explicit,
run-bound context contract; missing authority leaves evidence unresolved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import json
from typing import Any


@dataclass(frozen=True)
class ContextContract:
    run_id: str
    authorized_sources: dict[str, str] = field(default_factory=dict)
    # Maps a question dimension (for example, "reference_date") to the source
    # kind authorized by the task protocol. Empty means no authority established.
    dimension_authorities: dict[str, str] = field(default_factory=dict)
    source_quotes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    run_id: str
    claim: str
    value: Any
    source_kind: str
    source_path: str
    source_sha256: str
    quote: str
    dimension: str
    target: str
    state_scope: str
    parent_ids: tuple[str, ...] = ()
    direct_observation: bool = False
    source_format: str = 'text'


def evidence_from_file(*, evidence_id: str, run_id: str, claim: str,
                       value: Any, source_kind: str, path: Path, quote: str,
                       dimension: str, target: str, state_scope: str,
                       parent_ids: tuple[str, ...] = (),
                       direct_observation: bool = False) -> Evidence:
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    text = raw.decode('utf-8', 'replace')
    if not quote or quote not in text:
        raise ValueError('Evidence quote is not present in source file')
    return Evidence(evidence_id, run_id, claim, value, source_kind,
                    str(path), sha256(raw).hexdigest(), quote, dimension,
                    target, state_scope, parent_ids, direct_observation)


def validate_provenance(evidence: Evidence, *, expected_run_id: str,
                        known_evidence: dict[str, Evidence],
                        _visiting: frozenset[str] = frozenset()) -> tuple[bool, str]:
    if evidence.evidence_id in _visiting:
        return False, 'provenance_cycle'
    _visiting = _visiting | {evidence.evidence_id}
    if evidence.run_id != expected_run_id:
        return False, 'wrong_run'
    path = Path(evidence.source_path)
    if not path.is_file():
        return False, 'source_missing'
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != evidence.source_sha256:
        return False, 'source_hash_changed'
    text = raw.decode('utf-8', 'replace')
    if evidence.source_format == 'observation_json':
        try:
            observation = json.loads(text)
            if observation['run_id'] != expected_run_id:
                return False, 'observation_wrong_run'
            if (observation['target'] != evidence.target
                    or observation['state_scope'] != evidence.state_scope):
                return False, 'observation_context_mismatch'
            dependencies = observation['dependencies']
            if not dependencies:
                return False, 'observation_without_dependencies'
            for dep in dependencies:
                source = Path(dep['path'])
                if not source.is_file() or sha256(source.read_bytes()).hexdigest() != dep['sha256']:
                    return False, 'observation_dependency_changed'
            text = observation['text']
        except (ValueError, KeyError, TypeError):
            return False, 'invalid_observation_record'
    if not evidence.quote or evidence.quote not in text:
        return False, 'quote_not_in_source'
    for parent_id in evidence.parent_ids:
        if parent_id not in known_evidence:
            return False, 'unknown_parent'
        parent = known_evidence[parent_id]
        ok, reason = validate_provenance(parent, expected_run_id=expected_run_id,
                                         known_evidence=known_evidence,
                                         _visiting=_visiting)
        if not ok:
            return False, f'invalid_parent:{reason}'
    return True, 'provenance_valid'


def resolve_applicability(*, question_dimension: str, target: str,
                          state_scope: str, candidates: list[Evidence],
                          contract: ContextContract,
                          known_evidence: dict[str, Evidence] | None = None) -> dict:
    """Select evidence only when the run contract authorizes its context."""
    known_evidence = known_evidence or {item.evidence_id: item for item in candidates}
    authorized_kind = contract.dimension_authorities.get(question_dimension)
    rows, rejected = [], []
    if not authorized_kind:
        return {'status': 'UNKNOWN', 'selected': [], 'rejected': [],
                'reason': f'No task-context authority established for {question_dimension}.'}
    for item in candidates:
        ok, reason = validate_provenance(item, expected_run_id=contract.run_id,
                                         known_evidence=known_evidence)
        if not ok:
            rejected.append({'evidence_id': item.evidence_id, 'reason': reason})
        elif item.dimension != question_dimension:
            rejected.append({'evidence_id': item.evidence_id, 'reason': 'wrong_dimension'})
        elif item.target != target:
            rejected.append({'evidence_id': item.evidence_id, 'reason': 'wrong_target'})
        elif item.state_scope != state_scope:
            rejected.append({'evidence_id': item.evidence_id, 'reason': 'wrong_state_scope'})
        elif item.source_kind != authorized_kind:
            rejected.append({'evidence_id': item.evidence_id,
                             'reason': 'source_not_authorized_for_dimension'})
        elif (question_dimension == 'source_content'
              and contract.authorized_sources.get(item.source_path) != item.source_sha256):
            rejected.append({'evidence_id': item.evidence_id,
                             'reason': 'observation_not_registered'})
        else:
            rows.append(item)
    if len(rows) == 1:
        status, reason = 'SUPPORTED', 'One authorized, provenance-valid source applies.'
    elif len(rows) > 1:
        values = {json.dumps(row.value, sort_keys=True) for row in rows}
        status = 'SUPPORTED' if len(values) == 1 else 'UNKNOWN'
        reason = ('Authorized sources agree.' if len(values) == 1
                  else 'Authorized sources conflict; more evidence is needed.')
    else:
        status, reason = 'UNKNOWN', 'No candidate matches the context contract.'
    return {'status': status, 'selected': [row.evidence_id for row in rows],
            'rejected': rejected, 'reason': reason,
            'authority_source_quote': contract.source_quotes.get(question_dimension)}


def update_claim_from_evidence(*, current_status: str, formula_status: str,
                               applicability: dict) -> dict:
    """Only update a claim when its pivotal evidence is context-authorized."""
    if applicability.get('status') != 'SUPPORTED':
        return {'status': 'UNKNOWN', 'previous_status': current_status,
                'reason': 'Pivotal evidence applicability is not resolved.'}
    if formula_status not in {'TRUE_FROM_FIXED_FACTS', 'FALSE_FROM_FIXED_FACTS'}:
        return {'status': 'UNKNOWN', 'previous_status': current_status,
                'reason': 'Formal check did not determine the claim.'}
    revised = 'SUPPORTED' if formula_status == 'TRUE_FROM_FIXED_FACTS' else 'REFUTED'
    return {'status': revised, 'previous_status': current_status,
            'reason': 'Updated using context-authorized evidence.'}


def contract_from_run_manifest(manifest: dict, run_id: str,
                               source_texts: dict[str, str]) -> ContextContract:
    """Load only explicit context authorities recorded in run metadata.

    Missing metadata is not inferred from a tool reading, model output, or
    another task. Every authority quote must be found in its declared source.
    """
    if manifest.get('run_id') != run_id:
        raise ValueError('Context manifest belongs to another run')
    raw = manifest.get('context_contract')
    if raw is None:
        return ContextContract(run_id=run_id)
    if not isinstance(raw, dict):
        raise ValueError('context_contract must be an object')
    authorities = raw.get('dimension_authorities', {})
    quotes = raw.get('source_quotes', {})
    authorized = raw.get('authorized_sources', {})
    if not all(isinstance(x, dict) for x in (authorities, quotes, authorized)):
        raise ValueError('Context contract fields must be objects')
    for dimension, source_id in authorities.items():
        quote = quotes.get(dimension)
        source = source_texts.get(source_id)
        if not isinstance(source, str) or not isinstance(quote, str) or quote not in source:
            raise ValueError(f'Authority for {dimension} lacks an anchored source quote')
    return ContextContract(run_id=run_id,
        authorized_sources={str(k): str(v) for k, v in authorized.items()},
        dimension_authorities={str(k): str(v) for k, v in authorities.items()},
        source_quotes={str(k): str(v) for k, v in quotes.items()})


def register_content_observations(contract: ContextContract, sources: dict) -> ContextContract:
    """Authorize observations to answer only what their own recorded bytes say.

    This grants no authority over task dates, document acceptability, real-world
    balances, or the current state of an application. Those still need explicit
    task-context rules. Hash and same-run checks happen again in the resolver.
    """
    authorized = dict(contract.authorized_sources)
    for source in sources.values():
        if (source.get('kind') == 'original_observation'
                and source.get('run_id') == contract.run_id):
            authorized[source['provenance']] = source['sha256']
    return ContextContract(contract.run_id, authorized,
                           {**contract.dimension_authorities,
                            'source_content': 'original_observation'},
                           {**contract.source_quotes,
                            'source_content': 'Restricted to registered observation content; '
                            'does not authorize contextual conclusions.'})


def build_provenance_graph(evidence: list[Evidence]) -> dict:
    """Represent direct evidence and downstream assertions as a source graph."""
    by_id = {item.evidence_id: item for item in evidence}
    nodes, edges = [], []
    for item in evidence:
        nodes.append({'id': item.evidence_id, 'kind': item.source_kind,
                      'claim': item.claim, 'value': item.value,
                      'run_id': item.run_id, 'path': item.source_path,
                      'sha256': item.source_sha256,
                      'direct_observation': item.direct_observation})
        for parent in item.parent_ids:
            if parent in by_id:
                edges.append({'from': parent, 'to': item.evidence_id,
                              'kind': 'derived_from'})
    return {'nodes': nodes, 'edges': edges}
