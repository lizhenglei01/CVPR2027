"""Frozen-graph support scoring. Scores are heuristics, never probabilities.

No source files, LLMs, evaluators, or repair modules are read/called here.
Context connectivity cannot confer a property or a normative classification.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math


DEFAULT_POLICY = {
    'version': 'generic_support_v1',
    'seed': {'verified_literal': 0.95, 'anchored_quote': 0.80, 'unsupported': 0.0},
    'reliability': {'DIRECT': 0.90, 'DERIVED': 0.65, 'HYPOTHETICAL': 0.35},
    'transfer': {'PART_OF': 0.80, 'ASSOCIATED_WITH': 0.60,
        'TEMPORALLY_ASSOCIATED': 0.25, 'OBSERVED_IN': 0.90,
        'EXTRACTED_FROM': 1.0, 'SUPPORTS': 0.70, 'CONTRADICTS': 0.70,
        'BASED_ON': 0.70, 'DERIVED_FROM': 0.70, 'APPLIES_TO': 0.40},
    'preference_minimum': 0.05, 'preference_margin': 0.02,
}


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _indexes(graph):
    nodes = {n['id']: n for n in graph['nodes']}
    edges = {e['id']: e for e in graph['edges']}
    sources = {s['source_id']: s for s in graph['sources']}
    if len(nodes) != len(graph['nodes']) or len(edges) != len(graph['edges']) or len(sources) != len(graph['sources']):
        raise ValueError('Duplicate graph identities')
    if any(s.get('run_id') != graph['run_id'] for s in sources.values()):
        raise ValueError('Cross-run sources')
    if any(row.get('run_id', graph['run_id']) != graph['run_id'] for row in list(nodes.values()) + list(edges.values())):
        raise ValueError('Cross-run node/edge')
    return nodes, edges, sources


def _anchored_refs(row, sources):
    valid = []
    for ref in row.get('source_refs', []):
        source = sources.get(ref.get('source_id'))
        if source is None:
            continue
        if any(all(ref.get(k) == fragment.get(k) for k in ('start', 'end', 'quote'))
               for fragment in source.get('fragments', [])) and ref.get('quote'):
            valid.append(ref)
    return valid


def _origin_roots(identity, sources, stack=()):
    if identity in stack:
        raise ValueError('Source lineage cycle')
    source = sources[identity]
    parents = source.get('parent_source_ids', [])
    if parents:
        roots = set()
        for parent in parents:
            if parent not in sources:
                raise ValueError('Unknown source lineage parent')
            roots.update(_origin_roots(parent, sources, stack + (identity,)))
        return roots
    # Same bytes are conservatively treated as dependent. No independence gain
    # is ever awarded for different IDs or repeated agent statements.
    return {source.get('origin_id') or source.get('artifact_sha256') or source['content_sha256']}


def _edge_kind(edge, edges):
    declared = edge.get('edge_kind')
    if declared is not None and declared not in {'DIRECT', 'DERIVED', 'HYPOTHETICAL'}:
        raise ValueError('Invalid edge kind')
    if declared == 'DERIVED':
        proof = edge.get('derivation', {})
        parents = [edges.get(e) for e in proof.get('premise_edge_ids', [])]
        valid = (proof.get('rule') == 'TRANSITIVE_PART_OF' and parents
                 and all(e and e['relation'] == 'PART_OF' for e in parents)
                 and parents[0]['from'] == edge['from'] and parents[-1]['to'] == edge['to']
                 and all(a['to'] == b['from'] for a, b in zip(parents, parents[1:])))
        if not valid:
            return 'HYPOTHETICAL', 'Unverified derivation was not promoted'
        return 'DERIVED', 'Transitive membership topology checked; premises retain their uncertainty'
    if declared == 'HYPOTHETICAL' or edge.get('basis') == 'MODEL_INFERENCE':
        return 'HYPOTHETICAL', 'Model-proposed relation'
    return 'DIRECT', 'Source-described relation; citation checking alone does not prove semantics'


def _primitive_edges(edge, edges, stack=()):
    if edge['id'] in stack:
        raise ValueError('Derived-edge proof cycle')
    if edge.get('edge_kind') != 'DERIVED':
        return [edge]
    kind, _ = _edge_kind(edge, edges)
    if kind != 'DERIVED':
        raise ValueError('Derived edge has no valid transitivity proof')
    result = []
    for identity in edge['derivation']['premise_edge_ids']:
        result.extend(_primitive_edges(edges[identity], edges, stack + (edge['id'],)))
    return result


def validate_relation_paths(fact_graph, candidate_explanations, target_claim):
    nodes, edges, sources = _indexes(fact_graph)
    dimension = target_claim.get('dimension')
    if dimension not in {'CONTEXT_SELECTION', 'FACT', 'NORMATIVE_CLASSIFICATION'}:
        raise ValueError('Unknown target dimension')
    identities, results = set(), []
    for hypothesis in candidate_explanations:
        hid = hypothesis['id']
        if hid in identities:
            raise ValueError('Duplicate explanation ID')
        identities.add(hid)
        rows, path_ids, rule_evidence = [], set(), []
        for identity in hypothesis.get('rule_ids', []):
            if identity not in nodes or nodes[identity]['type'] != 'RULE':
                raise ValueError('Unknown rule evidence node')
            rule_evidence.append({'rule_id': identity, 'source_refs': _anchored_refs(nodes[identity], sources),
                'literal_statement_only': True, 'rule_scope_verified': bool(
                    nodes[identity].get('scope', {}).get('independently_verified'))})
        for path in hypothesis.get('paths', []):
            pid = path['id']
            if pid in path_ids:
                raise ValueError('Duplicate path ID')
            path_ids.add(pid)
            row = {'id': pid, 'seed_node_id': path.get('seed_node_id'),
                   'target_node_id': path.get('target_node_id'), 'steps': [],
                   'valid': False, 'conclusion_transfer_allowed': False,
                   'missing_relations': [], 'source_origins': []}
            try:
                current = path['seed_node_id']
                if current not in nodes or path['target_node_id'] not in nodes:
                    raise ValueError('Unknown path endpoint')
                if path['target_node_id'] not in target_claim['subject_ids']:
                    raise ValueError('Path targets a different claim subject')
                seed = nodes[current]
                refs = _anchored_refs(seed, sources)
                if not refs:
                    raise ValueError('No source-grounded seed')
                if seed.get('state') == 'REFUTED':
                    raise ValueError('Seed is independently refuted')
                row.update(seed_refs=refs, seed_verified=bool(seed.get('verified_observation')),
                           seed_semantics_verified=bool(seed.get('semantic_relation_verified')),
                           seed_node_type=seed['type'], seed_basis=seed.get('basis'))
                origins = set()
                for ref in refs:
                    origins.update(_origin_roots(ref['source_id'], sources))
                visited = {current}
                for step in path.get('steps', []):
                    edge = edges.get(step.get('edge_id'))
                    if edge is None:
                        raise ValueError('Unknown path edge')
                    reverse = step.get('direction', 'forward') == 'reverse'
                    if step.get('direction', 'forward') not in {'forward', 'reverse'}:
                        raise ValueError('Invalid path direction')
                    start, end = (edge['to'], edge['from']) if reverse else (edge['from'], edge['to'])
                    if start != current or end in visited:
                        raise ValueError('Disconnected or cyclic path')
                    # Reverse traversal is a context query, never a deduction
                    # of inherited labels or a reversal of logical implication.
                    if reverse and edge['relation'] not in {'PART_OF', 'ASSOCIATED_WITH', 'TEMPORALLY_ASSOCIATED'}:
                        raise ValueError('Semantic relation cannot be reversed')
                    erefs = _anchored_refs(edge, sources)
                    if not erefs or edge.get('proposed_state') == 'REFUTED':
                        raise ValueError('Unsupported/refuted relation')
                    kind, reason = _edge_kind(edge, edges)
                    atoms = []
                    for atom in _primitive_edges(edge, edges):
                        arefs = _anchored_refs(atom, sources)
                        if not arefs or atom.get('proposed_state') == 'REFUTED':
                            raise ValueError('Unsupported derived-edge premise')
                        akind, _ = _edge_kind(atom, edges)
                        atoms.append({'edge_id': atom['id'], 'edge_kind': akind,
                                      'relation': atom['relation'], 'source_refs': arefs})
                    row['steps'].append({'edge_id': edge['id'], 'from': start, 'to': end,
                        'direction': 'reverse' if reverse else 'forward', 'relation': edge['relation'],
                        'edge_kind': kind, 'kind_reason': reason, 'source_refs': erefs,
                        'primitive_factors': atoms,
                        'semantics_verified': edge.get('semantic_relation_verified', False),
                        'rule_scope_verified': bool(nodes[edge['from']].get('scope', {}).get('independently_verified'))})
                    for ref in erefs:
                        origins.update(_origin_roots(ref['source_id'], sources))
                    if kind == 'HYPOTHETICAL':
                        row['missing_relations'].append({'edge_id': edge['id'], 'reason': 'Relation is hypothetical'})
                    current = end; visited.add(current)
                if current != path['target_node_id']:
                    raise ValueError('Path does not reach target')
                row['valid'] = True
                row['source_origins'] = sorted(origins)
                context_only = any(s['relation'] in {'PART_OF', 'ASSOCIATED_WITH', 'TEMPORALLY_ASSOCIATED',
                                                    'OBSERVED_IN'} for s in row['steps'])
                if dimension == 'CONTEXT_SELECTION':
                    row['conclusion_transfer_allowed'] = True
                elif dimension == 'NORMATIVE_CLASSIFICATION':
                    # An untyped APPLIES_TO proposal is not an executable
                    # classification rule. Existing graphs do not carry such
                    # verified implication certificates; keep this gap visible.
                    applications = [s for s in row['steps'] if s['relation'] == 'APPLIES_TO']
                    row['conclusion_transfer_allowed'] = bool(applications) and all(
                        s['semantics_verified'] and s['rule_scope_verified'] and
                        edges[s['edge_id']].get('verified_entailment', {}).get('predicate') == target_claim.get('predicate') and
                        edges[s['edge_id']].get('verified_entailment', {}).get('value') == hypothesis.get('value') and
                        path['target_node_id'] in edges[s['edge_id']].get('verified_entailment', {}).get('subject_ids', [])
                        for s in applications)
                    if not row['conclusion_transfer_allowed']:
                        row['missing_relations'].append({'edge_id': None,
                            'reason': 'No verified rule-to-subject applicability/implication; context cannot transmit a category'})
                else:
                    row['conclusion_transfer_allowed'] = (not context_only and
                        all(s['semantics_verified'] for s in row['steps']) and row['seed_semantics_verified'])
                    if not row['conclusion_transfer_allowed']:
                        row['missing_relations'].append({'edge_id': None,
                            'reason': 'Fact-preserving implication has not been verified'})
                row['fully_verified'] = (row['conclusion_transfer_allowed'] and
                    (row['seed_verified'] or row['seed_semantics_verified']) and
                    all(s['semantics_verified'] for s in row['steps']))
            except (ValueError, KeyError, TypeError) as error:
                row['rejection_reason'] = str(error)
            rows.append(row)
        results.append({'id': hid, 'label': hypothesis.get('label', hid), 'paths': rows,
                        'rule_evidence': rule_evidence})
    return results


def score_evidence_paths(validated_paths, policy=None):
    policy = deepcopy(policy or DEFAULT_POLICY)
    for field in ('seed', 'reliability', 'transfer'):
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
               for v in policy[field].values()):
            raise ValueError('Support weights must be finite values in [0,1]')
    results = deepcopy(validated_paths)
    for hypothesis in results:
        hypothesis['rule_statement_support'] = max((policy['seed']['anchored_quote']
            for r in hypothesis['rule_evidence'] if r['source_refs']), default=0.0)
        for path in hypothesis['paths']:
            path['context_score'] = path['conclusion_score'] = 0.0
            if not path['valid']:
                continue
            score = policy['seed']['verified_literal' if path['seed_verified'] else 'anchored_quote']
            if path['seed_basis'] == 'MODEL_INFERENCE':
                score *= policy['reliability']['HYPOTHETICAL']
            path['S0'] = score
            for step in path['steps']:
                r, t = 1.0, 1.0
                for atom in step['primitive_factors']:
                    atom['evidence_reliability'] = policy['reliability'][atom['edge_kind']]
                    atom['inference_transfer'] = policy['transfer'].get(atom['relation'], 0.0)
                    r *= atom['evidence_reliability']; t *= atom['inference_transfer']
                step.update(evidence_reliability=r, inference_transfer=t, score_before=score)
                score *= r * t
                step['score_after'] = score
            path['context_score'] = score
            path['conclusion_score'] = score if path['conclusion_transfer_allowed'] else 0.0
        # MAX across every path, even independent ones. More paths, duplicated
        # sources, or repeated claims can never accumulate support by summation.
        hypothesis['context_support'] = max((p['context_score'] for p in hypothesis['paths']), default=0.0)
        hypothesis['conclusion_support'] = max((p['conclusion_score'] for p in hypothesis['paths']), default=0.0)
        hypothesis['context_covered_subjects'] = sorted({p['target_node_id'] for p in hypothesis['paths'] if p['context_score'] > 0})
        hypothesis['conclusion_covered_subjects'] = sorted({p['target_node_id'] for p in hypothesis['paths'] if p['conclusion_score'] > 0})
        hypothesis['aggregation'] = 'max_over_paths_no_additive_source_credit'
    return results


def adjudicate_competing_explanations(scored, target_claim, policy=None):
    policy = policy or DEFAULT_POLICY
    ranked = sorted(scored, key=lambda h: h['conclusion_support'], reverse=True)
    status, selected = 'UNKNOWN', None
    if ranked:
        first = ranked[0]
        runner_up = ranked[1]['conclusion_support'] if len(ranked) > 1 else 0.0
        if (set(first['conclusion_covered_subjects']) == set(target_claim['subject_ids']) and
                first['conclusion_support'] >= policy['preference_minimum'] and
                first['conclusion_support'] - runner_up >= policy['preference_margin']):
            status, selected = 'PREFERRED_HYPOTHESIS', first['id']
            verified_subjects = {p['target_node_id'] for p in first['paths'] if p.get('fully_verified') and p['conclusion_score'] > 0}
            if verified_subjects == set(target_claim['subject_ids']) and runner_up == 0:
                status = 'CONFIRMED_HYPOTHESIS'
    return {'status': status, 'selected': selected, 'target_claim': target_claim,
            'explanations': scored, 'weights': deepcopy(policy), 'scores_are_probabilities': False,
            'reason': ('No permitted conclusion-support chain distinguishes the explanations.' if selected is None
                       else 'Ranking uses permitted conclusion support, not node count or contextual connectivity.'),
            'next_relations_to_check': [
                {'explanation_id': h['id'], 'path_id': p['id'], **gap}
                for h in scored for p in h['paths'] for gap in p['missing_relations']],
            'limitations': ['A path product penalizes length and depends on manually specified generic weights.',
                'Citation existence does not verify relation semantics or policy scope.',
                'No source-independence bonus is used; MAX is deliberately conservative.',
                'No claim of statistical calibration or task accuracy improvement.']}


def compare_explanation_graphs(fact_graph, target_claim, candidate_explanations, policy=None):
    before = fingerprint(fact_graph)
    validated = validate_relation_paths(fact_graph, candidate_explanations, target_claim)
    scored = score_evidence_paths(validated, policy)
    result = adjudicate_competing_explanations(scored, target_claim, policy)
    if fingerprint(fact_graph) != before:
        raise RuntimeError('Shared graph was modified')
    return {'schema': 'explanation_graph_support_v1', 'graph_fingerprint': before,
            'node_count': len(fact_graph['nodes']), 'edge_count': len(fact_graph['edges']),
            **result}
