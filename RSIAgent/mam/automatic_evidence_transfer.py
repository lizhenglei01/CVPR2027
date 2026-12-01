"""Automatic context discovery for original (source=1, strength=1) evidence.

Pure offline replacement for peer selection/transfer. No model call, new
evidence, semantic category rules, or changes to the original self scores.
"""
from __future__ import annotations

from copy import deepcopy

from mam.contextual_evidence_graph import _refs
from mam.object_evidence_scoring import (DIRECT_ORIGINS, calculate_object_support,
                                         fingerprint, source_catalog)


def _reference_context(node, bundle):
    anchor = node.get('reference_anchor')
    if not isinstance(anchor, dict): return False
    source = bundle['sources'].get(anchor.get('source_id'))
    return bool(source and source['kind'] == 'initial_asset' and
                anchor.get('location') not in {None, '', 'entire_file', 'presentation'} and
                any(e['location'] == anchor['location'] for e in source['elements']))


def _context_paths(target, graph, bundle):
    """An object may attach to an event/reference; then ascend PART_OF only.

    Direction matters: never descend into a sibling to find an arbitrary path,
    traverse a report/task, or treat a temporal link as membership.
    """
    nodes = {n['id']: n for n in graph['nodes']}
    outgoing, rejected = {}, []
    for edge in graph['edges']:
        if edge['relation'] not in {'PART_OF', 'ASSOCIATED_WITH'}:
            continue
        if edge.get('proposed_state') == 'REFUTED' or edge.get('state') == 'REFUTED':
            continue
        try:
            if edge.get('run_id', bundle['run_id']) != bundle['run_id']:
                raise ValueError('Cross-run edge')
            if edge['from'] not in nodes or edge['to'] not in nodes:
                raise ValueError('Dangling edge')
            _refs(edge.get('source_refs'), bundle)
        except (ValueError, KeyError, TypeError) as error:
            rejected.append({'edge_id': edge.get('id'), 'reason': str(error)})
            continue
        outgoing.setdefault(edge['from'], []).append(edge)
    paths = {}
    pending, seen = [(target, [])], {target}
    for current, path in pending:
        node = nodes[current]
        is_event = node['type'] == 'EVENT'
        is_reference = _reference_context(node, bundle)
        if is_event or is_reference:
            paths[current] = {'edge_ids': path, 'kind': 'SHARED_EVENT' if is_event else 'SHARED_REFERENCE'}
        for edge in sorted(outgoing.get(current, []), key=lambda e: e['id']):
            other = edge['to']
            if other in seen: continue
            if current == target:
                # Enter a concrete context without going through a document.
                allowed = nodes[other]['type'] == 'EVENT' or _reference_context(nodes[other], bundle)
            else:
                # Once inside an event hierarchy, only move to its parent.
                allowed = is_event and edge['relation'] == 'PART_OF' and nodes[other]['type'] == 'EVENT'
            if allowed:
                seen.add(other); pending.append((other, path + [edge['id']]))
    return paths, rejected


def _hypothesis_pairs(sender, receiver, graph=None, bundle=None):
    pairs = []
    for source_h, statement in sender['hypotheses'].items():
        if source_h in receiver['hypotheses']:
            pairs.append({'sender_hypothesis': source_h, 'receiver_hypothesis': source_h,
                          'mapping_basis': 'same_hypothesis_id_in_same_group'})
        else:
            matches = [hid for hid, text in receiver['hypotheses'].items() if text == statement]
            if len(matches) == 1:
                pairs.append({'sender_hypothesis': source_h, 'receiver_hypothesis': matches[0],
                              'mapping_basis': 'identical_hypothesis_statement_in_same_group'})
    if pairs or graph is None:return pairs
    # A separate, source-bound relation analysis may state an exploratory
    # correspondence without renaming the original object-specific hypotheses.
    # This is not a logical equivalence or a new direct proof.
    for alignment in graph.get('hypothesis_alignment_groups',[]):
        if alignment.get('judgment_group')!=sender['judgment_group'] or sender['judgment_group']!=receiver['judgment_group']:
            continue
        if alignment.get('mapping_kind') not in {'CONTEXTUAL_ANALOGY','EQUIVALENT_DECISION'}:
            continue
        if bundle is None or alignment.get('run_id')!=bundle['run_id']:
            raise ValueError('Unbound or cross-run hypothesis alignment')
        _refs(alignment.get('source_refs'),bundle)
        members=alignment.get('members',{});a=members.get(sender['id']);b=members.get(receiver['id'])
        if not isinstance(a,dict) or not isinstance(b,dict):continue
        for direction in ('SUPPORT','REFUTE'):
            if a.get(direction) not in sender['hypotheses'] or b.get(direction) not in receiver['hypotheses']:
                raise ValueError('Alignment names an unknown frozen hypothesis')
            if alignment.get('score_axis')=='CHECK_REQUIREDNESS':
                prefix='应当要求：' if direction=='SUPPORT' else '不应当要求：'
                if not sender['hypotheses'][a[direction]].startswith(prefix) or not receiver['hypotheses'][b[direction]].startswith(prefix):
                    raise ValueError('Alignment changes the frozen requiredness direction')
            pairs.append({'sender_hypothesis':a[direction],'receiver_hypothesis':b[direction],
                'mapping_basis':'explicit_source_bound_'+alignment['mapping_kind'].lower(),
                'alignment_id':alignment['id'],'semantic_equivalence_independently_verified':False})
    if len({p['sender_hypothesis'] for p in pairs})!=len(pairs):
        raise ValueError('Ambiguous hypothesis alignment')
    return pairs


def _certain_evidence(obj, bundle, catalog):
    qualified, rejected = [], []
    for evidence in obj['evidence']:
        # Recheck original citations and fixed origin metadata, not old scores.
        _refs([evidence['source_ref']], bundle)
        metadata = catalog[evidence['source_id']]
        if type(evidence['weight']) not in {int, float}:
            raise ValueError('Source weight must be numeric, not a Boolean')
        if any(evidence[k] != metadata[k] for k in ('weight', 'origin', 'origin_group')):
            raise ValueError('Stored evidence provenance/weight changed')
        for hypothesis, assessment in evidence['strengths'].items():
            if type(assessment['strength']) not in {int, float} or assessment['strength'] not in {0, .5, 1}:
                raise ValueError('Frozen evidence strength is invalid')
            reason = None
            if evidence['weight'] != 1 or evidence['origin'] not in DIRECT_ORIGINS:
                reason = 'source_weight_is_not_one'
            elif assessment['strength'] != 1:
                reason = 'evidence_strength_is_not_one'
            row = {'evidence_id': evidence['id'], 'source_id': evidence['source_id'],
                   'origin_group': evidence['origin_group'], 'source_weight': evidence['weight'],
                   'strength': assessment['strength'], 'hypothesis_id': hypothesis,
                   'source_ref': deepcopy(evidence['source_ref']), 'strength_reason': assessment['reason']}
            if reason:
                rejected.append({**row, 'reason': reason})
            else:
                qualified.append(row)
    return qualified, rejected


def calculate_automatic_transfer(analysis, graph, bundle, coefficient=0.5):
    if coefficient != 0.5 or type(coefficient) not in {int, float}:
        raise ValueError('This experiment fixes the transfer coefficient at 0.5')
    if (analysis['task_id'] != bundle['task_id'] or analysis['run_id'] != bundle['run_id']
            or graph['run_id'] != bundle['run_id'] or graph['source_bundle_sha256'] != fingerprint(bundle)):
        raise ValueError('Analysis, graph and evidence snapshots do not match')
    before = (fingerprint(analysis), fingerprint(graph), fingerprint(bundle))
    catalog = source_catalog(bundle)
    clean = deepcopy(analysis)
    for obj in clean['objects'].values(): obj['relations'] = []
    # Reuse exactly the old SELF arithmetic/deduplication, with no peer inputs.
    self_result = calculate_object_support(clean, coefficient=0)
    self_rows = {o['id']: o for o in self_result['objects']}
    nodes = {n['id']: n for n in graph['nodes']}
    edge_index = {e['id']: e for e in graph['edges']}
    eligibility, paths, graph_errors = {}, {}, []
    for identity, obj in analysis['objects'].items():
        qualified, rejected = _certain_evidence(obj, bundle, catalog)
        eligibility[identity] = {'has_original_1_1': bool(qualified),
            'can_send': bool(qualified), 'can_receive': not bool(qualified),
            'qualified_evidence': qualified, 'non_sendable_evidence': rejected}
        paths[identity], errors = _context_paths(obj['target_node_id'], graph, bundle)
        graph_errors.extend(errors)
    attempts, relations, pair_audit = [], [], []
    objects = analysis['objects']
    for sender_id, sender in objects.items():
        for receiver_id, receiver in objects.items():
            if sender_id == receiver_id: continue
            entry = {'sender_id': sender_id, 'receiver_id': receiver_id}
            if not eligibility[sender_id]['can_send']:
                pair_audit.append({**entry, 'reason': 'sender_has_no_original_1_1'}); continue
            if not eligibility[receiver_id]['can_receive']:
                pair_audit.append({**entry, 'reason': 'receiver_has_original_1_1_for_a_competing_hypothesis'}); continue
            if sender['judgment_group'] != receiver['judgment_group']:
                pair_audit.append({**entry, 'reason': 'different_judgment_groups'}); continue
            pairs = _hypothesis_pairs(sender, receiver, graph, bundle)
            if not pairs:
                pair_audit.append({**entry, 'reason': 'no_explicit_hypothesis_correspondence'}); continue
            common = sorted(set(paths[sender_id]) & set(paths[receiver_id]),
                key=lambda c: (len(paths[sender_id][c]['edge_ids']) + len(paths[receiver_id][c]['edge_ids']), c))
            if not common:
                pair_audit.append({**entry, 'reason': 'no_concrete_shared_parent_without_document_or_temporal_shortcuts'}); continue
            context = common[0]
            sender_path, receiver_path = paths[sender_id][context]['edge_ids'], paths[receiver_id][context]['edge_ids']
            edge_ids = list(dict.fromkeys(sender_path + receiver_path))
            relation = {**entry, 'context_node_id': context,
                'context_label': nodes[context].get('label', context),
                'relation_type': paths[sender_id][context]['kind'],
                'sender_path': sender_path, 'receiver_path': receiver_path,
                'other_shared_contexts': common[1:],
                'graph_relations': [deepcopy(edge_index[e]) for e in edge_ids],
                'structural_check': 'VALID', 'discovery': 'automatic_typed_parent_search',
                'semantic_relation_independently_verified': all(
                    edge_index[e].get('semantic_relation_verified') is True for e in edge_ids),
                'scoring_scope': 'exploratory_shared_context_transfer_not_category_proof'}
            relations.append(relation)
            matched = {p['sender_hypothesis']: p for p in pairs}
            for evidence in eligibility[sender_id]['qualified_evidence']:
                if evidence['hypothesis_id'] not in matched:
                    pair_audit.append({**entry, 'evidence_id': evidence['evidence_id'],
                                       'reason': 'qualified_evidence_has_no_matching_receiver_hypothesis'}); continue
                mapping = matched[evidence['hypothesis_id']]
                attempts.append({'id': 'transfer_' + str(len(attempts) + 1), **entry,
                    'sender_hypothesis': evidence['hypothesis_id'],
                    'receiver_hypothesis': mapping['receiver_hypothesis'],
                    'hypothesis_mapping_basis': mapping['mapping_basis'],
                    'evidence_id': evidence['evidence_id'], 'source_id': evidence['source_id'],
                    'origin_group': evidence['origin_group'], 'source_ref': deepcopy(evidence['source_ref']),
                    'source_weight': evidence['source_weight'], 'strength': evidence['strength'],
                    'original_contribution': evidence['source_weight'] * evidence['strength'],
                    'coefficient': coefficient, 'before_dedup': coefficient,
                    'context_node_id': context, 'sender_path': sender_path, 'receiver_path': receiver_path,
                    'semantic_relation_independently_verified': relation['semantic_relation_independently_verified']})
            pair_audit.append({**entry, 'reason': 'eligible_original_evidence_transfer', 'context_node_id': context})
    results = []
    for identity, obj in objects.items():
        scores = {}
        for hid, baseline in self_rows[identity]['scores'].items():
            groups = {e['origin_group']: [deepcopy(e)] for e in baseline['contributions']}
            for transfer in attempts:
                if transfer['receiver_id'] != identity or transfer['receiver_hypothesis'] != hid: continue
                groups.setdefault(transfer['origin_group'], []).append({**deepcopy(transfer),
                    'score': transfer['before_dedup'], 'mode': 'AUTO_ORIGINAL_1_1',
                    'from_object_id': transfer['sender_id'], 'transfer_id': transfer['id']})
            selected = []
            for origin, candidates in groups.items():
                winner = max(candidates, key=lambda e: e['score'])  # SELF wins ties.
                selected.append(winner)
                own = max((e['score'] for e in baseline['contributions'] if e['origin_group'] == origin), default=0)
                winning_id = winner.get('transfer_id')
                for candidate in candidates:
                    if candidate.get('mode') != 'AUTO_ORIGINAL_1_1': continue
                    attempt = next(t for t in attempts if t['id'] == candidate['transfer_id'])
                    attempt.update(after_dedup=max(0, winner['score'] - own) if winning_id == attempt['id'] else 0,
                        dedup_result='retained_increment' if winning_id == attempt['id'] and winner['score'] > own
                        else 'same_origin_self_already_at_least_as_strong' if own >= candidate['score']
                        else 'duplicate_origin_already_counted_from_another_sender',
                        winning_evidence_id=winner['evidence_id'])
            total = sum(e['score'] for e in selected)
            scores[hid] = {'statement': baseline['statement'], 'self_score': baseline['self_score'],
                'transfer_before_dedup': sum(t['before_dedup'] for t in attempts if t['receiver_id'] == identity and t['receiver_hypothesis'] == hid),
                'transfer_score_after_dedup': total - baseline['self_score'], 'total': total,
                'contributions': selected,
                'dedup_audit': [{'origin_group': key, 'alternatives': values}
                               for key, values in groups.items() if len(values) > 1]}
        ranked = sorted(scores, key=lambda h: scores[h]['total'], reverse=True)
        unique = scores[ranked[0]]['total'] > 0 and scores[ranked[0]]['total'] - scores[ranked[1]]['total'] > 1e-9
        results.append({'id': identity, 'target_node_id': obj['target_node_id'],
            'question': obj['question'], 'judgment_group': obj['judgment_group'], 'scores': scores,
            'status': 'PREFERRED_HYPOTHESIS' if unique else 'UNKNOWN',
            'selected': ranked[0] if unique else None, 'fact_confirmed': False,
            'eligibility': eligibility[identity], 'missing_evidence': deepcopy(obj['missing_evidence'])})
    if before != (fingerprint(analysis), fingerprint(graph), fingerprint(bundle)):
        raise RuntimeError('Frozen input changed')
    return {'schema': 'automatic_original_evidence_transfer_v1', 'task_id': analysis['task_id'],
        'run_id': analysis['run_id'], 'objects': results, 'relations': relations,
        'transfer_attempts': attempts, 'pair_audit': pair_audit, 'graph_validation_errors': graph_errors,
        'coefficient': coefficient, 'model_peer_lists_used': False, 'recursive_transfer': False,
        'scores_are_probabilities': False, 'graph_fingerprint': before[1], 'analysis_fingerprint': before[0],
        'limitations': ['Original model strengths and hypothesis meanings are unchanged and may be incorrect.',
            'Shared-context topology permits exploratory transfer, not a proof of category inheritance.',
            'Original-source grouping is inherited unchanged from the previous scorer.']}
