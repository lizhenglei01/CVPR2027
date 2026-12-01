"""Ambiguity-gated interpretation expansion and lossless candidate unions."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict

from mam.acceptance_decomposition import decompose_acceptance
from mam.requirement_ledger import Source, locate_quote


AMBIGUITY_PROMPT = """Decide whether the supplied task checkpoint has semantic
ambiguity that changes its acceptance boundary. Use the original task,
checkpoint and supplied initial/reference observations. The final artifact is
not supplied here, so do not tailor interpretations to its success or failure.
Knowing the target scope and naming a reference do not by themselves settle
which properties of the reference belong to the acceptance boundary. Consider
whether task-compatible interpretations could accept different results. Do not
declare CLEAR merely because inspection can supply concrete property values.
Missing factual values, unavailable artifacts, execution difficulty,
or lack of proof of completion are NOT semantic ambiguity. Do not mark every
goal ambiguous. CLEAR goals use direct decomposition. UNKNOWN means the meaning
cannot be responsibly classified from this input.
For AMBIGUOUS, propose a few genuinely distinct, context-compatible acceptance
interpretations. They may overlap, but each must add a distinct acceptance
boundary rather than paraphrase another. Do not choose one interpretation now.
Do not insert unstated facts, evaluator rules, fixed values or arbitrary quality
preferences. Distinguish what each interpretation would include from what it
does not settle. Do not inspect task outcomes or historical agent conclusions.
Return JSON {state:CLEAR|AMBIGUOUS|UNKNOWN,task_quote:exact task substring,
reason:string,hypotheses:[{id,interpretation,acceptance_boundary,task_quote}],
limitations:[string]}. CLEAR/UNKNOWN must have no hypotheses. AMBIGUOUS needs
at least two distinct interpretations; use no fixed desired number.
"""


MERGE_PROMPT = """Group semantically equivalent acceptance candidates from
different interpretations. Merge only the same target property and compatible
expected condition. Keep distinct properties, targets and alternative values
separate. Do not decide that a sourced candidate is irrelevant or delete it.
This is a UNION of things to investigate, never an AND of mandatory duties.
Every candidate ID must occur in exactly one group. A singleton is valid.
Return JSON {groups:[{id,label,target,member_ids:[exact candidate IDs],reason}]}.
Labels are display summaries; the original variants remain authoritative.
Do not assign scores, likelihood, applicability or completion status.
"""


def validate_ambiguity(instruction, raw):
    if not isinstance(raw, dict) or raw.get('state') not in {'CLEAR', 'AMBIGUOUS', 'UNKNOWN'}:
        raise ValueError('Invalid ambiguity state')
    task = Source('task_instruction', instruction)
    ref = asdict(locate_quote(task, raw.get('task_quote', '')))
    if not isinstance(raw.get('reason'), str) or not raw['reason'].strip():
        raise ValueError('Ambiguity decision needs a reason')
    hypotheses = raw.get('hypotheses')
    if not isinstance(hypotheses, list):
        raise ValueError('Missing hypotheses list')
    if raw['state'] != 'AMBIGUOUS' and hypotheses:
        raise ValueError('Only ambiguous checkpoints may expand multiple interpretations')
    if raw['state'] == 'AMBIGUOUS' and not 2 <= len(hypotheses) <= 4:
        raise ValueError('Ambiguous checkpoint needs 2–4 distinct interpretations within budget')
    ids, texts, boundaries, normalized = set(), set(), set(), []
    for h in hypotheses:
        if not isinstance(h, dict) or not isinstance(h.get('id'), str) or not h['id'] or '/' in h['id'] or h['id'] in ids:
            raise ValueError('Invalid or duplicate interpretation ID')
        for field, seen in [('interpretation', texts), ('acceptance_boundary', boundaries)]:
            value = h.get(field)
            if not isinstance(value, str) or not value.strip() or value.strip().casefold() in seen:
                raise ValueError('Missing or duplicate interpretation/boundary')
            seen.add(value.strip().casefold())
        ids.add(h['id'])
        normalized.append({**h, 'task_ref': asdict(locate_quote(task, h.get('task_quote', '')))})
    return {**raw, 'task_ref': ref, 'hypotheses': normalized,
            'semantic_classification_independently_verified': False}


def union_candidates(variants, hypothesis_ids, raw_groups):
    """A grouping proposal cannot remove any original candidate or promote it.

    Invalid grouping falls back to singleton candidates. A partially covering
    proposal is completed with singletons for ALL omitted members.
    """
    index = {x['id']: x for x in variants}
    if len(index) != len(variants):
        raise ValueError('Duplicate variant ID')
    groups = raw_groups.get('groups') if isinstance(raw_groups, dict) else None
    accepted, seen, group_ids, errors = [], set(), set(), []
    try:
        if not isinstance(groups, list):
            raise ValueError('Invalid merge response')
        for g in groups:
            if not isinstance(g, dict) or not isinstance(g.get('id'), str) or not g['id'] or g['id'] in group_ids:
                raise ValueError('Invalid merge group ID')
            members = g.get('member_ids')
            if (not isinstance(members, list) or not members
                    or any(not isinstance(x, str) or x not in index for x in members)
                    or len(set(members)) != len(members) or seen.intersection(members)):
                raise ValueError('Unknown or multiply assigned merge member')
            if not all(isinstance(g.get(k), str) and g[k].strip() for k in ('label', 'target', 'reason')):
                raise ValueError('Missing merge description')
            accepted.append(g)
            group_ids.add(g['id'])
            seen.update(members)
    except (ValueError, TypeError) as error:
        errors.append(str(error))
        accepted, seen = [], set()
    for identity, item in index.items():
        if identity not in seen:
            if groups is not None:
                errors.append('Preserved ungrouped candidate: ' + identity)
            accepted.append({'member_ids': [identity], 'label': item['predicate'],
                             'target': item['target'], 'reason': 'Unmerged original candidate'})
    result = []
    for number, g in enumerate(accepted, 1):
        members = [index[x] for x in g['member_ids']]
        hs = sorted({h for x in members for h in x['hypothesis_ids']})
        refs, scopes, questions, alternatives = [], [], [], []
        for x in members:
            for field, destination in [('source_refs', refs), ('applicability_questions', questions),
                                        ('alternative_interpretations', alternatives)]:
                for value in x.get(field, []):
                    if value not in destination: destination.append(value)
            if x['task_scope_ref'] not in scopes: scopes.append(x['task_scope_ref'])
        row = deepcopy(members[0])
        row.update(id='u' + str(number), target=g['target'], predicate=g['label'],
                   source_refs=refs, task_scope_refs=scopes,
                   outcome_ids=sorted({o for x in members for o in x['outcome_ids']}),
                   item_role='PRIMARY' if any(x['item_role'] == 'PRIMARY' for x in members) else 'GUARDRAIL',
                   basis_type='INFERRED' if any(x['basis_type'] == 'INFERRED' for x in members) else 'EXPLICIT',
                   hypothesis_ids=hs, support_count=len(hs),
                   shared_by_all_hypotheses=set(hs) == set(hypothesis_ids),
                   applicability='UNKNOWN', status='UNKNOWN',
                   applicability_questions=questions, alternative_interpretations=alternatives,
                   variants=members, merge_reason=g['reason'],
                   label_is_summary_only=True, evidence_ids=[])
        result.append(row)
    # Shared support is a scheduling hint, never evidence of truth/applicability.
    result.sort(key=lambda x: (not x['shared_by_all_hypotheses'], x['id']))
    return result, errors


def expand_semantic_checkpoint(task_id, run_id, instruction, assets, checkpoint, model_json):
    packet = {'task_instruction': instruction, 'checkpoint': checkpoint,
              'initial_sources': [{'source_id': key, **{k: reading.get(k) for k in
                  ('role', 'sha256', 'scope', 'read_complete', 'limitations', 'observed_text')}}
                  for key, reading in assets.items() if reading.get('role') == 'initial_asset']}
    raw = model_json(AMBIGUITY_PROMPT, packet, 'mam_acceptance_ambiguity:' + checkpoint['id'])
    try:
        analysis = validate_ambiguity(instruction, raw)
    except (ValueError, TypeError, KeyError) as error:
        raw = model_json(AMBIGUITY_PROMPT + '\nCorrect this schema/source error: ' + str(error),
                         {**packet, 'previous': raw}, 'mam_acceptance_ambiguity_repair:' + checkpoint['id'])
        analysis = validate_ambiguity(instruction, raw)
    if analysis['state'] != 'AMBIGUOUS':
        result, expansion, request = decompose_acceptance(task_id, run_id, instruction, assets,
                                                           model_json, checkpoint=checkpoint)
        result['semantic_analysis'] = analysis
        result['candidate_set_semantics'] = 'direct_decomposition_with_unknown_applicability'
        return result, {'ambiguity': raw, 'direct_expansion': expansion}, request
    expansions, variants, relations = {}, [], {}
    base = None
    for h in analysis['hypotheses']:
        scoped = {**checkpoint, 'interpretation_hypothesis': h}

        def expand(prompt, request, role):
            return model_json(prompt, request, role + ':' + h['id'])

        base, reply, _ = decompose_acceptance(task_id, run_id, instruction, assets,
                                              expand, checkpoint=scoped)
        expansions[h['id']] = reply
        relations[h['id']] = base['relations']
        for item in base['items']:
            variants.append({**item, 'id': h['id'] + '/' + item['id'],
                             'hypothesis_ids': [h['id']]})
    merge_packet = {'task_instruction': instruction, 'checkpoint': checkpoint,
                    'hypotheses': analysis['hypotheses'], 'candidates': [
                        {k: x[k] for k in ('id', 'target', 'predicate', 'basis_type',
                                           'item_role', 'outcome_ids', 'hypothesis_ids')}
                        for x in variants]}
    merge_raw = model_json(MERGE_PROMPT, merge_packet, 'mam_acceptance_union:' + checkpoint['id'])
    items, errors = union_candidates(variants, [h['id'] for h in analysis['hypotheses']], merge_raw)
    result = {**base, 'items': items, 'relations': [], 'semantic_analysis': analysis,
               'hypothesis_relations': relations, 'merge_errors': errors,
               'candidate_set_semantics': 'union_of_interpretations_not_mandatory_conjunction',
               'original_variant_count': len(variants)}
    return result, {'ambiguity': raw, 'expansions': expansions, 'merge': merge_raw}, packet
