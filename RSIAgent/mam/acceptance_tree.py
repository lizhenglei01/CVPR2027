"""Task-derived checkpoints expanded separately into atomic acceptance trees."""
from __future__ import annotations

from dataclasses import asdict

from mam.acceptance_decomposition import decompose_acceptance
from mam.requirement_ledger import Source, ledger_from_json, locate_quote


CHECKPOINT_PROMPT = """Read ONLY the original task. Group its intended outcomes
into a small task-specific set of high-level checkpoints. Do not use a fixed
taxonomy or require a fixed number of branches. Each checkpoint must have a
coherent target scope AND acceptance purpose. Separate independently checkable
goals/constraints that apply to materially different target sets or require
different acceptance purposes. Do not merge them merely because they refer to
one overall file or project. Keep closely related workflow steps toward the
same deliverable together when sensible, but retain every required outcome
inside that checkpoint's outcomes list. Delivery/final actions must not
disappear inside preparation. Preserve constraints, negation, alternatives and
conditions. An outcome may itself be a condition, not an unconditional duty.
Do not generate detailed artifact properties, thresholds, or scoring rules.
The final artifact is not available and must not influence goal selection.
Before grouping, identify the action, affected target scope and expected
result of each task outcome. Group those outcomes by their acceptance purpose.
Explain the grouping. An overall document/project name is not sufficient
reason to merge an intended change with a restriction on a different target
scope. Related workflow actions may share a branch when they serve the same
end result, with every action retained as an outcome.

Return JSON {checkpoints:[{id,title,target,predicate,kind:OBLIGATION|CONDITION,
task_scope_quote,grouping_reason,
outcomes:[{id,action,target_scope,expected_result,description,task_quote}]}],
relations:[{id,kind:AND|OR|IF|DEPENDS_ON,members:[checkpoint ids or relation ids],
source_refs:[{source_id:'task_instruction',quote:exact task substring}]}],
limitations:[string]}.
Each task_scope_quote/task_quote is an exact, uniquely locatable task substring.
Separate checkpoints are jointly required by default; use relations for
alternatives and conditional branches instead of making all branches duties.
Within a checkpoint, preserve any alternatives/conditions when expanding later.
Do not score, consult a grader, inspect artifacts or analyze past agent claims.
"""


TREE_AUDIT_PROMPT = """Audit this candidate acceptance tree against the original
task only. Check that major goals, scope restrictions, delivery/final actions,
and AND/OR/conditional semantics survive both grouping and leaf expansion.
Do not invent new obligations or use hidden scores. A preservation guardrail
does not replace an intended output/change. An inferred item remains a
candidate with unsettled applicability, not a confirmed duty.
Return JSON {coverage_state:PROVISIONAL_COVERED|UNKNOWN,
issues:[{kind:MISSING_OUTCOME|UNSUPPORTED_GOAL|WRONG_BRANCH|RELATION_ISSUE,
task_quote:exact task substring,checkpoint_id:string|null,item_id:string|null,relation_id:string|null,
reason:string}],limitations:[string]}.
No issues does not prove semantic completeness. Report actual gaps, not a
fixed desired number of branches or checks. Return concise findings only.
"""


def _acyclic(relations):
    graph = {x.id: x.members for x in relations}
    visiting, visited = set(), set()

    def visit(identity):
        if identity in visiting:
            raise ValueError('Cyclic checkpoint relation')
        if identity in visited or identity not in graph:
            return
        visiting.add(identity)
        for member in graph[identity]:
            visit(member)
        visiting.remove(identity)
        visited.add(identity)

    for identity in graph:
        visit(identity)


def validate_checkpoints(task_id, run_id, instruction, raw):
    if not isinstance(raw, dict) or not isinstance(raw.get('checkpoints'), list) or not raw['checkpoints']:
        raise ValueError('Missing high-level checkpoints')
    source = Source('task_instruction', instruction)
    rows, checkpoints, all_outcomes = [], [], set()
    for item in raw['checkpoints']:
        if not isinstance(item, dict):
            raise ValueError('Invalid checkpoint')
        quote = asdict(locate_quote(source, item.get('task_scope_quote', '')))
        if not isinstance(item.get('title'), str) or not item['title'].strip():
            raise ValueError('Missing checkpoint title')
        if not isinstance(item.get('grouping_reason'), str) or not item['grouping_reason'].strip():
            raise ValueError('Missing checkpoint grouping reason')
        if any(k in item for k in ('score', 'points', 'status')):
            raise ValueError('Checkpoint plan cannot score or assess completion')
        outcomes = item.get('outcomes')
        if not isinstance(outcomes, list) or not outcomes:
            raise ValueError('Checkpoint must retain its task outcomes')
        normalized = []
        for outcome in outcomes:
            identity = outcome.get('id')
            if not isinstance(identity, str) or not identity or identity in all_outcomes:
                raise ValueError('Missing or duplicate outcome ID')
            if not isinstance(outcome.get('description'), str) or not outcome['description'].strip():
                raise ValueError('Missing outcome description')
            if any(not isinstance(outcome.get(k), str) or not outcome[k].strip()
                   for k in ('action', 'target_scope', 'expected_result')):
                raise ValueError('Outcome needs action, target_scope and expected_result')
            all_outcomes.add(identity)
            ref = asdict(locate_quote(source, outcome.get('task_quote', '')))
            normalized.append({**outcome, 'task_ref': ref})
        rows.append({'id': item.get('id'), 'kind': item.get('kind', 'OBLIGATION'),
                     'target': item.get('target'), 'predicate': item.get('predicate'),
                     'evidence_needed': 'Expand this checkpoint into source-bound atomic candidates.',
                     'source_refs': [quote]})
        checkpoints.append({**item, 'task_scope_ref': quote, 'outcomes': normalized})
    ledger = ledger_from_json(task_id, run_id, [source], {
        'requirements': rows, 'relations': raw.get('relations', [])})
    _acyclic(ledger.relations)
    return {'checkpoints': checkpoints,
            'relations': [asdict(x) for x in ledger.relations],
            'limitations': raw.get('limitations', [])}


def _audit(instruction, checkpoints, relations, reply):
    if not isinstance(reply, dict) or not isinstance(reply.get('issues'), list):
        return {'state': 'UNKNOWN', 'independently_verified': False,
                'issues': [], 'audit_error': 'Invalid coverage audit response'}
    source = Source('task_instruction', instruction)
    parents = {x['id'] for x in checkpoints}
    leaves = {x['id'] for c in checkpoints for x in c['items']}
    relation_ids = {x['id'] for x in relations} | {r['id'] for c in checkpoints for r in c['relations']}
    issues, errors = [], []
    for issue in reply['issues']:
        try:
            if issue.get('kind') not in {'MISSING_OUTCOME', 'UNSUPPORTED_GOAL', 'WRONG_BRANCH', 'RELATION_ISSUE'}:
                raise ValueError('Invalid audit issue kind')
            ref = asdict(locate_quote(source, issue.get('task_quote', '')))
            if issue.get('checkpoint_id') is not None and issue['checkpoint_id'] not in parents:
                raise ValueError('Unknown checkpoint in audit')
            issue = dict(issue)
            if issue.get('kind') == 'RELATION_ISSUE' and issue.get('item_id') in relation_ids:
                issue['relation_id'], issue['item_id'] = issue['item_id'], None
            if issue.get('item_id') is not None and issue['item_id'] not in leaves:
                raise ValueError('Unknown item in audit')
            if issue.get('relation_id') is not None and issue['relation_id'] not in relation_ids:
                raise ValueError('Unknown relation in audit')
            issues.append({**issue, 'task_ref': ref})
        except (ValueError, TypeError, KeyError) as error:
            errors.append(str(error))
    return {'state': ('PROVISIONAL_COVERED' if not issues and not errors
                       and reply.get('coverage_state') == 'PROVISIONAL_COVERED' else 'UNKNOWN'),
            'independently_verified': False, 'issues': issues,
            'audit_errors': errors, 'limitations': reply.get('limitations', [])}


def decompose_acceptance_tree(task_id, run_id, instruction, assets, model_json, *, semantic=False):
    """Plan from task only, expand each branch afresh, then audit task coverage."""
    request = {'task_id': task_id, 'run_id': run_id, 'task_instruction': instruction}
    plan_raw = model_json(CHECKPOINT_PROMPT, request, 'mam_acceptance_checkpoints')
    try:
        plan = validate_checkpoints(task_id, run_id, instruction, plan_raw)
    except (ValueError, TypeError, KeyError) as error:
        plan_raw = model_json(CHECKPOINT_PROMPT + '\nCorrect the source/schema error: ' + str(error),
                              {**request, 'previous': plan_raw}, 'mam_acceptance_checkpoint_repair')
        plan = validate_checkpoints(task_id, run_id, instruction, plan_raw)
    branches, flat_items, child_relations, raw_branches, sources = [], [], [], {}, []
    for checkpoint in plan['checkpoints']:
        # Separate calls share task/assets, not another branch's generated leaves.
        def expand(prompt, packet, role):
            return model_json(prompt, packet, role + ':' + checkpoint['id'])

        if semantic:
            from mam.semantic_acceptance import expand_semantic_checkpoint
            result, raw, _ = expand_semantic_checkpoint(task_id, run_id, instruction, assets,
                                                        checkpoint, expand)
        else:
            result, raw, _ = decompose_acceptance(task_id, run_id, instruction, assets,
                                                  expand, checkpoint=checkpoint)
        raw_branches[checkpoint['id']] = raw
        sources = result['sources']
        prefix = checkpoint['id'] + '/'
        items = [{**x, 'id': prefix + x['id']} for x in result['items']]
        relations = [{**x, 'id': prefix + x['id'],
                      'members': [prefix + m for m in x['members']]}
                     for x in result['relations']]
        outcome_coverage = {x['id']: [i['id'] for i in items if i['item_role'] == 'PRIMARY'
                                      and x['id'] in i['outcome_ids']]
                            for x in checkpoint['outcomes']}
        branches.append({**checkpoint, 'items': items, 'relations': relations,
                         'outcome_coverage': outcome_coverage,
                         'limitations': result['limitations'],
                         **{k: result[k] for k in ('semantic_analysis', 'hypothesis_relations',
                            'merge_errors', 'candidate_set_semantics', 'original_variant_count') if k in result}})
        flat_items.extend(items)
        child_relations.extend(relations)
    audit_packet = {**request, 'checkpoints': [{
        **{k: c[k] for k in ('id', 'title', 'target', 'predicate', 'task_scope_quote', 'grouping_reason', 'outcomes')},
        'items': [{k: i[k] for k in ('id', 'target', 'predicate', 'basis_type', 'item_role', 'outcome_ids')}
                  for i in c['items']], 'relations': c['relations']} for c in branches],
        'checkpoint_relations': plan['relations']}
    if semantic:
        audit_packet['candidate_set_semantics'] = 'Union of hypotheses; shared support is not truth or applicability.'
    audit_raw = model_json(TREE_AUDIT_PROMPT, audit_packet, 'mam_acceptance_tree_coverage')
    result = {'schema': ('semantic_atomic_acceptance_tree_v1' if semantic else 'candidate_atomic_acceptance_tree_v1'), 'task_id': task_id,
              'run_id': run_id, 'root': {'id': 'task', 'children': branches},
              'checkpoint_relations': plan['relations'], 'items': flat_items,
              'relations': child_relations, 'sources': sources,
              'coverage': _audit(instruction, branches, plan['relations'], audit_raw),
              'completion_claim_allowed': False, 'points_assigned': False,
              'semantic_support_verified': False, 'limitations': plan['limitations']}
    return result, {'checkpoints': plan_raw, 'branches': raw_branches, 'coverage': audit_raw}, request
