"""Output-oriented scheduling for opt-in attribution; never an answer oracle.

Groups share investigation history, not causal truth. A positive aggregate score
does not certify completion of any particular output. Completion needs a trusted
host check tied to the current retained state, or the whole-task target.
"""
from copy import deepcopy
import hashlib
import json
import re

from mam.attribution import _primary_observed_text, _source_contains_quote
from mam.candidate_dedup import target_scopes


SCHEDULE_PROMPT = """Organize admitted candidates for execution, without reattributing,
inventing answers, deleting candidates, selecting Memory/Skill, or predicting scores.
Identify the user's independently requested answer/content outputs from the ORIGINAL
instruction. Separate these from preservation of supplied instructions/headings,
successful saving, and provenance checks. Merely quoting 'fill the file' does not
make every cell in that file an answer. Formatting explicitly requested as the
deliverable can itself be an answer/content output. Do not infer hidden scoring.
Group alternative methods or values addressing the SAME output problem; do not
merge the alternatives. A multi-part output group must enumerate its suboutputs.
Give independently checkable parts separate output IDs and concrete locations;
do not hide several requested answers inside one undivided output.
Keep delivery/version investigations separate from methods deriving the content,
even if both mention the same cells. Source-compliance counting/reading methods
can share the corresponding derivation group. Preserve every candidate.
Return compact JSON:
outputs:[{id:string,label:string,requirement_quote:literal instruction substring,
target_field:string}],
assignments:[{candidate_id:string,role:answer|delivery|support,
output_ids:list[string],reason:string,current_value_quote:string}].
Use answer only for deriving or changing the requested output itself, delivery for
persisting/identifying that output, and support for ancillary template repairs or
other issues. Support may have no output_ids. All alternative values for the same
output share a group, regardless of their inscription/category/algorithm labels.
For an executable isolated single-value edit, current_value_quote must be a literal
supplied primary observation recording that actual target's existing value, NOT
'old -> new'. Leave it empty if unavailable. Do not invent a replacement value,
rewrite a plan, certify completion, or force every output to have a candidate.
Actual ordering, checkpoints, partial progress and stopping belong to the host."""


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False,
                                    sort_keys=True).encode()).hexdigest()[:24]


def _cell_name(cell):
    column, number = cell
    name = ''
    while column:
        column, rem = divmod(column - 1, 26)
        name = chr(65 + rem) + name
    return name + str(number)


def schedule_request(rows, packet):
    # The full trajectory is not sent again. Primary quotes already admitted in
    # the queue suffice for scheduling; original source remains the guard.
    fields = ('id', 'statement', 'mechanism', 'target_field', 'alternative_value',
              'validation_plan', 'expected_decision_change', 'evidence',
              'trial_priority')
    return {'instruction': packet.get('instruction', ''),
            'candidates': [{k: row[k] for k in fields if k in row} for row in rows],
            'isolated_execution_trial': packet.get('isolated_execution_trial') is True}


def _overlaps(first, second):
    if first[0] == second[0] == 'sheet_cells':
        return first[1:3] == second[1:3] and bool(set(first[3]) & set(second[3]))
    # Free-form workflow locators cannot be proved equal by a cell parser.
    # Preserve the model-declared semantic link, explicitly unverified, rather
    # than inventing a cell identity. Conflicting concrete cells still fail.
    if 'ambiguous' in (first[0], second[0]):
        return False
    return True


def apply_schedule(rows, proposal, packet):
    """Validate identities/quotes/target overlap; retain failures in old order."""
    out = deepcopy(rows)
    audit = {'accepted': [], 'rejected': [], 'groups': []}
    if not isinstance(proposal, dict):
        return out, {**audit, 'error': 'invalid_proposal'}
    raw_outputs = proposal.get('outputs', [])
    assignments = proposal.get('assignments', [])
    if not isinstance(raw_outputs, list) or not isinstance(assignments, list):
        return out, {**audit, 'error': 'invalid_schema'}
    instruction = str(packet.get('instruction', ''))
    outputs, aliases, duplicate_outputs = {}, {}, set()
    for item in raw_outputs:
        if not isinstance(item, dict):
            continue
        identity, quote, target = (item.get(k) for k in ('id', 'requirement_quote', 'target_field'))
        if (not all(isinstance(v, str) and v.strip() for v in (identity, quote, target))
                or not _source_contains_quote(instruction, quote)):
            continue
        if identity in aliases:
            duplicate_outputs.add(identity)
            continue
        # Canonical identity below uses the public target, not the model's ID.
        aliases[identity] = {'id': 'output_' + _hash([quote, target]), **deepcopy(item)}
    for identity in duplicate_outputs:
        aliases.pop(identity, None)
    located = [dict(id='candidate:' + r['id'], target_field=r.get('target_field', '')) for r in out]
    located += [dict(id='output:' + key, target_field=value['target_field']) for key, value in aliases.items()]
    scopes = target_scopes(located)
    for key, item in aliases.items():
        scope = scopes['output:' + key]
        item['id'] = 'output_' + _hash([instruction, scope])
        # A model may name several structured answer locations as one output.
        # Split concrete cells deterministically so a partial success can never
        # be mistaken for completion of an entire range. No values are supplied.
        parts = []
        if scope[0] == 'sheet_cells' and len(scope[3]) > 1:
            for cell in scope[3]:
                part_scope = (*scope[:3], (cell,))
                part = deepcopy(item)
                part.update(id='output_' + _hash([instruction, part_scope]),
                            target_field=scope[1] + '!' + (scope[2] + '.' if scope[2] else '') + _cell_name(cell),
                            label=str(item.get('label', 'Output')) + ': ' + _cell_name(cell))
                parts.append(part)
        item['parts'] = parts or [deepcopy(item)]
        outputs[key] = item
    by_id = {r['id']: r for r in out}
    seen, invalid, valid = set(), set(), {}
    observed = _primary_observed_text(packet)
    for assignment in assignments:
        if not isinstance(assignment, dict):
            continue
        identity = assignment.get('candidate_id')
        if not isinstance(identity, str) or identity not in by_id:
            audit['rejected'].append({'reason': 'unknown_candidate'})
            continue
        if identity in seen:
            invalid.add(identity)
            continue
        seen.add(identity)
        role, ids = assignment.get('role'), assignment.get('output_ids')
        if (role not in ('answer', 'delivery', 'support') or not isinstance(ids, list)
                or not all(isinstance(x, str) and x in outputs for x in ids)
                or len(set(ids)) != len(ids) or (not ids and role != 'support')
                or not isinstance(assignment.get('reason'), str) or not assignment['reason'].strip()):
            audit['rejected'].append({'candidate_id': identity, 'reason': 'invalid_assignment'})
            continue
        scope = scopes['candidate:' + identity]
        if role == 'answer' and any(not _overlaps(scope, scopes['output:' + x]) for x in ids):
            audit['rejected'].append({'candidate_id': identity, 'reason': 'answer_target_not_linked'})
            continue
        valid[identity] = (assignment, scope)
    for identity in invalid:
        valid.pop(identity, None)
        audit['rejected'].append({'candidate_id': identity, 'reason': 'duplicate_assignment'})
    # Connected output sets form a problem group; methods affecting one member
    # of a multipart output therefore share progress with methods affecting all.
    components = {}
    for identity, (assignment, scope) in valid.items():
        role = assignment['role']
        ids = {part['id'] for x in assignment['output_ids'] for part in outputs[x]['parts']}
        if role == 'support':
            ids = {'support_' + _hash(scope)}
        components[identity] = (role, ids)
    changed = True
    while changed:
        changed = False
        for identity, (role, ids) in list(components.items()):
            union = set(ids)
            for other_role, other_ids in components.values():
                if role == other_role and union & other_ids:
                    union |= other_ids
            if union != ids:
                components[identity] = role, union
                changed = True
    for row in out:
        if row['id'] not in valid:
            continue
        assignment, scope = valid[row['id']]
        role, group_outputs = components[row['id']]
        parts = [part for x in assignment['output_ids'] for part in outputs[x]['parts']]
        if role == 'answer' and scope[0] == 'sheet_cells':
            part_scopes = target_scopes([dict(id=p['id'], target_field=p['target_field']) for p in parts])
            parts = [part for part in parts if _overlaps(scope, part_scopes[part['id']])]
        ids = list(dict.fromkeys(part['id'] for part in parts))
        group = {'id': 'problem_' + _hash([role, sorted(group_outputs)]),
                 'role': role, 'output_ids': sorted(group_outputs),
                 'candidate_output_ids': ids,
                 'outputs': list({p['id']: deepcopy(p) for x in outputs.values() for p in x['parts']
                                  if p['id'] in group_outputs}.values()),
                 'reason': assignment['reason'], 'semantic_link_verified': False}
        row['problem_group'] = group
        priority = row.get('trial_priority', {})
        quote = assignment.get('current_value_quote')
        ready = (role == 'answer' and packet.get('isolated_execution_trial') is True
                 and 'alternative_value' in row and row['alternative_value'] is not None
                 and scope[0] == 'sheet_cells' and len(scope[3]) == 1
                 and priority.get('trial_mode') == 'single_value_edit'
                 and priority.get('fact_dependency') in ('none', 'test_outcome')
                 and priority.get('current_target') is True
                 and isinstance(quote, str) and bool(quote.strip())
                 and _source_contains_quote(observed, quote))
        if ready:
            # Require the literal quote to identify the target, not merely to
            # contain some observed value. No fabricated arrow quote is accepted.
            ready = bool(re.search(r'(?<!\w)' + _cell_name(scope[3][0]) + r'(?!\w)', quote))
        row['output_schedule'] = {'role': role, 'ready_single_edit': bool(ready),
                                  'current_value_quote': quote if ready else '',
                                  'semantic_link_verified': False}
        if ready:
            row['priority_quote_repair'] = {'original_change_quote': priority.get('change_quote'),
                                           'anchored_change_quote': quote}
            row['trial_priority'] = {**priority, 'change_quote': quote}
        audit['accepted'].append(row['id'])
    groups = {r['problem_group']['id']: r['problem_group'] for r in out if 'problem_group' in r}
    audit['groups'] = list(groups.values())
    audit['unassigned_candidate_ids'] = [r['id'] for r in out if 'problem_group' not in r]
    return out, audit


def rank_scheduled_queue(queue):
    """Answer interventions precede delivery checks and auxiliary restoration."""
    def key(row):
        schedule = row.get('output_schedule') or {}
        role = schedule.get('role')
        if role not in ('answer', 'delivery', 'support'):
            return (2, 0, False, 0, row.get('validation_priority', 0))
        assessment = row.get('priority_assessment') or {}
        action = 0 if schedule.get('ready_single_edit') is True else assessment.get('action_tier', 4)
        return ({'answer': 0, 'delivery': 1, 'support': 3}.get(role, 2),
                action, row.get('hypothesis_status') != 'SUPPORTED',
                assessment.get('tier', 3), row.get('validation_priority', 0))
    return [{**r, 'validation_priority': i} for i, r in enumerate(sorted(queue, key=key), 1)]


class ProblemProgress:
    """Host-owned state survives rollback; model claims never close a group."""
    def __init__(self):
        self.groups = {}
        self.revision = 0

    def register(self, candidates):
        for candidate in candidates:
            group = candidate.get('problem_group')
            if not isinstance(group, dict):
                continue
            state = self.groups.setdefault(group['id'], {'trials': [], 'verified_complete_outputs': {}})
            state['role'] = group.get('role')
            state['output_ids'] = list(group.get('output_ids', []))

    def refresh_host_completion(self, completion, state_fingerprint):
        """Replace old flags from a sealed current report; missing is unknown."""
        for state in self.groups.values():
            if state.get('role') != 'answer':
                continue
            state['verified_complete_outputs'] = {
                identity: {'revision': self.revision, 'state_fingerprint': state_fingerprint,
                           'complete': True, 'evidence': 'Host-sealed official item maximum.'}
                for identity in state.get('output_ids', [])
                if state_fingerprint and completion.get(identity) is True}

    def context(self, candidate):
        group = candidate.get('problem_group')
        if not isinstance(group, dict):
            return {}
        state = deepcopy(self.groups.get(group['id'], {}))
        checks = state.pop('verified_complete_outputs', {})
        state['completed_output_ids'] = [key for key, value in checks.items()
                                         if value.get('revision') == self.revision]
        state['problem_group'] = deepcopy(group)
        state['pending_targets'] = [o['target_field'] for o in group.get('outputs', [])
                                    if o['id'] not in state['completed_output_ids']]
        state['completed_targets'] = [o['target_field'] for o in group.get('outputs', [])
                                      if o['id'] in state['completed_output_ids']]
        state['evidence_policy'] = ('Prior observations are scoped leads, not current facts. '
            'Verify artifacts still exist and read back current target state. '
            'Retained changes carry forward; rolled-back changes do not.')
        return state

    def solved(self, candidate):
        group = candidate.get('problem_group') or {}
        state = self.groups.get(group.get('id'), {})
        ids = group.get('candidate_output_ids', [])
        if not ids:
            return False
        checks = state.get('verified_complete_outputs', {})
        return all(checks.get(x, {}).get('revision') == self.revision for x in ids)

    def record(self, candidate, trial, evidence_paths=(), certificate=None, observations=()):
        group = candidate.get('problem_group')
        if not isinstance(group, dict):
            return
        if trial.get('retained'):
            # A retained change may invalidate other output checks. Fail open
            # rather than assuming apparently unrelated outputs were untouched.
            self.revision += 1
        state = self.groups.setdefault(group['id'], {'trials': [], 'verified_complete_outputs': {}})
        state['trials'].append({**deepcopy(trial), 'evidence_paths': list(evidence_paths),
                                'public_observations': deepcopy(list(observations))})
        state['retained_score'] = trial['score_after_decision']
        if not isinstance(certificate, dict) or certificate.get('host_verified') is not True:
            return
        if (certificate.get('candidate_id') != candidate['id']
                or certificate.get('retained_score') != trial['score_after_decision']
                or not isinstance(certificate.get('state_fingerprint'), str)
                or not certificate['state_fingerprint'].strip()):
            return
        if not trial.get('validation_performed') or not trial.get('retained'):
            return
        allowed = set(group['output_ids'])
        checks = certificate.get('checks')
        if not isinstance(checks, list):
            return
        for check in checks:
            if (isinstance(check, dict) and check.get('output_id') in allowed
                    and check.get('complete') is True and isinstance(check.get('evidence'), str)
                    and check['evidence'].strip()):
                state['verified_complete_outputs'][check['output_id']] = {
                    **deepcopy(check), 'revision': self.revision,
                    'state_fingerprint': certificate['state_fingerprint']}

    def snapshot(self):
        return deepcopy({'revision': self.revision, 'groups': self.groups})
