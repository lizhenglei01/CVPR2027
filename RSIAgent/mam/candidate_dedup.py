"""Conservative, auditable execution deduplication for the opt-in analyzers.

The model proposes equivalence, not causes or answers. Code checks identity and
explicit replacement values; uncertain groups stay separate. Original causes,
plans, evidence and IDs remain available after scheduling one shared trial.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import PurePosixPath
import re


DEDUP_PROMPT = """Group ONLY duplicate execution trials in the supplied admitted candidates.
Do not reattribute, rank, reject a hypothesis, invent an answer, or select Memory/Skill.
Two candidates are duplicates only if they concern the SAME artifact and target,
perform the SAME intervention or materially equivalent investigation, and preserve
the same non-target decisions with compatible necessary preconditions. Different
wording or causal explanations may describe one trial. A shared topic or target
alone is insufficient. Different replacement values, counting definitions,
boundaries, experiment conditions, or required observations must remain separate.
An inspection and an actual edit are not equivalent. Ranking labels are not the
execution semantics: compare the actual validation actions and unknown facts.
When execution_context.isolated_execution_trial is true, the host already
checkpoints the scored artifact. Generic "on a copy" versus "current trial
artifact" wording does not alone make separate trials; an explicitly different
artifact or destination still does. Compare the persisted intervention separately
from later supporting analysis. Different post-edit style comparisons, explanations
or independent reviews alone do not require repeating an identical edit and score;
their requirements remain archived with all member hypotheses. Routine safety
checks shared by a restore-to-source intervention may be performed once. Select
the representative retaining those checks. Do not erase a genuine missing source
value, incompatible condition, or an additional material edit under this rule.
Do not stop after one duplicate group. Retain all independent alternatives.
Return compact JSON: groups:list[object with member_ids:list[string],
representative_id:string, same_action:boolean, same_preconditions:boolean,
same_invariants:boolean, reason:string], related_not_duplicates:list[object with
member_ids:list[string],reason:string]. List only groups with at least two IDs;
use a supplied representative whose plan retains the whole shared trial. If
equivalence is uncertain, do not merge. No prose audits or rewritten plans."""


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


_FILE = re.compile(r'(?:/[^\s!,:;]+/)*[\w.-]+\.(?:xlsx|xlsm|xls|ods|csv|docx|pptx|pdf|json|txt|rpp|blend|svg)\b', re.I)
_CELL = re.compile(r'(?<!\w)\$?([A-Z]{1,3})\$?([1-9]\d*)(?:\s*:\s*\$?([A-Z]{1,3})\$?([1-9]\d*))?(?!\w)')


def _column(value):
    out = 0
    for char in value:
        out = out * 26 + ord(char) - ord('A') + 1
    return out


def _target_parts(row):
    target = row.get('target_field', '')
    file = _FILE.search(target)
    if file is None:
        return ('literal', ' '.join(target.split()))
    artifact = file.group()
    rest = target[file.end():]
    sheet = re.match(r"!\s*['\"]?([A-Za-z_][\w ]*)['\"]?[!.]", rest)
    sheet = sheet.group(1).strip() if sheet else ''
    if not artifact.lower().endswith(('.xlsx', '.xlsm', '.xls', '.ods')):
        return ('literal', ' '.join(target.split()))
    cells = set()
    for match in _CELL.finditer(rest):
        c1, r1, c2, r2 = match.groups()
        c2, r2 = c2 or c1, r2 or r1
        lo, hi = _column(c1), _column(c2)
        low, high = int(r1), int(r2)
        if lo > hi or low > high or (hi - lo + 1) * (high - low + 1) > 1024:
            return ('literal', ' '.join(target.split()))
        cells.update((column, row_number) for column in range(lo, hi + 1)
                     for row_number in range(low, high + 1))
    if not cells:
        return ('literal', ' '.join(target.split()))
    return ('sheet_cells', artifact, sheet, tuple(sorted(cells)))


def target_scopes(rows):
    """Resolve missing qualifiers only when the supplied targets are unambiguous."""
    parts = {row['id']: _target_parts(row) for row in rows}
    paths, sheets = {}, {}
    for part in parts.values():
        if part[0] != 'sheet_cells':
            continue
        _, artifact, sheet, _ = part
        base = PurePosixPath(artifact).name
        if '/' in artifact:
            paths.setdefault(base, set()).add(artifact)
        if sheet:
            sheets.setdefault(artifact, set()).add(sheet)
    scopes = {}
    for identity, part in parts.items():
        if part[0] != 'sheet_cells':
            scopes[identity] = part
            continue
        _, artifact, sheet, cells = part
        base = PurePosixPath(artifact).name
        known = paths.get(base, set())
        if '/' not in artifact and len(known) == 1:
            artifact = next(iter(known))
        # If a basename could denote multiple files, never resolve it by guessing.
        if '/' not in artifact and len(known) > 1:
            scopes[identity] = ('ambiguous', identity)
            continue
        named = sheets.get(artifact, set()) | sheets.get(base, set())
        if not sheet and len(named) == 1:
            sheet = next(iter(named))
        elif not sheet and len(named) > 1:
            scopes[identity] = ('ambiguous', identity)
            continue
        scopes[identity] = ('sheet_cells', artifact, sheet, cells)
    return scopes


def _value_key(row):
    return ('explicit', _json(row['alternative_value'])) if 'alternative_value' in row else ('unspecified',)


def possible_duplicates(rows):
    scopes = target_scopes(rows)
    seen = set()
    for row in rows:
        key = (scopes[row['id']], _value_key(row))
        if key in seen:
            return True
        seen.add(key)
    return False


def proposal_input(rows, *, isolated_execution_trial=False):
    fields = ('id', 'statement', 'mechanism', 'target_field', 'alternative_value',
              'expected_decision_change', 'unresolved_facts', 'validation_plan', 'trial_priority',
              'evidence', 'contrary_evidence')
    return {'candidates': [{k: row[k] for k in fields if k in row} for row in rows],
            'execution_context': {'isolated_execution_trial': bool(isolated_execution_trial),
                                  'scoring_and_rollback_owner': 'host'}}


def explicit_edit_groups(rows, *, isolated_execution_trial=False):
    """The same ready, single-value edit needs no semantic model vote."""
    if not isolated_execution_trial:
        return {'groups': []}
    scopes = target_scopes(rows)
    grouped = {}
    for row in rows:
        priority = row.get('trial_priority', {})
        scope = scopes[row['id']]
        if ('alternative_value' not in row or scope[0] == 'ambiguous'
                or (scope[0] == 'sheet_cells' and len(scope[3]) != 1)
                or priority.get('trial_mode') != 'single_value_edit'
                or priority.get('fact_dependency') not in ('none', 'test_outcome')
                or priority.get('current_target') is not True):
            continue
        grouped.setdefault((scope, _value_key(row)), []).append(row['id'])
    return {'groups': [dict(member_ids=ids, representative_id=ids[0], same_action=True,
                           same_preconditions=True, same_invariants=True,
                           proposed_by='explicit_edit_identity',
                           reason='Same isolated ready single-value edit on the same target; '
                                  'all member validation requirements are retained.')
                       for ids in grouped.values() if len(ids) > 1]}


def apply_duplicate_groups(rows, proposal):
    """Keep every input on invalid proposals; never merge incompatible values."""
    by_id = {row['id']: row for row in rows}
    scopes = target_scopes(rows)
    used, replacement, skipped = set(), {}, set()
    audit = {'input_count': len(rows), 'accepted_groups': [], 'rejected_groups': [],
             'related_not_duplicates': proposal.get('related_not_duplicates', []) if isinstance(proposal, dict) else []}
    groups = proposal.get('groups') if isinstance(proposal, dict) else None
    if not isinstance(groups, list):
        audit.update(output_count=len(rows), error='invalid_group_list')
        return deepcopy(rows), audit
    for group in groups:
        if not isinstance(group, dict):
            audit['rejected_groups'].append({'reason': 'invalid_group'})
            continue
        members = group.get('member_ids')
        reason = ''
        if (not isinstance(members, list) or len(members) < 2
                or not all(isinstance(x, str) and x in by_id for x in members)
                or len(set(members)) != len(members)):
            reason = 'unknown_or_invalid_members'
        elif any(x in used for x in members):
            reason = 'overlapping_group'
        elif not all(group.get(k) is True for k in ('same_action', 'same_preconditions', 'same_invariants')):
            reason = 'equivalence_not_asserted'
        elif group.get('representative_id') not in members:
            reason = 'invalid_representative'
        elif not isinstance(group.get('reason'), str) or not group['reason'].strip():
            reason = 'missing_equivalence_reason'
        elif len({scopes[x] for x in members}) != 1:
            reason = 'different_or_ambiguous_targets'
        elif len({_value_key(by_id[x]) for x in members}) != 1:
            reason = 'different_or_unspecified_replacement_values'
        if reason:
            audit['rejected_groups'].append({'group': deepcopy(group), 'reason': reason})
            continue
        originals = [deepcopy(by_id[x]) for x in members]
        representative = deepcopy(by_id[group['representative_id']])
        # Member IDs keep independently proposed experiment conditions distinct,
        # even when two groups happen to set the same field to the same value.
        key = [scopes[members[0]], _value_key(representative), sorted(members)]
        representative['id'] = 'trial_' + _digest(key)[:24]
        representative['equivalent_candidates'] = originals
        representative['dedup_member_ids'] = list(dict.fromkeys(
            x for row in originals for x in [row['id'], *(
                row.get('dedup_member_ids') if isinstance(row.get('dedup_member_ids'), list) else [])]
            if isinstance(x, str)))
        representative['deduplication'] = {
            'reason': group['reason'], 'target_and_values_checked': True,
            'semantic_equivalence_model_proposed': group.get('proposed_by') != 'explicit_edit_identity',
            'semantic_equivalence_proven': False,
            'representative_original_id': group['representative_id']}
        for field in ('evidence', 'contrary_evidence', 'unresolved_facts', 'prior_trial_ids'):
            representative[field] = list(dict.fromkeys(x for row in originals for x in row.get(field, [])))
        representative['origins'] = [deepcopy(origin) for row in originals for origin in row.get('origins', [])]
        for field in ('reported_observations', 'quote_format_repairs'):
            values = [deepcopy(x) for row in originals for x in row.get(field, [])]
            if values:
                representative[field] = values
        if (len({row['hypothesis_status'] for row in originals}) > 1
                or representative['contrary_evidence']):
            representative['hypothesis_status'] = 'UNRESOLVED'
            if not representative['unresolved_facts']:
                representative['unresolved_facts'] = ['The grouped causal interpretations remain unverified.']
        first = next(row['id'] for row in rows if row['id'] in members)
        replacement[first] = representative
        skipped.update(set(members) - {first})
        used.update(members)
        audit['accepted_groups'].append({'member_ids': members, 'trial_id': representative['id'],
                                          'representative_id': group['representative_id'], 'reason': group['reason']})
    if not audit['accepted_groups']:
        audit['output_count'] = len(rows)
        return deepcopy(rows), audit
    out = [replacement.get(row['id'], deepcopy(row)) for row in rows if row['id'] not in skipped]
    scopes_after = target_scopes(out)
    for row in out:
        related = [other['id'] for other in out if other is not row
                   and scopes_after[other['id']] == scopes_after[row['id']]]
        if related:
            row['shared_target_group'] = _digest(scopes_after[row['id']])[:16]
            row['competing_or_related_candidate_ids'] = related
        else:
            row.pop('shared_target_group', None)
            row.pop('competing_or_related_candidate_ids', None)
    audit['output_count'] = len(out)
    return out, audit


def history_with_duplicate_aliases(rows, history):
    """A performed shared trial also covers its original member IDs."""
    expanded = deepcopy(history)
    for candidate in rows:
        aliases = {x for x in candidate.get('dedup_member_ids', []) if isinstance(x, str)}
        for trial in history:
            if isinstance(trial, dict) and trial.get('candidate_id') in aliases:
                expanded.append({**deepcopy(trial), 'candidate_id': candidate['id']})
    return expanded
