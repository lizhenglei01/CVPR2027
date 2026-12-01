"""Evidence-derived coverage obligations, never task verdicts or score rules."""
from copy import deepcopy
import ast
import hashlib
import json
import re

from mam.attribution import _primary_observed_text, _source_contains_quote
from mam.visual_evidence import IMAGE_EVIDENCE_CONTRACT


CHECKS = {
    'C1': 'meaning', 'C2': 'title_completeness', 'C3': 'content_completeness',
    'C4': 'marker_boundaries', 'C5': 'field_value_pairing',
    'C6': 'export_structure', 'C7': 'template_preservation',
    'C8': 'records_vs_explanation', 'C9': 'optional_symbols',
}
DECISIONS = {'retained', 'not_retained', 'needs_observation', 'not_applicable'}
EXCLUSION_BASES = {'requirement_conflict', 'source_contradiction', 'meaning_loss', 'function_loss'}
REGISTRY_CONTRACT = (
    '\n\nCandidate registry contract: register a grounded alternative with the shared '
    'candidate schema before proposing exclusion; leave it in candidate_hypotheses. '
    'Return exclusion_proposals separately as '
    '{candidate_id,basis,source_quotes:[{source_kind,quote}],specific_loss}. '
    'basis=requirement_conflict|source_contradiction|meaning_loss|function_loss. '
    'Quote literal task_requirement/observed_source evidence of the specific violation '
    'or loss caused by the alternative, not merely that the current form works. '
    'Readability, convention, current correctness and unknown reader behavior alone '
    'are not refutations. Missing facts remain unresolved. The host checks provenance, '
    'not semantic truth; even a well-quoted exclusion awaits independent validation '
    'and cannot silently remove its candidate. This requires no additional inspection '
    'or format enumeration. Do not invent alternatives or source facts.'
    + IMAGE_EVIDENCE_CONTRACT)


def _key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()[:16]


def _literal_cell(text, address):
    # Decode candidate objects at their actual source offsets; the returned
    # quotation is a literal span, not a reserialized observation.
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', text):
        try:
            obj, end = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get('cell') == address:
            return text[match.start():end]
    return None


def _snapshots(packet):
    groups = {}
    for index, event in enumerate(packet.get('events', [])):
        if not isinstance(event, dict) or event.get('kind') != 'program':
            continue
        text = event.get('stdout')
        if not isinstance(text, str) or event.get('exit_code', 0) != 0:
            continue
        try:
            obj = json.loads(text)
        except ValueError:
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get('artifact'), str):
            continue
        # Reader snapshots may append a human label to the same artifact path.
        artifact = re.sub(r'\s+\([^)]*\)$', '', obj['artifact'])
        sheets = obj.get('sheets')
        if not isinstance(sheets, list):
            continue
        for sheet in sheets:
            if not isinstance(sheet, dict) or not isinstance(sheet.get('name'), str):
                continue
            cells = {}
            for row in sheet.get('rows', []):
                if not isinstance(row, list):
                    continue
                for cell in row:
                    if isinstance(cell, dict) and re.fullmatch(
                            r'[A-Z]+[1-9][0-9]*', str(cell.get('cell', ''))):
                        cells[cell['cell']] = cell.get('value')
            if cells:
                groups.setdefault((artifact, sheet['name']), []).append(
                    {'cells': cells, 'text': text, 'event_index': index})
    return groups


def review_items(packet):
    """Same-source table changes plus a general applicability review.

    Only complete JSON cell readbacks of the same artifact/sheet are compared.
    Other formats remain model-reviewed; this is not a claim to detect every
    change from arbitrary scripts, screenshots or incomplete inventories.
    """
    items = [{'item_id': 'submission', 'kind': 'submission',
              'artifact_location': 'submitted deliverables',
              'required_check_ids': list(CHECKS), 'observed_quotes': []}]

    def add(artifact, sheet, kind, location, checks, before, after, addresses):
        quotes = []
        for snapshot in (before, after):
            for address in addresses:
                quote = _literal_cell(snapshot['text'], address)
                if quote and quote not in quotes:
                    quotes.append(quote)
        if not quotes:
            return
        items.append({'item_id': 'change_' + _key((artifact, sheet, kind, location)),
            'kind': kind, 'artifact_location': f'{artifact}!{sheet}:{location}',
            'required_check_ids': checks, 'observed_quotes': quotes,
            'before_event_index': before['event_index'],
            'after_event_index': after['event_index'],
            'comparison_basis': 'first and latest same-artifact structured readbacks; '
                                'not proof that the first is an original template'})

    for (artifact, sheet), snapshots in _snapshots(packet).items():
        if len(snapshots) < 2:
            continue
        before, after = snapshots[0], snapshots[-1]
        a, b = before['cells'], after['cells']
        # Require identical address inventories. Missing cells in partial
        # readbacks must not masquerade as additions or deletions.
        if set(a) != set(b):
            continue
        header_row = min(int(re.search(r'\d+$', cell)[0]) for cell in a)
        for cell in a:
            row = int(re.search(r'\d+$', cell)[0])
            if row == header_row and a[cell] != b[cell]:
                kind = ('column_added' if a[cell] is None else
                        'column_removed' if b[cell] is None else 'column_changed')
                add(artifact, sheet, kind, cell, ['C1', 'C5', 'C7'], before, after, [cell])
        rows = sorted({int(re.search(r'\d+$', cell)[0]) for cell in a} - {header_row})
        for row in rows:
            addresses = [c for c in a if int(re.search(r'\d+$', c)[0]) == row]
            changed = [c for c in addresses if a[c] != b[c]]
            if not changed:
                continue
            populated_before = [c for c in addresses if a[c] is not None]
            populated_after = [c for c in addresses if b[c] is not None]
            if populated_before:
                add(artifact, sheet, 'existing_record_changed', f'row {row}',
                    ['C1', 'C7'], before, after, changed)
            elif populated_after:
                checks = ['C1', 'C5', 'C7']
                # One populated field in a multi-field table warrants checking
                # record/explanation boundaries, not labeling the row a note.
                if len(populated_after) == 1 and len(addresses) > 1:
                    checks.append('C8')
                add(artifact, sheet, 'row_added', f'row {row}', checks,
                    before, after, populated_after)
    return items


def prepare_request(request):
    prepared = deepcopy(request)
    items = review_items(prepared['data'])
    prepared['compatibility_review_items'] = items
    prepared['system'] += (
        '\n\nHost coverage assignments (derived from the supplied observations, '
        'not new task constraints or findings). Review every item/check pair '
        'separately; one passed check cannot replace another. General submission '
        'checks may be inapplicable with a reason. Observed change checks require '
        'an assessment, even when justified. Do not infer a defect from assignment.\n'
        + json.dumps({'check_ids': CHECKS, 'review_items': items}, ensure_ascii=False))
    prepared['system'] += REGISTRY_CONTRACT
    return prepared


def retain_candidate_registry(output, packet):
    """Keep registered trials; audit exclusions without inventing semantic proof."""
    normalized = deepcopy(output)
    rows = normalized.get('candidate_hypotheses', [])
    rows = rows if isinstance(rows, list) else []
    ids = {row.get('id'): row for row in rows if isinstance(row, dict)
           and isinstance(row.get('id'), str)}
    observed = _primary_observed_text(packet)
    report = {'exclusions': [], 'registration_gaps': [],
              'semantic_refutation_verified': False, 'auto_excluded_candidates': 0}
    proposals = normalized.get('exclusion_proposals', [])
    for proposal in proposals if isinstance(proposals, list) else []:
        if not isinstance(proposal, dict):
            report['exclusions'].append({'status': 'not_justified', 'reasons': ['invalid_proposal']})
            continue
        errors = []
        identity = proposal.get('candidate_id')
        row = ids.get(identity) if isinstance(identity, str) else None
        if row is None:
            errors.append('candidate_not_registered')
        if not isinstance(proposal.get('basis'), str) or proposal['basis'] not in EXCLUSION_BASES:
            errors.append('no_discriminating_basis')
        if not isinstance(proposal.get('specific_loss'), str) or not proposal['specific_loss'].strip():
            errors.append('missing_specific_loss')
        quotes = proposal.get('source_quotes')
        if not isinstance(quotes, list) or not quotes:
            errors.append('missing_source_quotes')
        else:
            for quote in quotes:
                if (not isinstance(quote, dict) or quote.get('source_kind') not in
                        ('task_requirement', 'observed_source') or not _source_contains_quote(
                            packet.get('instruction', '') if quote.get('source_kind') ==
                            'task_requirement' else observed, quote.get('quote'))):
                    errors.append('exclusion_quote_not_anchored')
        report['exclusions'].append({'candidate_id': identity, 'proposal': proposal,
            'status': 'not_justified' if errors else 'requires_independent_validation',
            'reasons': sorted(set(errors))})
        if row is not None:
            row['hypothesis_status'] = 'UNRESOLVED'
            facts = row.get('unresolved_facts')
            if not isinstance(facts, list):
                facts = []
            if all(isinstance(fact, str) for fact in facts):
                row['unresolved_facts'] = list(dict.fromkeys(facts + [
                    'Whether the proposed exclusion is established by independent validation.']))
    records = normalized.get('comparison_records', [])
    for record in records if isinstance(records, list) else []:
        if (isinstance(record, dict) and record.get('decision') == 'not_retained'
                and record.get('alternative') is not None and not record.get('candidate_id')):
            report['registration_gaps'].append({k: record.get(k) for k in
                ('check_id', 'observed_quote', 'alternative', 'reason')})
    normalized['candidate_retention'] = report
    return normalized


def _same_row_readback(quote, item, packet):
    """Link a literal application row to equal saved cell values, without fuzz."""
    match = re.search(r':row ([1-9][0-9]*)$', item['artifact_location'])
    if not match or not isinstance(quote, str):
        return False
    try:
        values = ast.literal_eval(quote)
        saved = json.loads(packet['events'][item['after_event_index']]['stdout'])
    except (ValueError, SyntaxError, TypeError, KeyError, IndexError):
        return False
    if not isinstance(values, list) or not isinstance(saved, dict):
        return False
    for sheet in saved.get('sheets', []):
        if not isinstance(sheet, dict):
            continue
        if f"!{sheet.get('name')}:row {match[1]}" not in item['artifact_location']:
            continue
        for row in sheet.get('rows', []):
            if isinstance(row, list) and row and all(isinstance(c, dict) and re.fullmatch(
                    r'[A-Z]+' + match[1], str(c.get('cell', ''))) for c in row):
                expected = [c.get('value') for c in row]
                if values == expected:
                    return True
    return False


def coverage(output, packet, items):
    """Check identifiers, provenance and coverage, never semantic correctness."""
    rows = output.get('comparison_records', []) if isinstance(output, dict) else []
    rows = rows if isinstance(rows, list) else []
    candidates = output.get('candidate_hypotheses', []) if isinstance(output, dict) else []
    candidates = candidates if isinstance(candidates, list) else []
    ids = {c.get('id') for c in candidates if isinstance(c, dict) and isinstance(c.get('id'), str)}
    assigned = {item['item_id']: item for item in items}
    satisfied, invalid = set(), []
    observed = _primary_observed_text(packet)
    for row in rows:
        if not isinstance(row, dict):
            invalid.append({'reason': 'record_not_object'})
            continue
        item_id, check_id = row.get('item_id'), row.get('check_id')
        if not isinstance(item_id, str) or not isinstance(check_id, str):
            invalid.append({'reason': 'missing_fixed_identifiers'})
            continue
        item = assigned.get(item_id)
        errors = []
        if not item or check_id not in CHECKS or check_id not in item['required_check_ids']:
            errors.append('unassigned_item_check')
        if not isinstance(row.get('decision'), str) or row['decision'] not in DECISIONS:
            errors.append('invalid_decision')
        if not isinstance(row.get('reason'), str) or not row['reason'].strip():
            errors.append('missing_reason')
        if not isinstance(row.get('artifact_location'), str) or not row['artifact_location'].strip():
            errors.append('missing_location')
        inapplicable_general = (item and item['kind'] == 'submission'
                                and row.get('decision') == 'not_applicable'
                                and row.get('requirement_quote') is None)
        if not inapplicable_general and not _source_contains_quote(
                packet.get('instruction', ''), row.get('requirement_quote')):
            errors.append('requirement_not_anchored')
        quote = row.get('observed_quote')
        if item and item['kind'] != 'submission':
            if row.get('decision') == 'not_applicable':
                errors.append('observed_change_requires_assessment')
            # Field pairing/layout may cite related headers, cells or merges in
            # the same artifact, not necessarily the changed cell itself.
            texts = [packet['events'][i].get('stdout', '') for i in
                     (item['before_event_index'], item['after_event_index'])]
            if not isinstance(quote, str) or not (any(
                    _source_contains_quote(text, quote) for text in texts)
                    or _same_row_readback(quote, item, packet)):
                errors.append('quote_not_linked_to_item')
        if quote is not None and not _source_contains_quote(observed, quote):
            errors.append('observation_not_anchored')
        elif quote is None and row.get('decision') not in ('not_applicable', 'needs_observation'):
            errors.append('missing_observation')
        if row.get('decision') == 'retained' and (
                not isinstance(row.get('candidate_id'), str) or row['candidate_id'] not in ids):
            errors.append('missing_candidate_reference')
        if errors:
            invalid.append({'item_id': item_id, 'check_id': check_id, 'reasons': errors})
        else:
            satisfied.add((item_id, check_id))
    missing = [{'item_id': item['item_id'], 'check_id': check_id}
               for item in items for check_id in item['required_check_ids']
               if (item['item_id'], check_id) not in satisfied]
    return {'complete': not missing, 'missing': missing, 'invalid_records': invalid,
            'checked_pairs': len(satisfied), 'required_pairs': sum(
                len(item['required_check_ids']) for item in items),
            'semantic_correctness_verified': False}
