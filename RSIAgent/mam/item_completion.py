"""Host-only completion flags from normalized official item scores.

No evaluator source/description/answer is inspected. Bindings require unique
literal criterion names in public question labels and the original instruction.
An ambiguous or unsupported report leaves completion unknown.
"""
import ast
from collections import defaultdict
import hashlib
import json
import math
from pathlib import PurePosixPath
import re

from mam.attribution import source_only_attribution_input
from mam.candidate_dedup import target_scopes


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _tokens(text):
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    return set(re.findall(r'[^\W\d_]+', text.casefold(), flags=re.UNICODE))


def _normalized_items(report):
    """Recognize only a complete normalized weighted item-report schema."""
    if not isinstance(report, dict) or not isinstance(report.get('partial_scores'), dict):
        return None
    total = report.get('score')
    if type(total) not in (float, int) or not math.isfinite(total):
        return None
    items, weights = {}, {}
    for key, item in report['partial_scores'].items():
        if not isinstance(key, str) or not isinstance(item, dict):
            return None
        value, weight = item.get('score'), item.get('weight')
        maximum = item.get('max_score', 1)
        if (type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1
                or type(weight) not in (float, int) or not math.isfinite(weight) or weight <= 0
                or type(maximum) not in (float, int) or maximum != 1):
            return None
        items[key], weights[key] = float(value), float(weight)
    if (not items or not math.isclose(sum(weights.values()), 1, abs_tol=1e-9)
            or not math.isclose(sum(items[k] * weights[k] for k in items), total, abs_tol=1e-9)):
        return None
    return items


def _report_key(report):
    items = _normalized_items(report)
    if items is None:
        return None
    return _digest({'score': report['score'], 'items': items,
                    'weights': {key: report['partial_scores'][key]['weight'] for key in items}})


def _row_labels(outputs, packet):
    """Locate public question text beside declared spreadsheet answer cells.

    Only literal list/tuple rows observed by tools are parsed. Program text can
    identify the file being read but cannot supply a label or a factual value.
    Conflicting labels, files or worksheets remain ambiguous.
    """
    rows = list(outputs.values())
    scopes = target_scopes(rows)
    labels = defaultdict(set)
    for event in source_only_attribution_input(packet).get('events', []):
        if event.get('kind') != 'program' or event.get('exit_code', 0) not in (None, 0):
            continue
        stdout = event.get('stdout', '')
        if not isinstance(stdout, str):
            continue
        files = {PurePosixPath(f).name for f in re.findall(
            r'[\w./-]+\.(?:xlsx|xlsm|ods)\b', str(event.get('code', '')) + '\n' + stdout, re.I)}
        if len(files) != 1:
            continue
        filename = next(iter(files))
        sheet = None
        for line in stdout.splitlines():
            match = re.match(r'^SHEET\s+(.*?)\s+XML\s+', line)
            if match:
                sheet = match.group(1)
                continue
            match = re.match(r'^ROW(?:\s+\d+)?\s+(\[.*\])\s*$', line)
            if not match:
                continue
            try:
                cells = ast.literal_eval(match.group(1))
            except (ValueError, SyntaxError):
                continue
            if not isinstance(cells, list):
                continue
            cell_values = {}
            for cell in cells:
                if (isinstance(cell, (tuple, list)) and len(cell) >= 2
                        and isinstance(cell[0], str) and re.fullmatch(r'[A-Z]+[1-9]\d*', cell[0])):
                    cell_values[cell[0]] = cell[1]
            for output in rows:
                scope = scopes[output['id']]
                if (scope[0] != 'sheet_cells' or len(scope[3]) != 1
                        or PurePosixPath(scope[1]).name != filename
                        or (scope[2] and sheet != scope[2])):
                    continue
                column, number = scope[3][0]
                preceding = []
                for address, value in cell_values.items():
                    ref = re.fullmatch(r'([A-Z]+)([1-9]\d*)', address)
                    n = 0
                    for char in ref[1]:
                        n = n * 26 + ord(char) - 64
                    if (int(ref[2]) == number and n < column
                            and isinstance(value, str) and len(value.strip()) >= 3):
                        preceding.append((n, value.strip()))
                if preceding:
                    labels[output['id']].add(max(preceding)[1])
    return {key: next(iter(values)) for key, values in labels.items() if len(values) == 1}


class SealedItemCompletion:
    """Report contents stay on the host; only complete/pending flags leave it."""
    def __init__(self, instruction, events, observer):
        self.packet = {'instruction': instruction, 'events': events}
        self.observer = observer
        self.outputs = {}
        self.bindings = {}
        self.audit = {'status': 'not_bound'}
        self.seals = defaultdict(set)

    def bind(self, candidates, report):
        self.outputs = {o['id']: o for c in candidates
                        if c.get('problem_group', {}).get('role') == 'answer'
                        for o in c['problem_group'].get('outputs', [])}
        self.bindings = {}
        items = _normalized_items(report)
        if items is None:
            self.audit = {'status': 'unsupported_report_schema'}
            return
        labels = _row_labels(self.outputs, self.packet)
        instruction_tokens = _tokens(self.packet['instruction'])
        ambiguous = []
        for key in items:
            tokens = _tokens(key)
            matches = [identity for identity, label in labels.items()
                       if tokens and tokens <= instruction_tokens and tokens <= _tokens(label)]
            if len(matches) == 1:
                self.bindings[key] = matches[0]
            else:
                ambiguous.append(key)
        # An unassigned criterion might also constrain a matched answer. Require
        # complete unique coverage before using item maxima to close outputs.
        if ambiguous or set(self.bindings.values()) != set(self.outputs):
            self.bindings = {}
            self.audit = {'status': 'ambiguous_public_mapping',
                          'unmapped_item_count': len(ambiguous),
                          'public_labels_found': len(labels), 'output_count': len(self.outputs)}
            return
        self.audit = {'status': 'bound', 'criterion_to_output': dict(self.bindings),
                      'public_labels': labels,
                      'mapping_basis': 'unique literal criterion token in task and observed row label',
                      'descriptions_or_answers_read': False}

    def fingerprint(self):
        if not callable(self.observer) or not self.outputs:
            return None
        values = {}
        for identity, output in sorted(self.outputs.items()):
            value = self.observer(dict(id=identity, statement='Host completion state readback.',
                                       target_field=output['target_field']))
            if not isinstance(value, str) or not value:
                return None
            values[identity] = value
        return _digest(values)

    def seal(self, report, before, after):
        key = _report_key(report)
        if key is not None and before and before == after:
            self.seals[key].add(after)

    def evaluate(self, evaluate):
        try:
            before = self.fingerprint()
        except Exception:
            before = None
        report = evaluate()
        try:
            after = self.fingerprint()
        except Exception:
            after = None
        self.seal(report, before, after)
        return report

    def refresh(self, progress, report):
        """Recheck ALL groups, including reopening any item that lost its score."""
        items = _normalized_items(report)
        try:
            current = self.fingerprint()
        except Exception:
            current = None
        valid = (bool(self.bindings) and items is not None and set(items) == set(self.bindings)
                 and current in self.seals.get(_report_key(report), set()))
        completion = {}
        if valid:
            for output in self.outputs:
                scores = [value for key, value in items.items() if self.bindings[key] == output]
                completion[output] = bool(scores) and all(value == 1 for value in scores)
        progress.refresh_host_completion(completion, current if valid else None)
        return {'status': 'refreshed' if valid else 'unknown',
                'complete_outputs': [key for key, complete in completion.items() if complete],
                'unknown_or_incomplete_outputs': [key for key in self.outputs if not completion.get(key)]}
