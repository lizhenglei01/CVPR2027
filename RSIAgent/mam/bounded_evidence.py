"""Bounded original-file reads and narrowly recognized historical measurements.

No archived program or model-generated command is executed. Historical outputs
are usable only for the small producer patterns below, with both program and
output hashes retained. They are explicitly distinguished from a fresh read.
"""
from __future__ import annotations

import ast
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from zipfile import ZipFile


MAX_BYTES = 32 * 1024 * 1024
MAX_MEMBERS = 200
MAX_EXPANDED_BYTES = 64 * 1024 * 1024
MAX_TEXT = 90000


def digest_file(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError('Evidence file exceeds the bounded read limit')
    return sha256(path.read_bytes()).hexdigest()


class EvidenceReader:
    def __init__(self, output: Path, run_id: str, allowed_paths):
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.allowed = {str(Path(p).resolve(strict=True)) for p in allowed_paths}
        self.sources = {}
        self.errors = []

    def save(self, text, *, method, dependencies, target, state_scope,
             data=None, images=None, scope='source_content'):
        key = f'observation_{len(self.sources)}'
        record = {'run_id': self.run_id, 'text': text[:MAX_TEXT],
                  'method': method, 'dependencies': dependencies,
                  'target': target, 'state_scope': state_scope,
                  'data': data, 'scope': scope}
        path = self.output / (key + '.json')
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        row = {**record, 'provenance': str(path), 'sha256': digest_file(path),
               'kind': 'original_observation', 'source_format': 'observation_json',
               'images': images or [], 'text_truncated': len(text) > MAX_TEXT}
        self.sources[key] = row
        return key

    def read_file(self, path, *, dependencies=(), render=False, layout=False):
        path = Path(path).resolve(strict=True)
        if str(path) not in self.allowed:
            raise ValueError('Evidence path is not allowlisted')
        digest = digest_file(path)
        deps = [{'path': str(path), 'sha256': digest}, *dependencies]
        target, state = 'sha256:' + digest, 'bytes:' + digest
        if path.suffix.lower() == '.zip':
            return self.read_zip(path, dependencies=deps)
        if path.suffix.lower() == '.pdf':
            return self.read_pdf(path, dependencies=deps, target=target,
                                 state_scope=state, render=render, layout=layout)
        if path.suffix.lower() not in {'.txt', '.json', '.md', '.csv'}:
            return None
        text = path.read_text(errors='replace')
        data = json.loads(text) if path.suffix.lower() == '.json' else None
        return self.save(text, method='fresh_text_read', dependencies=deps,
                         target=target, state_scope=state, data=data)

    def read_pdf(self, path, *, dependencies, target, state_scope,
                 render=False, layout=False, backend='pdftotext'):
        if backend == 'pdftotext':
            process = subprocess.run(['pdftotext', '-layout', str(path), '-'],
                                     capture_output=True, text=True, timeout=30)
            if process.returncode:
                raise ValueError('PDF text extraction failed')
            text = process.stdout
        elif backend == 'mupdf':
            import fitz
            with fitz.open(path) as document:
                text = '\n'.join(page.get_text('text', sort=True) for page in document)
        else:
            raise ValueError('Unsupported PDF reader')
        # Rendering exposes damaged/empty text layers without claiming that an
        # image has already been read or that its text is machine-verified.
        stem = self.output / ('pdf_' + digest_file(path)[:20])
        images, fields = [], None
        if render:
            rendered = subprocess.run(['pdftoppm', '-f', '1', '-l', '2', '-scale-to',
                                      '1800', '-png', str(path), str(stem)],
                                     capture_output=True, timeout=30)
            images = ([{'path': str(p), 'sha256': digest_file(p)}
                       for p in sorted(self.output.glob(stem.name + '-*.png'))]
                      if rendered.returncode == 0 else [])
        if layout:
            import xml.etree.ElementTree as ET
            process = subprocess.run(['pdftotext', '-bbox-layout', str(path), '-'],
                                     capture_output=True, text=True, timeout=30)
            if process.returncode:
                raise ValueError('PDF layout extraction failed')
            pages = ET.fromstring(process.stdout).findall('.//{*}page')
            fields = [{'page': i + 1, 'words': [
                {'text': word.text or '', 'bbox': [float(word.attrib[k])
                 for k in ('xMin', 'yMin', 'xMax', 'yMax')]}
                for word in page.findall('.//{*}word')]}
                for i, page in enumerate(pages[:20])]
        return self.save(text, method='fresh_pdf_layout_read' if layout else 'fresh_pdf_text_read',
                         dependencies=dependencies, target=target,
                         state_scope=state_scope, images=images, data=fields,
                         scope='pdf_text_layer_and_layout' if layout else 'pdf_text_layer')

    def hash_file(self, path, *, dependencies=()):
        path = Path(path).resolve(strict=True)
        if str(path) not in self.allowed:
            raise ValueError('Evidence path is not allowlisted')
        digest = digest_file(path)
        data = {'sha256': digest, 'bytes': path.stat().st_size}
        return self.save(json.dumps(data), method='fresh_file_hash',
                         dependencies=[{'path': str(path), 'sha256': digest}, *dependencies],
                         target='sha256:' + digest, state_scope='bytes:' + digest, data=data)

    def read_zip(self, path, *, dependencies, inventory_only=False):
        """Inspect bounded members in memory; never extract paths from an archive."""
        inventory = []
        with ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_MEMBERS or len({x.filename for x in infos}) != len(infos):
                raise ValueError('ZIP inventory is too large or has duplicate members')
            if sum(x.file_size for x in infos) > MAX_EXPANDED_BYTES:
                raise ValueError('ZIP expanded bytes exceed limit')
            for info in infos:
                name = PurePosixPath(info.filename)
                if (name.is_absolute() or '..' in name.parts or '\\' in info.filename
                        or info.file_size > MAX_BYTES or info.flag_bits & 1
                        or (info.external_attr >> 16) & 0o170000 == 0o120000):
                    raise ValueError('Unsafe or oversized ZIP member')
                if info.is_dir():
                    continue
                raw = archive.read(info)
                digest = sha256(raw).hexdigest()
                inventory.append({'member': info.filename, 'bytes': len(raw), 'sha256': digest})
                if inventory_only:
                    continue
                if any(token in name.name.lower() for token in
                       ('_gt.', 'ground_truth', 'grader', 'score', 'reference')):
                    continue
                if name.suffix.lower() in {'.json', '.txt', '.md', '.csv'}:
                    text = raw.decode('utf-8', 'replace')
                    data = json.loads(text) if name.suffix.lower() == '.json' else None
                    self.save(text, method='fresh_zip_member_read', dependencies=dependencies,
                              target=f'{path}#{name}', state_scope='archive:' + dependencies[0]['sha256'],
                              data=data)
                elif name.suffix.lower() == '.pdf':
                    # Generated destination uses the content hash, never the
                    # untrusted member name.
                    copy = self.output / (digest + '.pdf')
                    copy.write_bytes(raw)
                    self.read_pdf(copy, dependencies=[*dependencies,
                                  {'path': str(copy), 'sha256': digest}],
                                  target=f'{path}#{name}',
                                  state_scope='archive:' + dependencies[0]['sha256'])
        return self.save(json.dumps(inventory), method='fresh_zip_inventory',
                         dependencies=dependencies, target=str(path),
                         state_scope='archive:' + dependencies[0]['sha256'], data=inventory)


def _call(node, name):
    return isinstance(node, ast.Call) and ast.unparse(node.func) == name


def _literal_assignments(tree):
    values = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        if not isinstance(node.targets[0], ast.Name):
            continue
        try:
            values[node.targets[0].id] = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            pass
    return values


def acquire_archived_measurements(run: Path, reader: EvidenceReader, cutoff: int):
    """Read computed member hashes / browser JSON, rejecting printed assertions.

    This recognizes data flow in a limited AST subset; it is not an interpreter
    or a proof of arbitrary historical programs. Unrecognized outputs stay leads.
    """
    for directory in sorted(run.glob('iter_*'), key=lambda p: int(p.name[5:])):
        if int(directory.name[5:]) > cutoff:
            continue
        turn, trace = directory / 'turn.txt', directory / 'trace.txt'
        if not turn.is_file() or not trace.is_file():
            continue
        if turn.stat().st_size > 2 * 1024 * 1024 or trace.stat().st_size > 2 * 1024 * 1024:
            continue
        try:
            code = json.loads(turn.read_text())['program']['code']
            tree = ast.parse(code)
        except (ValueError, KeyError, TypeError, SyntaxError):
            continue
        output = trace.read_text(errors='replace')
        if not output.rstrip().endswith('[exit 0]'):
            continue
        deps = [{'path': str(p.resolve()), 'sha256': digest_file(p)} for p in (turn, trace)]
        literals = _literal_assignments(tree)
        # Hash must be computed from ZipFile.read(loop_member), not a string
        # constant or an Actor-authored issue description.
        zip_names = {item.optional_vars.id for node in ast.walk(tree)
                     if isinstance(node, ast.With) for item in node.items
                     if isinstance(item.optional_vars, ast.Name)
                     and (_call(item.context_expr, 'zipfile.ZipFile')
                          or _call(item.context_expr, 'ZipFile'))}
        for loop in (n for n in ast.walk(tree) if isinstance(n, ast.For)):
            if not (isinstance(loop.target, ast.Tuple) and len(loop.target.elts) == 2
                    and all(isinstance(n, ast.Name) for n in loop.target.elts)
                    and isinstance(loop.iter, ast.Call)
                    and isinstance(loop.iter.func, ast.Attribute)
                    and loop.iter.func.attr == 'items'
                    and isinstance(loop.iter.func.value, ast.Name)):
                continue
            mapping = literals.get(loop.iter.func.value.id)
            if not isinstance(mapping, dict):
                continue
            member_name = loop.target.elts[0].id
            expected = {f'hashlib.sha256({z}.read({member_name})).hexdigest()' for z in zip_names}
            for node in ast.walk(loop):
                if not (_call(node, 'print') and len(node.args) >= 3
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                        and isinstance(node.args[1], ast.Name)
                        and node.args[1].id == member_name
                        and ast.unparse(node.args[2]) in expected):
                    continue
                prefix = node.args[0].value
                for member, original in mapping.items():
                    if not isinstance(member, str) or not isinstance(original, str):
                        continue
                    matches = re.findall(r'^' + re.escape(prefix + ' ' + member + ' ')
                                         + r'([a-f0-9]{64})(?:\s|$)', output, re.M)
                    if len(set(matches)) != 1:
                        continue
                    data = {'member': member, 'sha256': matches[0], 'original_path': original}
                    reader.save(json.dumps(data), method='archived_computed_zip_member_hash',
                                dependencies=deps, target=member,
                                state_scope=directory.name, data=data)
        # A literal object printed by the Actor does not qualify. The operand
        # must come directly from a browser read and the helper must return
        # parsed subprocess stdout. Only whole window.<object> reads qualify.
        helpers = set()
        for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
            stdout_vars = {n.targets[0].id for n in ast.walk(fn)
                           if isinstance(n, ast.Assign) and len(n.targets) == 1
                           and isinstance(n.targets[0], ast.Name) and _call(n.value, 'subprocess.run')}
            if any(isinstance(n, ast.Return) and _call(n.value, 'json.loads')
                   and len(n.value.args) == 1 and isinstance(n.value.args[0], ast.Attribute)
                   and n.value.args[0].attr == 'stdout'
                   and isinstance(n.value.args[0].value, ast.Name)
                   and n.value.args[0].value.id in stdout_vars for n in ast.walk(fn)):
                helpers.add(fn.name)
        bindings = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if not isinstance(target, ast.Name):
                        continue
                    bindings.pop(target.id, None)
                    value = node.value
                    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                            and value.func.id in helpers and len(value.args) == 1
                            and isinstance(value.args[0], ast.Constant)
                            and isinstance(value.args[0].value, str)
                            and re.fullmatch(r'window\.[A-Za-z_$][\w$]*', value.args[0].value)):
                        bindings[target.id] = value.args[0].value
            if not (isinstance(node, ast.Expr) and _call(node.value, 'print')):
                continue
            call = node.value
            if not (len(call.args) == 2 and isinstance(call.args[0], ast.Constant)
                    and isinstance(call.args[0].value, str) and _call(call.args[1], 'json.dumps')
                    and len(call.args[1].args) == 1
                    and isinstance(call.args[1].args[0], ast.Name)
                    and call.args[1].args[0].id in bindings):
                continue
            prefix = call.args[0].value + ' '
            lines = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
            if len(lines) != 1:
                continue
            try:
                data = json.loads(lines[0])
            except ValueError:
                continue
            reader.save(lines[0], method='archived_browser_json_read', dependencies=deps,
                        target=bindings[call.args[1].args[0].id],
                        state_scope=directory.name, data=data)


def _source_witness(run, source, cutoff):
    """Recover a same-run hash witness from current or archived metadata."""
    records = []
    if source.get('witness_path'):
        records.append((Path(source['witness_path']), source.get('witness_sha256')))
    legacy = source.get('same_run_hash_witness')
    if isinstance(legacy, dict) and legacy.get('path'):
        records.append((Path(run) / legacy['path'], legacy.get('sha256')))
    # Older discovery records may carry only the original-file digest. In
    # that case, find a computed same-run witness; a bare matching quote does
    # not suffice without checking its producing program below.
    if not records:
        for path in sorted(Path(run).glob('iter_*/trace.txt'),
                           key=lambda p: int(p.parent.name[5:])):
            if int(path.parent.name[5:]) <= cutoff and path.stat().st_size <= 2 * 1024 * 1024:
                if source['sha256'] in path.read_text(errors='replace'):
                    records.append((path, digest_file(path)))
    return records


def _computes_file_bytes_hash(tree):
    return any(
        _call(node, 'hashlib.sha256') and any(
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == 'read_bytes'
            for arg in node.args for inner in ast.walk(arg))
        for node in ast.walk(tree) if isinstance(node, ast.Call))


def verify_discovered_original(run, source, cutoff):
    """Return bound dependencies only for a computed same-run byte witness."""
    run = Path(run).resolve(strict=True)
    path = Path(source['provenance']).resolve(strict=True)
    if digest_file(path) != source['sha256']:
        raise ValueError('Discovered original changed')
    for candidate, expected_digest in _source_witness(run, source, cutoff):
        try:
            witness = candidate.resolve(strict=True)
            if (not witness.is_relative_to(run)
                    or not re.fullmatch(r'iter_\d+', witness.parent.name)
                    or int(witness.parent.name[5:]) > cutoff
                    or digest_file(witness) != expected_digest):
                continue
            producer = witness.with_name('turn.txt')
            code = json.loads(producer.read_text())['program']['code']
            tree = ast.parse(code)
            # A printed checksum is not a computed byte observation.
            if (source['sha256'] in code or source['sha256'] not in
                    witness.read_text(errors='replace')
                    or not _computes_file_bytes_hash(tree)):
                continue
            return [{'path': str(witness), 'sha256': digest_file(witness)},
                    {'path': str(producer), 'sha256': digest_file(producer)}]
        except (ValueError, OSError, KeyError, SyntaxError, TypeError):
            continue
    raise ValueError('No recognized same-run computed hash witness for original source')


def acquire_original_sources(run, discovered, output, cutoff):
    allowed = [row['provenance'] for row in discovered.values()
               if row.get('kind') in {'attested_initial_asset', 'same_run_witnessed_public_asset'}]
    reader = EvidenceReader(output, run.name, allowed)
    for path in allowed:
        source = next(row for row in discovered.values() if row.get('provenance') == path)
        try:
            dependencies = verify_discovered_original(run, source, cutoff)
            reader.read_file(path, dependencies=dependencies)
        except (ValueError, OSError, KeyError, SyntaxError, subprocess.TimeoutExpired) as error:
            reader.errors.append({'path': path, 'reason': str(error)})
    acquire_archived_measurements(run, reader, cutoff)
    return reader


_REGEX_READ = '''import re,json,sys
p=json.load(sys.stdin)
m=list(re.finditer(p['pattern'],p['text'],re.M))
if len(m)!=1: raise ValueError('Selector must match exactly once')
print(json.dumps({'value':m[0].group(p['group']),'quote':m[0].group(0)}))
'''


def evaluate_evidence_check(expression, sources):
    """Execute a small read/parse/compare AST; return all source leaves used.

    Literal candidates never become facts on their own. Every successful check
    must ultimately read a registered observation. Regex runs in a subprocess
    with a timeout; no model-supplied code is executed.
    """
    leaves = []
    budget = [100]

    def evaluate(node):
        budget[0] -= 1
        if budget[0] < 0:
            raise ValueError('Check AST exceeds node budget')
        if not isinstance(node, dict):
            if node is None or type(node) in (str, int, float, bool):
                return node
            raise ValueError('Unsupported check literal')
        op = node.get('op')
        if op in {'regex', 'json_pointer', 'file_sha256'}:
            source_id = node.get('source_id')
            source = sources.get(source_id, {})
            if source.get('kind') != 'original_observation':
                raise ValueError('Source is an assertion/lead, not an original observation')
            if node.get('target', source['target']) != source['target']:
                raise ValueError('Check targets a different object')
            if node.get('state_scope', source['state_scope']) != source['state_scope']:
                raise ValueError('Check uses a different state version')
            if op == 'regex':
                pattern = node.get('pattern')
                if not isinstance(pattern, str) or not 0 < len(pattern) <= 500:
                    raise ValueError('Invalid bounded regex selector')
                try:
                    import regex as bounded_regex
                except ImportError:
                    # Retain a bounded fallback on environments without the
                    # optional regex package; the common path avoids process
                    # startup latency for every extracted field.
                    process = subprocess.run([sys.executable, '-c', _REGEX_READ],
                        input=json.dumps({'text': source['text'], 'pattern': pattern,
                                          'group': node.get('group', 0)}),
                        capture_output=True, text=True, timeout=5)
                    if process.returncode:
                        raise ValueError('Selector is absent, ambiguous, or has an invalid group')
                    selected = json.loads(process.stdout)
                    value, quote = selected['value'], selected['quote']
                else:
                    try:
                        matches = list(bounded_regex.finditer(
                            pattern, source['text'], bounded_regex.M, timeout=2))
                        if len(matches) != 1:
                            raise ValueError('Selector must match exactly once')
                        value = matches[0].group(node.get('group', 0))
                        quote = matches[0].group(0)
                    except (TimeoutError, IndexError, bounded_regex.error) as error:
                        raise ValueError(f'Bounded regex selector failed: {error}') from error
            elif op == 'json_pointer':
                value = source.get('data')
                pointer = node.get('pointer', '')
                if not isinstance(pointer, str) or (pointer and not pointer.startswith('/')):
                    raise ValueError('Invalid JSON pointer')
                for component in pointer.split('/')[1:]:
                    component = component.replace('~1', '/').replace('~0', '~')
                    value = value[int(component)] if isinstance(value, list) else value[component]
                quote = source['text']
            else:
                if source['method'] not in {'fresh_pdf_text_read', 'fresh_text_read'}:
                    raise ValueError('Use the observed member digest for archive records')
                value = source['dependencies'][0]['sha256']
                quote = source['text']
            leaves.append({'source_id': source_id, 'value': value, 'quote': quote,
                           'dimension': node.get('dimension', 'source_content')})
            return value
        args = node.get('args', [])
        if not isinstance(args, list):
            raise ValueError('Check args must be a list')
        values = [evaluate(arg) for arg in args]
        if op == 'number' and len(values) == 1:
            text = str(values[0]).strip().replace(',', '')
            if not re.fullmatch(r'-?\d+(?:\.\d+)?', text):
                raise ValueError('Not a numeric field')
            return float(text) if '.' in text else int(text)
        if op == 'date_candidates' and len(values) == 1:
            from datetime import date
            parts = re.findall(r'\d+', str(values[0]))
            if len(parts) != 3:
                raise ValueError('Date selector must contain exactly three numeric components')
            nums = list(map(int, parts))
            candidates = []
            orders = [(0, 1, 2)] if len(parts[0]) == 4 else [(2, 1, 0), (2, 0, 1)]
            for year, month, day in orders:
                try:
                    candidates.append(date(nums[year], nums[month], nums[day]).isoformat())
                except ValueError:
                    pass
            if not candidates:
                raise ValueError('No valid calendar interpretation')
            return sorted(set(candidates))
        if op == 'disjoint' and len(values) == 2:
            if not all(isinstance(value, list) and value for value in values):
                raise ValueError('disjoint requires nonempty candidate lists')
            return not set(values[0]).intersection(values[1])
        if op in {'eq', 'ne', 'lt', 'le', 'gt', 'ge'} and len(values) == 2:
            left, right = values
            if op == 'eq': return type(left) == type(right) and left == right
            if op == 'ne': return type(left) != type(right) or left != right
            if op == 'lt': return left < right
            if op == 'le': return left <= right
            if op == 'gt': return left > right
            if op == 'ge': return left >= right
        if op in {'and', 'or'} and values and all(type(value) is bool for value in values):
            return all(values) if op == 'and' else any(values)
        if op == 'not' and len(values) == 1 and type(values[0]) is bool:
            return not values[0]
        raise ValueError('Unsupported evidence check operation')

    value = evaluate(expression)
    if not leaves:
        raise ValueError('A constant-only check is not evidence')
    return value, leaves
