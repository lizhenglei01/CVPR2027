"""Portable Skill resources and isolated helper checks, independent of any task.

Checks here establish that a helper runs, never that the task answer is correct.
Only explicit tool packages enter the sandbox; the repository and user home do not.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import tempfile

from mam.store import atomic_json


BUILD_CONTRACT = (
    '\nOptional resource bundle contract: when a procedure needs reusable helpers, '
    'return JSON {"skills":[...]} using skill_name, applicability, preconditions, '
    'procedure, validation. Each skill may additionally have resources, an object '
    'mapping relative scripts/, references/, or assets/ paths to UTF-8 file contents, '
    'and checks, a list of {"argv":[...], "timeout":30}. Reference each resource '
    'from the procedure or prerequisites. Checks run in a disposable Linux workspace '
    'with your package at /work, explicit tools at /tools, no task VM, repository, '
    'home credentials, or network. Working directory is /work/<skill_name>. '
    'You may inspect the listed tools or develop a helper and try it through checks. '
    'Read-only tool files can be reused with a resource value {"tool":"tool-id/path"}; '
    'the copied file becomes part of the portable bundle. Include executable checks '
    'for helper code. A failed check returns its actual output for revision. Do not '
    'claim helper checks establish task correctness or replace Actor execution. '
    'A plain text Skill needs no resources or checks. Choose the method yourself; '
    'no particular tool, resource, or solution technique is required.'
)


def safe_path(name):
    if (not isinstance(name, str) or not name
            or not re.fullmatch(r'[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*', name)
            or any(part in {'.', '..'} for part in name.split('/'))):
        raise ValueError('Unsafe Skill bundle path')
    return PurePosixPath(name)


def validate_files(layer, files):
    if not isinstance(files, dict) or not files:
        raise ValueError('Empty component')
    limit, count, per_file = ((1024 * 1024, 64, 512 * 1024) if layer == 'skill'
                              else (24000, 6, 16000))
    if len(files) > count:
        raise ValueError('candidate exceeds component file budget')
    total = 0
    for name, content in files.items():
        safe_path(name)
        if not isinstance(content, str) or not content.strip() or '\x00' in content:
            raise ValueError('invalid component content')
        size = len(content.encode('utf-8'))
        if size > per_file:
            raise ValueError('oversized component content')
        total += size
    if total > limit:
        raise ValueError('candidate exceeds component context budget')


def skill_context(files):
    """Keep executable resources available by path, out of every Actor prompt."""
    result = {}
    for name, content in files.items():
        if name.endswith('/SKILL.md') or name == 'SKILL.md':
            result[name] = content
        elif not name.endswith('/SKILL.json'):
            result[name] = {'bytes': len(content.encode()),
                            'sha256': hashlib.sha256(content.encode()).hexdigest(),
                            'read_from_installed_bundle': True}
    return result


class SkillBuildSandbox:
    def __init__(self, tool_roots=()):
        self.tools = {}
        self.catalog = []
        for directory in tool_roots:
            root = Path(directory).expanduser().resolve(strict=True)
            metadata = json.loads((root / 'tool.json').read_text())
            identifier = metadata['id']
            if len(safe_path(identifier).parts) != 1:
                raise ValueError('Tool identifier must be a single safe path segment')
            if any(row['id'] == identifier for row in self.catalog):
                raise ValueError('Duplicate tool identifier')
            names = metadata.get('files', [])
            if not names:
                raise ValueError('Tool must declare its exposed files')
            for name in names:
                safe_path(name)
                path = root / name
                if path.is_symlink() or root not in path.resolve(strict=True).parents:
                    raise ValueError('Tool file escaped its explicit package')
                self.tools[identifier + '/' + name] = path.read_text()
            self.catalog.append({'id': identifier,
                                 'description': metadata.get('description', ''),
                                 'files': names, 'path': '/tools/' + identifier})

    def describe(self):
        return {'tools': self.catalog, 'network': False, 'task_state_access': False,
                'runtime': 'Linux scratch workspace; /usr runtimes; writable /work and /tmp',
                'isolated_checks_available': bool(shutil.which('bwrap'))}

    def unpack(self, raw):
        text = raw.strip()
        if text.startswith('```json') and text.endswith('```'):
            text = text[7:-3].strip()
        if not text.startswith(('{', '[')):
            return {}, []
        data = json.loads(text)
        rows = data.get('skills', [data]) if isinstance(data, dict) else data
        files, checks = {}, []
        for row in rows:
            resources = row.get('resources', {})
            declared_checks = row.get('checks', [])
            if not isinstance(resources, dict) or not isinstance(declared_checks, list):
                raise ValueError('resources must be an object and checks a list')
            if not resources and not declared_checks:
                continue
            name = row.get('skill_name', row.get('name'))
            if not isinstance(name, str) or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name):
                raise ValueError('Invalid resource owner')
            text_fields = json.dumps({key: value for key, value in row.items()
                                      if key not in {'resources', 'checks'}})
            executable = False
            for relative, content in resources.items():
                parts = safe_path(relative).parts
                if len(parts) < 2 or parts[0] not in {'scripts', 'references', 'assets'}:
                    raise ValueError('Resources must be in scripts/, references/, or assets/')
                if relative not in text_fields:
                    raise ValueError('Resource is not referenced by its Skill: ' + relative)
                if isinstance(content, dict) and set(content) == {'tool'}:
                    content = self.tools[content['tool']]
                target = name + '/' + relative
                if target in files:
                    raise ValueError('Duplicate resource path')
                files[target] = content
                executable |= parts[0] == 'scripts' or Path(relative).suffix in {
                    '.py', '.js', '.html', '.sh'}
            if executable and not declared_checks:
                raise ValueError('Executable helper requires at least one runnable check')
            for check in declared_checks:
                argv = check.get('argv')
                timeout = check.get('timeout', 30)
                if (not isinstance(argv, list) or not argv
                        or not all(isinstance(arg, str) and '\x00' not in arg for arg in argv)
                        or type(timeout) is not int or not 1 <= timeout <= 60):
                    raise ValueError('Invalid helper check argv or timeout (1..60 seconds)')
                checks.append({'skill_name': name, 'argv': argv, 'timeout': timeout})
        if files:
            validate_files('skill', files)
        if len(checks) > 16:
            raise ValueError('Too many helper checks')
        return files, checks

    def check(self, files, checks, work):
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, check in enumerate(checks):
            with tempfile.TemporaryDirectory(prefix='mam-skill-build-') as temporary:
                scratch = Path(temporary)
                package, tools = scratch / 'package', scratch / 'tools'
                package.mkdir()
                tools.mkdir()
                for root, mapping in ((package, files), (tools, self.tools)):
                    for name, text in mapping.items():
                        path = root / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(text)
                command = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session']
                for path in ('/usr', '/bin', '/lib', '/lib64'):
                    if Path(path).exists():
                        command += ['--ro-bind', path, path]
                command += ['--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
                            '--bind', str(package), '/work', '--ro-bind', str(tools), '/tools',
                            '--chdir', '/work/' + check['skill_name'], '--', *check['argv']]
                (package / check['skill_name']).mkdir(exist_ok=True)
                row = {**check, 'scope': 'helper_only', 'task_correctness_verified': False}
                with tempfile.TemporaryFile() as output:
                    try:
                        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                            start_new_session=True,
                            env={'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'LANG': 'C.UTF-8'})
                        try:
                            row['exit_code'] = process.wait(timeout=check['timeout'])
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                            row.update(exit_code=process.returncode, timed_out=True)
                    except OSError as error:
                        row.update(exit_code=None, error=str(error), isolation_unavailable=True)
                    output.seek(0, os.SEEK_END)
                    size = output.tell()
                    output.seek(max(0, size - 16000))
                    row['output'] = output.read().decode('utf-8', errors='replace')
                    row['output_truncated'] = size > 16000
                row['passed'] = row['exit_code'] == 0
                rows.append(row)
                atomic_json(work / f'check_{index + 1:03d}.json', row)
        report = {'checks': rows, 'passed': all(row['passed'] for row in rows),
                  'executed': bool(rows), 'scope': 'helper_only',
                  'task_correctness_verified': False}
        atomic_json(work / 'report.json', report)
        return report
