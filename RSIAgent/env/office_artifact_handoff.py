"""Safely reconcile an Office editor with the exact artifact that will be scored."""
import base64
import inspect
import json


def _target_office_connection(host, preferred_port, target_url, *, allow_missing=False):
    """Discover local listeners, then select the unique owner of this file.

    Inspecting components is read-only. Never save through an unrelated editor
    or pick arbitrarily between two writable copies of the same document.
    The function runs inside the guest (and in local UNO integration tests).
    """
    import os
    from pathlib import Path
    import re
    import uno

    endpoints = {(host, preferred_port)}
    office_processes = []
    if host in ('127.0.0.1', 'localhost'):
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            try:
                if proc.stat().st_uid != os.getuid():
                    continue
                args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
                if not args or Path(args[0]).name not in ('soffice', 'soffice.bin', 'libreoffice', 'oosplash'):
                    continue
                office_processes.append(int(proc.name))
                for arg in args:
                    if not arg.startswith('--accept='):
                        continue
                    match = re.search(r'socket,host=(127\.0\.0\.1|localhost),port=(\d+)(?:;|,|$)', arg)
                    if match and 0 < int(match[2]) < 65536:
                        endpoints.add(('127.0.0.1', int(match[2])))
            except (OSError, ValueError):
                continue
    local = uno.getComponentContext()
    resolver = local.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver', local)
    owners, failures = [], []
    for address, port in sorted(endpoints):
        try:
            ctx = resolver.resolve('uno:socket,host=%s,port=%d;urp;StarOffice.ComponentContext' % (address, port))
            desktop = ctx.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop', ctx)
            enum = desktop.getComponents().createEnumeration()
            while enum.hasMoreElements():
                doc = enum.nextElement()
                if getattr(doc, 'URL', '') == target_url:
                    owners.append((desktop, doc, {'host': address, 'port': port}))
        except Exception as error:
            failures.append({'host': address, 'port': port, 'error': str(error)})
    # Aliases may refer to the very same endpoint; de-duplicate those probes.
    unique = {}
    for item in owners:
        unique.setdefault(item[2]['port'], item)
    owners = list(unique.values())
    writable = [item for item in owners if not item[1].isReadonly()]
    # A saved artifact can be graded directly from disk after the Actor closes
    # its editor. In that case there is no in-memory copy that could overwrite
    # the file, so synchronization must not require an open writable document.
    if not owners and allow_missing and (not office_processes or not failures):
        return None, None, {'host': host, 'port': preferred_port, 'disk_only': True}
    if not owners and not office_processes and host in ('127.0.0.1', 'localhost'):
        # The Actor may have saved and closed the editor before an external
        # write. With no local Office process there is no stale in-memory owner
        # to reconcile. Reopen the actual disk artifact under a fresh listener;
        # never use this fallback to bypass an inaccessible or readonly owner.
        import socket
        import subprocess
        import tempfile
        import time
        path = Path(uno.fileUrlToSystemPath(target_url))
        if not path.is_file():
            raise RuntimeError('Closed target artifact is missing')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            recovery_port = sock.getsockname()[1]
        profile = Path(tempfile.mkdtemp(prefix='rsiagent-office-handoff-'))
        command = ['libreoffice', '--nologo', '--nodefault', '--norestore',
                   '--nofirststartwizard',
                   '--accept=socket,host=127.0.0.1,port=%d;urp;StarOffice.ServiceManager' % recovery_port,
                   '-env:UserInstallation=' + profile.as_uri(), '--calc', str(path)]
        if os.environ.get('RSIAGENT_OFFICE_RECOVERY_HEADLESS') == '1':
            command.insert(1, '--headless')
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=True)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            try:
                ctx = resolver.resolve('uno:socket,host=127.0.0.1,port=%d;urp;StarOffice.ComponentContext' % recovery_port)
                desktop = ctx.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop', ctx)
                enum = desktop.getComponents().createEnumeration()
                while enum.hasMoreElements():
                    doc = enum.nextElement()
                    if getattr(doc, 'URL', '') == target_url and not doc.isReadonly():
                        return desktop, doc, {'host': '127.0.0.1', 'port': recovery_port,
                                              'recovered_closed_editor': True,
                                              'recovery_pid': process.pid}
            except Exception:
                pass
            if process.poll() is not None:
                break
            time.sleep(.2)
        raise RuntimeError('Could not reopen closed target under a controlled Office listener')
    if len(writable) != 1:
        raise RuntimeError('Expected one writable owner of target document, found %d; '
                           'listeners=%r; connection_errors=%r' % (len(writable), sorted(endpoints), failures))
    return writable[0]


class LibreOfficeArtifactHandoff:
    """Synchronize one open LibreOffice document through its UNO listener.

    A prepare/sync pair detects whether the Actor changed the disk file or the
    in-memory document. Conflicting changes fail closed; a stale clean document
    is discarded and reopened from disk before scoring.
    """

    def __init__(self, vm, path, *, host='127.0.0.1', port=2002):
        self.vm = vm
        self.path = str(path)
        self.host = host
        self.port = int(port)
        self._baseline_sha256 = None

    def _call(self, action, expected_sha256=None):
        request = json.dumps({
            'action': action,
            'path': self.path,
            'host': self.host,
            'port': self.port,
            'expected_sha256': expected_sha256,
        })
        request_b64 = base64.b64encode(request.encode()).decode('ascii')
        connection_source = inspect.getsource(_target_office_connection)
        script = f'''import hashlib, json, os, sys, uno
from com.sun.star.beans import PropertyValue

{connection_source}
request=json.loads(__import__('base64').b64decode({request_b64!r}))
path=os.path.abspath(request['path'])
url=uno.systemPathToFileUrl(path)
action=request['action']
def digest():
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()
desktop,doc,endpoint=_target_office_connection(request['host'],request['port'],url,
                                                allow_missing=True)
def open_doc():
    props=[]
    for name,value in [('Hidden',False),('ReadOnly',False),('UpdateDocMode',3)]:
        p=PropertyValue(); p.Name=name; p.Value=value; props.append(p)
    return desktop.loadComponentFromURL(url,'_blank',0,tuple(props))
if action=='prepare':
    if doc is None:
        print(json.dumps({{'ok':True,'action':'prepared','status':'disk_only',
                          'sha256':digest(),'document_modified':False,
                          'url':url,'control_endpoint':endpoint}}))
        sys.exit(0)
    if doc.isModified(): raise RuntimeError('target document has unsaved changes before Actor trial')
    print(json.dumps({{'ok':True,'action':'prepared','sha256':digest(),
                      'document_modified':bool(doc.isModified()),'url':doc.URL,
                      'control_endpoint':endpoint}}))
elif action=='sync':
    current=digest()
    expected=request.get('expected_sha256')
    if expected is None: raise RuntimeError('missing pre-Actor artifact fingerprint')
    if doc is None:
        print(json.dumps({{'ok':True,'status':'disk_only','disk_changed':current!=expected,
                          'editor_was_modified':False,'sha256_before':current,
                          'sha256_after':current,'control_endpoint':endpoint}}))
        sys.exit(0)
    dirty=bool(doc.isModified()) if doc is not None else False
    disk_changed=current!=expected
    if dirty and disk_changed:
        print(json.dumps({{'ok':False,'status':'conflict','reason':'disk and editor both changed',
                          'disk_sha256':current,'expected_sha256':expected,
                          'control_endpoint':endpoint}}))
        sys.exit(0)
    if doc is not None:
        if dirty: doc.store()
        doc.close(True)
    reopened=open_doc()
    if reopened is None: raise RuntimeError('LibreOffice could not reopen target artifact')
    after=digest()
    if after!=current and disk_changed:
        raise RuntimeError('artifact changed while stale editor was being discarded/reloaded')
    print(json.dumps({{'ok':True,'status':'reloaded','disk_changed':disk_changed,
                      'editor_was_modified':dirty,'sha256_before':current,
                      'sha256_after':after,'document_modified':bool(reopened.isModified()),
                      'url':reopened.URL,'control_endpoint':endpoint}}))
else:
    raise RuntimeError('unknown handoff action')
'''
        trace = self.vm.run_script('python', script, timeout=60, cap=4000)
        if trace.exit_code != 0 or trace.infra_fail or trace.timed_out:
            raise RuntimeError('LibreOffice artifact handoff failed: ' + trace.stdout[-1200:])
        value, _ = json.JSONDecoder().raw_decode(trace.stdout.strip())
        if not isinstance(value, dict):
            raise RuntimeError('LibreOffice handoff returned malformed data')
        if value.get('ok') is True and isinstance(value.get('control_endpoint'), dict):
            self.port = value['control_endpoint']['port']
            self.host = value['control_endpoint']['host']
        return value

    def prepare(self):
        result = self._call('prepare')
        if result.get('ok') is not True or not result.get('sha256'):
            raise RuntimeError('Could not establish artifact baseline: ' + repr(result))
        self._baseline_sha256 = result['sha256']
        return result

    def sync(self, *, stage=None, candidate=None):
        if not self._baseline_sha256:
            return {'configured': True, 'ok': False, 'status': 'not_prepared',
                    'error': 'Actor artifact baseline was not captured'}
        try:
            result = self._call('sync', self._baseline_sha256)
        except Exception as exc:  # grading a stale artifact is unsafe
            return {'configured': True, 'ok': False, 'status': 'sync_error',
                    'error': f'{type(exc).__name__}: {exc}'}
        if result.get('ok') is not True:
            return {'configured': True, **result}
        self._baseline_sha256 = result.get('sha256_after')
        return {'configured': True, **result}
