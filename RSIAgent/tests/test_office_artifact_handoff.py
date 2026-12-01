import os
from pathlib import Path
import socket
import subprocess
import time
from types import SimpleNamespace

import openpyxl
import pytest

from env.office_artifact_handoff import LibreOfficeArtifactHandoff


@pytest.fixture
def local_office(tmp_path):
    if not Path('/usr/bin/libreoffice').exists():
        pytest.skip('system LibreOffice is unavailable')
    if subprocess.run(['/usr/bin/python3', '-c', 'import uno']).returncode:
        pytest.skip('system Python UNO is unavailable')
    processes = []

    def start(path):
        port = _port()
        profile = tmp_path / ('profile-' + str(port))
        process = subprocess.Popen([
            '/usr/bin/libreoffice', '--headless', '--nologo', '--nodefault',
            '--norestore', '--nofirststartwizard',
            f'--accept=socket,host=127.0.0.1,port={port};urp;StarOffice.ServiceManager',
            '-env:UserInstallation=' + profile.as_uri(), '--calc', str(path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        processes.append(process)
        handoff = LibreOfficeArtifactHandoff(HostUnoVM(), path, port=port)
        deadline = time.monotonic() + 25
        while True:
            try:
                prepared = handoff.prepare()
                if prepared.get('status') == 'disk_only':
                    raise RuntimeError('Office has not opened the target yet')
                return process, port
            except Exception:
                if time.monotonic() > deadline:
                    raise
                time.sleep(.2)

    yield start
    for process in processes:
        try:
            os.killpg(process.pid, 15)
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass


def test_actor_reopens_calc_on_new_port_and_saved_candidate_survives(tmp_path, local_office):
    import hashlib
    path = tmp_path / 'submitted.xlsx'
    book = openpyxl.Workbook()
    book.active['B2'] = 'baseline'
    book.save(path)
    process, old_port = local_office(path)
    handoff = LibreOfficeArtifactHandoff(HostUnoVM(), path, port=old_port)
    handoff.prepare()
    _uno_call(HostUnoVM(), old_port, {'path': str(path), 'body': 'doc.close(True)'})
    os.killpg(process.pid, 15)
    process.wait(timeout=5)
    book = openpyxl.load_workbook(path)
    book.active['B2'] = 'Actor saved candidate'
    book.save(path)
    _, new_port = local_office(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = handoff.sync()
    assert result['ok'], result
    assert result['control_endpoint']['port'] == new_port != old_port
    assert result['sha256_before'] == result['sha256_after'] == digest
    _uno_call(HostUnoVM(), new_port, {'path': str(path), 'body': 'doc.store()'})
    assert openpyxl.load_workbook(path, data_only=True).active['B2'].value == 'Actor saved candidate'


def test_preferred_port_with_unrelated_workbook_cannot_capture_target(tmp_path, local_office):
    target, other = tmp_path / 'target.xlsx', tmp_path / 'unrelated.xlsx'
    for path, text in ((target, 'actual result'), (other, 'unrelated result')):
        book = openpyxl.Workbook()
        book.active['A1'] = text
        book.save(path)
    _, wrong_port = local_office(other)
    _, target_port = local_office(target)
    handoff = LibreOfficeArtifactHandoff(HostUnoVM(), target, port=wrong_port)
    result = handoff.prepare()
    assert result['control_endpoint']['port'] == target_port
    assert handoff.sync()['ok']
    assert openpyxl.load_workbook(other, data_only=True).active['A1'].value == 'unrelated result'


def test_actor_saved_and_closed_editor_uses_disk_edit_without_reopening(tmp_path, local_office, monkeypatch):
    import hashlib
    path = tmp_path / 'closed-result.xlsx'
    book = openpyxl.Workbook();book.active['C4'] = 'before';book.save(path)
    process, port = local_office(path)
    handoff = LibreOfficeArtifactHandoff(HostUnoVM(), path, port=port)
    handoff.prepare()
    _uno_call(HostUnoVM(), port, {'path':str(path), 'body':'doc.close(True)'})
    os.killpg(process.pid, 15);process.wait(timeout=5)
    book=openpyxl.load_workbook(path);book.active['C4']='saved candidate';book.save(path);book.close()
    expected=hashlib.sha256(path.read_bytes()).hexdigest()
    result = handoff.sync()
    assert result['ok'], result
    assert result['status'] == 'disk_only'
    assert result['sha256_before'] == result['sha256_after'] == expected
    assert openpyxl.load_workbook(path, data_only=True).active['C4'].value == 'saved candidate'


def test_closed_target_with_live_office_service_uses_saved_disk_artifact(tmp_path, local_office):
    import hashlib
    path = tmp_path / 'closed-target-live-office.xlsx'
    book = openpyxl.Workbook()
    book.active['B7'] = 'before'
    book.save(path)
    process, port = local_office(path)
    handoff = LibreOfficeArtifactHandoff(HostUnoVM(), path, port=port)
    handoff.prepare()

    # The Actor closes the workbook but leaves the UNO/LibreOffice process alive.
    _uno_call(HostUnoVM(), port, {'path': str(path), 'body': 'doc.close(True)'})
    book = openpyxl.load_workbook(path)
    book.active['B7'] = 'saved candidate'
    book.save(path)
    book.close()
    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    result = handoff.sync()
    assert result['ok'] is True, result
    assert result['status'] == 'disk_only'
    assert result['sha256_before'] == result['sha256_after'] == expected
    assert openpyxl.load_workbook(path, data_only=True).active['B7'].value == 'saved candidate'


def test_prepare_from_closed_target_with_live_office_service(tmp_path, local_office):
    import hashlib
    path = tmp_path / 'closed-before-prepare.xlsx'
    book = openpyxl.Workbook();book.active['B5'] = 'original';book.save(path)
    _, port = local_office(path)
    _uno_call(HostUnoVM(), port, {'path':str(path), 'body':'doc.close(True)'})
    handoff = LibreOfficeArtifactHandoff(HostUnoVM(), path, port=port)
    prepared = handoff.prepare()
    assert prepared['status'] == 'disk_only'
    assert prepared['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    book = openpyxl.load_workbook(path);book.active['B5'] = 'saved candidate';book.save(path)
    result = handoff.sync()
    assert result['ok'] and result['status'] == 'disk_only' and result['disk_changed']
    assert openpyxl.load_workbook(path, data_only=True).active['B5'].value == 'saved candidate'


class HostUnoVM:
    """Run the exact UNO bridge sent to a VM, using the host's system Python."""

    def run_script(self, lang, code, timeout=60, cap=4000):
        assert lang == 'python'
        try:
            result = subprocess.run(
                ['/usr/bin/python3', '-c', code], text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=timeout, check=False)
            return SimpleNamespace(stdout=result.stdout, exit_code=result.returncode,
                                   infra_fail=False, timed_out=False)
        except subprocess.TimeoutExpired as exc:
            return SimpleNamespace(stdout=str(exc.stdout or ''), exit_code=124,
                                   infra_fail=False, timed_out=True)


def _port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _uno_call(vm, port, code):
    result = vm.run_script('python', f'''import json, uno
local=uno.getComponentContext()
resolver=local.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver',local)
ctx=resolver.resolve('uno:socket,host=127.0.0.1,port={port};urp;StarOffice.ComponentContext')
desktop=ctx.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop',ctx)
url=uno.systemPathToFileUrl({code['path']!r})
enum=desktop.getComponents().createEnumeration()
doc=None
while enum.hasMoreElements():
    item=enum.nextElement()
    if getattr(item,'URL','')==url: doc=item; break
if doc is None: raise RuntimeError('test document not found')
{code['body']}
''', timeout=20)
    if result.exit_code != 0:
        raise RuntimeError(result.stdout)
    return result.stdout


@pytest.mark.skipif(not Path('/usr/bin/libreoffice').exists()
                    or not Path('/usr/bin/python3').exists(),
                    reason='system LibreOffice and Python UNO are required')
def test_stale_calc_copy_cannot_overwrite_external_artifact_during_score(tmp_path):
    pytest.importorskip('openpyxl')
    uno_check = subprocess.run(['/usr/bin/python3', '-c', 'import uno'], check=False)
    if uno_check.returncode:
        pytest.skip('system Python UNO module is unavailable')

    workbook = tmp_path / 'scored.xlsx'
    book = openpyxl.Workbook()
    sheet = book.active
    for cell, value in {'B4': 2, 'B5': 4, 'B6': 2, 'B7': 'old'}.items():
        sheet[cell] = value
    book.save(workbook)
    book.close()

    port = _port()
    profile = tmp_path / 'lo-profile'
    profile_url = profile.as_uri()
    accept = f'socket,host=127.0.0.1,port={port};urp;StarOffice.ServiceManager'
    log_path = tmp_path / 'libreoffice.log'
    log = log_path.open('w+')
    process = subprocess.Popen(
        ['/usr/bin/libreoffice', '--headless', '--nologo', '--nodefault',
         '--norestore', '--nofirststartwizard', f'--accept={accept}',
         f'-env:UserInstallation={profile_url}', '--calc', str(workbook)],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    vm = HostUnoVM()
    handoff = LibreOfficeArtifactHandoff(vm, workbook, port=port)
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                handoff.prepare()
                break
            except Exception:
                if time.monotonic() >= deadline:
                    log.flush()
                    raise RuntimeError('LibreOffice UNO did not become ready: '
                                       + log_path.read_text(errors='replace')[-1500:])
                time.sleep(.25)

        # Model an Actor replacing the file through a format-native writer while
        # Calc still holds the older, clean workbook in memory.
        book = openpyxl.load_workbook(workbook)
        sheet = book.active
        for cell, value in {'B4': 8, 'B5': 8, 'B6': 6, 'B7': 'new'}.items():
            sheet[cell] = value
        book.save(workbook)
        book.close()
        sync = handoff.sync()
        assert sync['ok'] is True
        assert sync['disk_changed'] is True
        assert sync['editor_was_modified'] is False
        assert sync['sha256_before'] == sync['sha256_after']

        # The T101 evaluator activates Calc, presses Ctrl+S, then reads B4:B7.
        # Saving the reopened UNO document exercises that same save/read handoff.
        _uno_call(vm, port, {'path': str(workbook), 'body': 'doc.store(); print("saved")'})
        book = openpyxl.load_workbook(workbook, data_only=True, read_only=True)
        observed = {cell: book.worksheets[0][cell].value
                    for cell in ('B4', 'B5', 'B6', 'B7')}
        book.close()
        assert observed == {'B4': 8, 'B5': 8, 'B6': 6, 'B7': 'new'}

        # If both representations changed independently, fail closed and preserve
        # the disk edit rather than saving a stale in-memory copy over it.
        handoff.prepare()
        _uno_call(vm, port, {'path': str(workbook),
                             'body': "doc.getSheets().getByIndex(0).getCellRangeByName('B4').setValue(9); print('dirty')"})
        book = openpyxl.load_workbook(workbook)
        book.worksheets[0]['B5'] = 12
        book.save(workbook)
        book.close()
        conflict = handoff.sync()
        assert conflict['ok'] is False
        assert conflict['status'] == 'conflict'
        book = openpyxl.load_workbook(workbook, data_only=True, read_only=True)
        assert book.worksheets[0]['B5'].value == 12
        book.close()
    finally:
        try:
            os.killpg(process.pid, 15)
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
        log.close()
