"""Restore local VM artifacts and Actor context together after a scored trial.

QEMU snapshots cover guest-local state. They do not restore remote websites or
external services; those tasks need a caller-provided checkpoint implementation.
"""
from copy import deepcopy
import json
from uuid import uuid4

from mam.store import atomic_json


_READ_STATE = '''from pathlib import Path
import hashlib, json
marker = Path('/tmp/mam-candidate-checkpoint')
root = Path('/home/user/Desktop')
digest = hashlib.sha256()
for path in sorted(root.rglob('*')):
    digest.update(str(path.relative_to(root)).encode() + b'\\0')
    if path.is_symlink():
        digest.update(b'link:' + str(path.readlink()).encode())
    elif path.is_file():
        with path.open('rb') as stream:
            while True:
                block = stream.read(1024 * 1024)
                if not block: break
                digest.update(block)
    elif path.is_dir():
        digest.update(b'directory')
    digest.update(b'\\0')
print(json.dumps({'marker': marker.read_text(), 'desktop_sha256': digest.hexdigest()}))
'''


class VMTaskCheckpoint:
    scope = 'guest_local_vm_state_and_host_actor_context'

    @staticmethod
    def available(vm):
        provider = getattr(getattr(vm, 'env', None), 'provider', None)
        # Existing Docker/QEMU checkpoint mode is explicit. Never activate it
        # silently on a provider whose writable disks cannot be snapshotted.
        return (getattr(provider, '_checkpoint_state_dir', None) is not None
                and callable(getattr(provider, 'save_state', None))
                and callable(getattr(provider, 'revert_to_snapshot', None)))

    def __init__(self, vm, controller, session_state):
        if not self.available(vm):
            raise ValueError('A snapshot-capable local VM is required')
        self.vm, self.controller, self.session = vm, controller, session_state
        self.provider = vm.env.provider
        self.vm_path = getattr(vm.env, 'path_to_vm', '')
        self.host_state = (session_state.get('candidate_host_state')
                           or getattr(vm.env, 'user_simulator', None))

    def _host_snapshot(self):
        if self.host_state is None:
            return None
        return {key: deepcopy(getattr(self.host_state, key))
                for key in ('history', 'messages') if hasattr(self.host_state, key)}

    def _read(self):
        trace = self.vm.run_script('python', _READ_STATE, timeout=600)
        if trace.exit_code != 0 or trace.infra_fail:
            raise RuntimeError('Cannot verify guest checkpoint state')
        value, _ = json.JSONDecoder().raw_decode(trace.stdout.lstrip())
        if not all(isinstance(value.get(k), str) for k in ('marker', 'desktop_sha256')):
            raise ValueError('Invalid checkpoint observation')
        return value

    def capture(self):
        name = 'mam_candidate_' + uuid4().hex
        trace = self.vm.run_script('python',
            'from pathlib import Path\nPath("/tmp/mam-candidate-checkpoint").write_text('
            + repr(name) + ')', timeout=60)
        if trace.exit_code != 0 or trace.infra_fail:
            raise RuntimeError('Cannot prepare guest checkpoint marker')
        observed = self._read()
        self.provider.save_state(self.vm_path, name)
        c = self.controller
        return {'name': name, 'observation': observed,
                'host_state': self._host_snapshot(),
                'registry': deepcopy(c.store.active()),
                'runtime_state': deepcopy(self.session.get('runtime_state', {})),
                'post_score_history': deepcopy(c.post_score_history),
                'events': deepcopy(c.events),
                'action_recent': deepcopy(c.action_evidence.recent),
                'activation_iters': deepcopy(c.activation_iters),
                'verification_history': deepcopy(c.verification_history)}

    def restore(self, token):
        self.provider.revert_to_snapshot(self.vm_path, token['name'])
        self.provider._wait_for_vm_api()
        if self._read() != token['observation']:
            raise RuntimeError('Restored VM does not match its saved artifacts')
        c = self.controller
        atomic_json(c.store.registry, token['registry'])
        self.session['runtime_state'] = deepcopy(token['runtime_state'])
        c.post_score_history = deepcopy(token['post_score_history'])
        c.events = deepcopy(token['events'])
        c.verification_history = deepcopy(token['verification_history'])
        c.action_evidence.recent = deepcopy(token['action_recent'])
        c.activation_iters = deepcopy(token['activation_iters'])
        if self.host_state is not None and token['host_state'] is not None:
            # The benchmark's user simulator may keep an external relay thread.
            # Close that conversation before restoring its host-side messages;
            # the next reply starts a fresh thread from the restored context.
            if getattr(self.host_state, '_relay', None) is not None:
                self.host_state.close()
            for key, value in token['host_state'].items():
                setattr(self.host_state, key, deepcopy(value))
        c.pending = c.pending_direct_trial = None
        # Costs, consumed Actor iterations and validation history deliberately
        # survive rollback. A restored environment does not refund a trial.

    def matches(self, token):
        return (self._read() == token['observation']
                and self.controller.store.active() == token['registry']
                and self._host_snapshot() == token['host_state'])

    def discard(self, token):
        self.provider._monitor_command('delvm ' + token['name'], timeout=180)
