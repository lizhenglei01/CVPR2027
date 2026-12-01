"""Narrow read-only guest probe for an attested historical VM checkpoint.

The caller restores a checkpoint before constructing this adapter.  This
module does not choose, restore, or silently assume a VM state.  It accepts
only caller-allowlisted guest files and never runs model-generated commands.
"""
from __future__ import annotations

import json
from pathlib import PurePosixPath
import shlex


_GUEST_READ = r'''import hashlib, json, pathlib, subprocess, sys
path = pathlib.Path(sys.argv[1]).resolve(strict=True)
if not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
    raise ValueError('Invalid probe file')
payload = path.read_bytes()
suffix = path.suffix.lower()
if suffix == '.pdf':
    process = subprocess.run(['pdftotext', '-layout', str(path), '-'],
                             capture_output=True, text=True, timeout=20)
    observed = process.stdout if process.returncode == 0 else ''
    scope = 'pdf_text_layer_only'
elif suffix in {'.txt', '.md', '.json', '.csv'}:
    observed = payload.decode('utf-8', 'replace')
    scope = 'entire_text_file'
else:
    observed = ''
    scope = 'hash_only_unsupported_format'
print(json.dumps({'sha256': hashlib.sha256(payload).hexdigest(),
                  'bytes': len(payload), 'scope': scope,
                  'observed_text': observed[:20000],
                  'text_truncated': len(observed) > 20000}))
'''


class RestoredVMReadOnlyProbe:
    def __init__(self, *, vm, checkpoint, token: dict, run_id: str,
                 checkpoint_run_id: str, allowed_paths: set[str]):
        if not run_id or checkpoint_run_id != run_id:
            raise ValueError('Checkpoint is not attested for this run')
        if not callable(getattr(checkpoint, 'matches', None)) or not checkpoint.matches(token):
            raise ValueError('Restored VM does not match its checkpoint')
        if not allowed_paths or any(not PurePosixPath(path).is_absolute()
                                    for path in allowed_paths):
            raise ValueError('Guest probe paths require an absolute allowlist')
        self.vm, self.checkpoint, self.token = vm, checkpoint, token
        self.run_id, self.allowed_paths = run_id, frozenset(allowed_paths)

    def read_file(self, path: str) -> dict:
        if path not in self.allowed_paths:
            raise ValueError('Guest path is not in the probe allowlist')
        if not self.checkpoint.matches(self.token):
            raise ValueError('Guest checkpoint changed before probe')
        command = 'python3 -c ' + shlex.quote(_GUEST_READ) + ' ' + shlex.quote(path)
        raw = self.vm.run_command(command, timeout=30, cap=28000)
        try:
            data = json.loads(raw.strip())
        except (ValueError, AttributeError) as error:
            raise ValueError('Guest did not return a valid read-only probe') from error
        if not isinstance(data, dict) or not all(key in data for key in
                                                 ('sha256', 'bytes', 'scope', 'observed_text')):
            raise ValueError('Incomplete guest probe result')
        if not self.checkpoint.matches(self.token):
            raise ValueError('Guest checkpoint changed during probe')
        return {'status': 'OBSERVED', 'run_id': self.run_id,
                'checkpoint_name': self.token.get('name'),
                'guest_path': path, 'read_only': True,
                'guest_local_state_only': True, **data}
