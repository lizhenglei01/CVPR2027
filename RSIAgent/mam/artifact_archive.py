"""Keep guest deliverables on the host before sync, grading, or VM rollback.

These are recovery copies, not successful submissions or evidence of a score.
Only host-configured artifact paths are read; attribution cannot select paths.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from uuid import uuid4


class ArtifactPreservationError(RuntimeError):
    """Keep the live VM and its checkpoint: its artifact could not be archived."""


def artifact_paths(session):
    paths = session.get('candidate_artifact_paths')
    if paths is None:
        # Backward compatibility for harnesses already using the Office bridge.
        owner = getattr(session.get('candidate_artifact_sync'), '__self__', None)
        path = getattr(owner, 'path', None)
        paths = [path] if path else []
    if not isinstance(paths, (list, tuple)) or any(
            not isinstance(p, str) or not PurePosixPath(p).is_absolute()
            or '..' in PurePosixPath(p).parts for p in paths):
        raise ArtifactPreservationError('Artifact paths must be host-configured absolute guest paths')
    return list(dict.fromkeys(paths))


def _durable_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def archive_candidate_artifacts(vm, session, *, stage, phase, candidate=None):
    paths = artifact_paths(session)
    if not paths:
        return {'configured': False, 'status': 'no_host_artifact_paths'}
    root = Path(stage).resolve() / 'submitted_artifacts'
    record = {'configured': True, 'phase': phase, 'id': uuid4().hex,
              'candidate_id': (candidate or {}).get('id'), 'files': [],
              'score_verified': False, 'status': 'archiving'}
    manifest = root / (record['id'] + '.json')
    try:
        getter = session.get('candidate_artifact_reader')
        if getter is None:
            getter = vm.env.controller.get_file
        for guest_path in paths:
            data = getter(guest_path)
            if not isinstance(data, bytes):
                raise TypeError('Artifact download did not return bytes: ' + guest_path)
            digest = hashlib.sha256(data).hexdigest()
            # Content addressing retains all versions without repeated large copies.
            target = root / 'objects' / digest / PurePosixPath(guest_path).name
            if not target.exists():
                _durable_write(target, data)
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise RuntimeError('Host artifact readback hash mismatch: ' + guest_path)
            record['files'].append({'guest_path': guest_path, 'host_path': str(target),
                                    'sha256': digest, 'size': len(data)})
        record['status'] = 'archived'
        _durable_write(manifest, (json.dumps(record, ensure_ascii=False, indent=2) + '\n').encode())
    except Exception as error:
        raise ArtifactPreservationError(
            'Host artifact backup failed; do not restore/discard the live VM or checkpoint: '
            + str(error)) from error
    return {**record, 'manifest': str(manifest)}


class ArtifactPreservingCheckpoint:
    """Every restore (including exception cleanup) first saves the current files."""

    def __init__(self, checkpoint, vm, session, root):
        self.checkpoint, self.vm, self.session = checkpoint, vm, session
        self.root = Path(root)
        self.scope = getattr(checkpoint, 'scope', 'caller_defined_task_state')

    def capture(self):
        return self.checkpoint.capture()

    def matches(self, token):
        return self.checkpoint.matches(token)

    def discard(self, token):
        return self.checkpoint.discard(token)

    def restore(self, token):
        archive_candidate_artifacts(self.vm, self.session, stage=self.root,
                                    phase='before_checkpoint_restore')
        return self.checkpoint.restore(token)
