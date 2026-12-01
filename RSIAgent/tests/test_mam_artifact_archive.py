"""Recover submitted bytes after failures without running Actor a second time."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from mam.artifact_archive import (ArtifactPreservationError, ArtifactPreservingCheckpoint,
                                  archive_candidate_artifacts)
from mam.candidate_batch import TrialResult, evaluate_ranked_candidates
from mam.trial_execution import sync_candidate_artifact


class FileGuest:
    def __init__(self):
        self.data = b'baseline workbook bytes'
        self.env = SimpleNamespace(controller=SimpleNamespace(get_file=lambda path: self.data))


class DiskCheckpoint:
    def __init__(self, vm):
        self.vm = vm
        self.restores = self.discards = 0

    def capture(self):
        return self.vm.data

    def matches(self, token):
        return self.vm.data == token

    def restore(self, token):
        self.restores += 1
        self.vm.data = token

    def discard(self, token):
        self.discards += 1


def session():
    return {'candidate_artifact_paths': ['/home/user/Desktop/result.xlsx']}


def archived_bytes(root):
    return [path.read_bytes() for path in root.rglob('objects/*/*') if path.is_file()]


@pytest.mark.parametrize('failure', ['sync_false', 'sync_exception', 'scorer_exception', 'interrupt'])
def test_rollback_keeps_actual_submitted_bytes_on_host(tmp_path, failure):
    vm = FileGuest()
    state = session()
    raw_checkpoint = DiskCheckpoint(vm)
    checkpoint = ArtifactPreservingCheckpoint(raw_checkpoint, vm, state, tmp_path)
    candidate = b'finished Actor workbook: new content'
    scoring = Mock(return_value=.8)

    def execute(row):
        vm.data = candidate
        if failure == 'interrupt':
            raise KeyboardInterrupt()
        if failure in ('sync_false', 'sync_exception'):
            def sync(**kwargs):
                if failure == 'sync_exception':
                    raise ConnectionRefusedError('old UNO port')
                return {'ok': False, 'status': 'sync_error'}
            state['candidate_artifact_sync'] = sync
        persistence = sync_candidate_artifact(state, stage=tmp_path / 'trial', vm=vm)
        if not persistence['ok']:
            return TrialResult(.5, False)
        scoring.side_effect = RuntimeError('grading API unavailable')
        return TrialResult(scoring(), True)

    if failure in ('interrupt', 'scorer_exception'):
        with pytest.raises(KeyboardInterrupt if failure == 'interrupt' else RuntimeError):
            evaluate_ranked_candidates([{'id': 'candidate', 'statement': 'test'}],
                                       .5, checkpoint, execute)
    else:
        result = evaluate_ranked_candidates([{'id': 'candidate', 'statement': 'test'}],
                                            .5, checkpoint, execute)
        assert result['final_score'] == .5
        scoring.assert_not_called()
    assert raw_checkpoint.restores == raw_checkpoint.discards == 1
    assert vm.data == b'baseline workbook bytes'
    assert candidate in archived_bytes(tmp_path)
    # Recover the exact candidate without any Actor, attribution, or regeneration.
    vm.data = next(data for data in archived_bytes(tmp_path) if data == candidate)
    assert hashlib.sha256(vm.data).digest() == hashlib.sha256(candidate).digest()
    manifests = [json.loads(p.read_text()) for p in tmp_path.rglob('submitted_artifacts/*.json')]
    assert manifests and all(r['status'] == 'archived' and not r['score_verified'] for r in manifests)


def test_dirty_editor_saved_by_sync_has_both_versions_archived(tmp_path):
    vm = FileGuest()
    state = session()

    def sync(**kwargs):
        vm.data = b'editor finally saved its changes'
        return {'ok': True}

    state['candidate_artifact_sync'] = sync
    result = sync_candidate_artifact(state, stage=tmp_path, vm=vm)
    assert result['ok']
    assert {b'baseline workbook bytes', vm.data} == set(archived_bytes(tmp_path))
    assert [r['phase'] for r in result['artifact_archives']] == [
        'before_persistence_sync', 'after_persistence_sync']


@pytest.mark.parametrize('failure', ['host_disk_full', 'download_failed', 'hash_mismatch'])
def test_backup_failure_preserves_live_vm_and_snapshot(tmp_path, failure):
    vm = FileGuest()
    state = session()
    raw_checkpoint = DiskCheckpoint(vm)
    checkpoint = ArtifactPreservingCheckpoint(raw_checkpoint, vm, state, tmp_path)

    def execute(row):
        vm.data = b'only finished copy'
        if failure == 'download_failed':
            state['candidate_artifact_reader'] = lambda path: None
        elif failure == 'hash_mismatch':
            digest = hashlib.sha256(vm.data).hexdigest()
            target = tmp_path / 'submitted_artifacts' / 'objects' / digest / 'result.xlsx'
            target.parent.mkdir(parents=True)
            target.write_bytes(b'corrupt prior archive')
        return TrialResult(.5, False)

    if failure == 'host_disk_full':
        with patch('mam.artifact_archive._durable_write', side_effect=OSError('No space left')):
            with pytest.raises(ArtifactPreservationError, match='do not restore/discard'):
                evaluate_ranked_candidates([{'id':'one','statement':'test'}], .5, checkpoint, execute)
    else:
        with pytest.raises(ArtifactPreservationError):
            evaluate_ranked_candidates([{'id':'one','statement':'test'}], .5, checkpoint, execute)
    assert vm.data == b'only finished copy'
    assert raw_checkpoint.restores == raw_checkpoint.discards == 0


def test_existing_office_callback_automatically_enables_backup(tmp_path):
    vm = FileGuest()

    class Handoff:
        path = '/home/user/Desktop/result.xlsx'

        def sync(self, **kwargs):
            return {'ok': False}

    owner = Handoff()
    owner.vm = vm
    result = sync_candidate_artifact({'candidate_artifact_sync': owner.sync}, stage=tmp_path)
    assert not result['ok']
    assert vm.data in archived_bytes(tmp_path)
