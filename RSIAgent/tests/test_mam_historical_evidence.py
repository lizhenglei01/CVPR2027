import json

from mam.historical_evidence import stage_historical_actor_observations


def test_stages_only_original_actor_observations(tmp_path):
    run = tmp_path / 'original'
    iteration = run / 'iter_03'
    iteration.mkdir(parents=True)
    (run / 'transcript.json').write_text('{}')
    (iteration / 'trace.txt').write_text('Candidate location: x=12, y=34')
    (iteration / 'program.py').write_text('print(1)')
    (iteration / 'turn.txt').write_text('Inspect candidate')
    (iteration / 'look.json').write_text('{}')
    (iteration / 'grading.json').write_text('{"score": 1}')
    verifier = run / 'verifier_agent' / 'iter_04'
    verifier.mkdir(parents=True)
    (verifier / 'trace.txt').write_text('hidden reference')
    (run / 'iter_04').symlink_to(verifier)

    destination = tmp_path / 'handoff'
    manifest = stage_historical_actor_observations(run, destination)
    assert len(manifest['records']) == 4
    assert (destination / 'iter_03' / 'trace.txt').read_text().endswith('y=34')
    assert not (destination / 'iter_03' / 'grading.json').exists()
    assert not (destination / 'iter_04').exists()
    assert json.loads((destination / 'manifest.json').read_text())['grading_or_verifier_files_staged'] is False
