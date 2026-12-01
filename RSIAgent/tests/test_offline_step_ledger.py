from pathlib import Path
import json

import pytest

from mam.offline_step_ledger import build_step_ledger, read_indexed_file, search_history


def archive(tmp_path):
    run=tmp_path/'task_generic'/'attempt';run.mkdir(parents=True)
    (run/'transcript.json').write_text(json.dumps({'messages':[{'role':'user',
        'content':'TASK:\nFill the required fields.\n\nYou are at a fresh shell.'}]}))
    step=run/'iter_01';step.mkdir()
    (step/'turn.txt').write_text('PLAN: Enter an amount.\n\n{"program":{}}')
    (step/'program.py').write_text('page.fill("#amount", "1000")\nprint("Everything passed")\n')
    (step/'trace.txt').write_text('Everything passed\n姓名 amount 1000\n')
    (step/'trace_meta.json').write_text(json.dumps({'exit_code':0,'secs':.1,'timed_out':False}))
    (step/'verify2.json').write_text(json.dumps({'verdict':'pass','findings':'All complete.',
        'transcript':[{'role':'assistant','content':'{"program":"read state"}'},
          {'role':'user','content':'PROGRAM OUTPUT (exit 0, 0s):\n{"amount":"1000"}'}]}))
    # These must never be read, even though malformed/tempting files exist.
    (run/'result.json').write_text('SEALED SCORE NOT JSON')
    (run/'grading.json').write_text('SEALED HIDDEN RUBRIC')
    return run


def test_existing_progress_event_format_reused_without_accepting_verifier_as_truth(tmp_path):
    run=archive(tmp_path);data=build_step_ledger(run)
    assert len(data['steps'])==1 and data['event_format_reused'].endswith('ProgressLedger.observe')
    assert list(data['events'])==[f'E{i}' for i in range(1,len(data['events'])+1)]
    claim=next(e for e in data['events'].values() if e['kind']=='verifier_claim')
    assert claim['reported_verdict']=='pass' and not claim['verdict_is_task_truth']
    output=next(e for e in data['events'].values() if e['kind']=='program_output')
    assert output['stdout_can_contain_agent_assertions'] and not output['content_independently_verified']
    assert not data['field_origins_resolved'] and data['model_calls']==0


def test_syntax_hints_locate_input_call_but_do_not_claim_field_was_written(tmp_path):
    data=build_step_ledger(archive(tmp_path))
    action=next(e for e in data['events'].values() if e['kind']=='program')
    hint=action['call_hints'][0]
    assert hint['call']=='page.fill' and hint['literal_arguments']==['#amount','1000']
    assert hint['line']==1 and not hint['executed_call_verified'] and not hint['manual_field_input_verified']
    assert action['execution_status']=='COMPLETED' and not action['successful_task_effect_verified']


def test_scoring_files_are_excluded_before_reading_bytes(tmp_path,monkeypatch):
    run=archive(tmp_path);original=Path.read_bytes
    def guarded(path):
        assert path.name not in {'result.json','grading.json'}
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',guarded)
    data=build_step_ledger(run)
    assert 'result.json' not in data['files'] and 'grading.json' not in data['files']


def test_read_and_search_bind_exact_original_hashes_and_support_chinese_queries(tmp_path):
    data=build_step_ledger(archive(tmp_path))
    result=search_history(data,'姓名')
    assert result['total_hits']==1 and result['hits'][0]['relative_path']=='iter_01/trace.txt'
    text=read_indexed_file(data,'iter_01/trace.txt')['text'];h=result['hits'][0]
    assert text[h['char_start']:h['char_end']]=='姓名'
    assert not result['hit_count_is_not_independent_evidence_count'] is False
    assert read_indexed_file(data,'iter_01/trace.txt')['complete']


def test_changed_record_or_unindexed_file_cannot_be_read_or_searched(tmp_path):
    run=archive(tmp_path);data=build_step_ledger(run)
    with pytest.raises(ValueError):read_indexed_file(data,'grading.json')
    with pytest.raises(ValueError):read_indexed_file(data,'../other')
    (run/'iter_01/trace.txt').write_text('changed')
    with pytest.raises(ValueError,match='hash changed'):read_indexed_file(data,'iter_01/trace.txt')
    with pytest.raises(ValueError,match='hash changed'):search_history(data,'amount')


@pytest.mark.parametrize('metadata,expected',[
    ({'exit_code':0,'timed_out':True},'TIMED_OUT'),
    ({'exit_code':1},'NONZERO_EXIT'),({'exit_code':0,'infra_fail':True},'INFRASTRUCTURE_ERROR'),
    ({},'UNKNOWN')])
def test_execution_state_never_means_task_success(tmp_path,metadata,expected):
    run=archive(tmp_path)
    (run/'iter_01/trace_meta.json').write_text(json.dumps(metadata))
    data=build_step_ledger(run)
    action=next(e for e in data['events'].values() if e['kind']=='program')
    assert action['execution_status']==expected and not action['successful_task_effect_verified']


def test_missing_program_or_trace_is_visible_without_inventing_failure(tmp_path):
    run=archive(tmp_path);(run/'iter_01/trace.txt').unlink()
    data=build_step_ledger(run)
    assert any('without captured trace' in i['error'] for i in data['issues'])
    (run/'iter_01/program.py').unlink();data=build_step_ledger(run)
    assert not any(e['kind']=='program' for e in data['events'].values())


def test_numeric_iteration_order_and_done_only_turns_preserved(tmp_path):
    run=archive(tmp_path)
    for n in (10,2):
        p=run/f'iter_{n:02d}';p.mkdir();(p/'turn.txt').write_text('{"done":{}}')
    data=build_step_ledger(run)
    assert [s['iteration'] for s in data['steps']]==[1,2,10]
    assert data['steps'][1]['event_counts']=={'actor_turn':1}


def test_verifier_tool_output_separate_from_verifier_claim_with_json_pointer(tmp_path):
    data=build_step_ledger(archive(tmp_path))
    output=next(e for e in data['events'].values() if e['kind']=='verifier_tool_output')
    assert output['source_ref']['json_pointer']=='/transcript/1/content'
    assert output['producer_ref']['json_pointer']=='/transcript/0/content'
    assert output['tool_exit_code']==0 and not output['content_independently_verified']


def test_external_symlink_cannot_enter_same_run_catalog(tmp_path):
    run=archive(tmp_path);outside=tmp_path/'private.txt';outside.write_text('outside')
    (run/'iter_01/escape.txt').symlink_to(outside)
    data=build_step_ledger(run)
    assert 'iter_01/escape.txt' not in data['files']
    assert any(i.get('path')=='iter_01/escape.txt' for i in data['issues'])


def test_cli_output_cannot_modify_original_archive(tmp_path):
    from tools.build_offline_step_ledger import run as build
    archive_path=archive(tmp_path)
    with pytest.raises(ValueError,match='outside'):build(archive_path,archive_path/'derived')
