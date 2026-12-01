from hashlib import sha256
import pytest
from mam.step_history_batch import build_batches,validate_result


def test_round_robin_ten_batches_use_complete_step_action_output(tmp_path):
    ledger={'run_path':str(tmp_path),'run_id':'run','steps':[],'files':{}}
    for i in range(1,34):
        folder=tmp_path/f'iter_{i:02d}';folder.mkdir();paths=[]
        for name,text in [('program.py','attempt()'),('trace.txt','first\n'+'x'*10000+'\nMIDDLE_VALUE\n'+'z'*10000+'\nlast')]:
            p=folder/name;p.write_text(text);rel=p.relative_to(tmp_path).as_posix();paths.append(rel)
            ledger['files'][rel]={'sha256':sha256(p.read_bytes()).hexdigest()}
        ledger['steps'].append({'iteration':i,'record_paths':paths})
    batches=build_batches(ledger)
    assert [len(b['steps']) for b in batches]==[4]*3+[3]*7
    assert sorted(s['iteration'] for b in batches for s in b['steps'])==list(range(1,34))
    assert all('MIDDLE_VALUE' in s['sources'][1]['text'] for b in batches for s in b['steps'])
    assert batches[0]['steps'][1]['iteration']==11


def test_bound_evidence_has_true_original_line_and_no_first_hit_guess():
    batch={'steps':[{'iteration':1,'sources':[{'path':'iter_01/trace.txt','sha256':'digest',
        'text':'same\nMIDDLE_VALUE\nsame'}]}]}
    raw={'steps':[{'iteration':1,'sentence':'读取记录得到值。','evidence':[
        {'path':'iter_01/trace.txt','quote':'MIDDLE_VALUE'},
        {'path':'iter_01/trace.txt','quote':'same'}]}]}
    rows,errors=validate_result(batch,raw)
    assert rows[0]['evidence'][0]['line']==2 and len(errors)==1
    assert validate_result(batch,{})[0][0]['status']=='SUMMARY_MISSING'
    with pytest.raises(ValueError):validate_result(batch,{'steps':raw['steps']*2})


def test_valid_longer_quote_can_be_used_without_claiming_bad_short_quote_valid():
    batch={'steps':[{'iteration':1,'sources':[{'path':'trace','sha256':'digest',
        'text':'Observed value Alpha, under rule Z.'}]}]}
    raw={'steps':[{'iteration':1,'sentence':'查到Alpha。','evidence':[{'path':'trace',
        'quote':'AlphA','exact_context':'Observed value Alpha, under rule Z.'}]}]}
    rows,errors=validate_result(batch,raw)
    assert not errors
    ref=rows[0]['evidence'][0]
    assert ref['quote']=='Observed value Alpha, under rule Z.'
    assert ref['unbound_short_quote']=='AlphA' and ref['short_quote_validated'] is False


def test_full_step_mode_includes_user_replies_verifier_transcripts_and_shell(tmp_path):
    folder=tmp_path/'iter_01';folder.mkdir();paths=[];files={}
    for name,text in [('program.sh','read_state'),('trace.txt','actual output'),
                      ('ask.json','{"answer":"archived reply"}'),
                      ('verify2.json','{"transcript":["direct observation"]}')]:
        p=folder/name;p.write_text(text);rel='iter_01/'+name;paths.append(rel)
        files[rel]={'sha256':sha256(p.read_bytes()).hexdigest()}
    ledger={'run_path':str(tmp_path),'run_id':'run','files':files,
            'steps':[{'iteration':1,'record_paths':paths}]}
    batches=build_batches(ledger,10,include_all_step_records=True)
    sources=batches[0]['steps'][0]['sources']
    assert {s['path'] for s in sources}==set(paths)
    assert next(s for s in sources if s['path'].endswith('ask.json'))['kind']=='ARCHIVED_USER_QUESTION_AND_RESPONSE'
    assert next(s for s in sources if s['path'].endswith('verify2.json'))['read_complete']
