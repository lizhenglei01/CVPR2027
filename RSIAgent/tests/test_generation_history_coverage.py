from hashlib import sha256
import pytest

import tools.run_check_generation_only as pipeline


def fixture(tmp_path):
    run=tmp_path/'run';run.mkdir();ledger={'run_path':str(run),'run_id':'run','files':{},'steps':[]}
    history=[]
    for i in [1,2]:
        folder=run/f'iter_{i:02d}';folder.mkdir();f=folder/'trace.txt';f.write_text('Unique direct observation '+str(i))
        rel=f.relative_to(run).as_posix();ledger['files'][rel]={'sha256':sha256(f.read_bytes()).hexdigest()}
        ledger['steps'].append({'iteration':i,'record_paths':[rel]})
        history.append({'iteration':i,'sentence':'Existing valid summary' if i==1 else '',
            'status':'SUMMARY_WITH_BOUND_LOCATIONS' if i==1 else 'SUMMARY_MISSING',
            'evidence':[{'path':rel,'line':1,'quote':f.read_text()}] if i==1 else []})
    out=tmp_path/'summary';out.mkdir();return ledger,history,out


def test_only_missing_steps_are_retried_and_valid_summaries_remain_unchanged(tmp_path,monkeypatch):
    ledger,history,out=fixture(tmp_path);seen=[]
    def execute(jobs,limit):
        result={}
        for j in jobs:
            p=j['packet'];seen.extend(s['iteration'] for s in p['steps'])
            assert 'Existing valid summary' not in str(p)
            result[p['batch_id']]={'raw':{'steps':[{'iteration':s['iteration'],'sentence':'读取直接记录得到结果。',
                'evidence':[{'path':s['sources'][0]['path'],'quote':s['sources'][0]['text']}]} for s in p['steps']]}}
        return result
    monkeypatch.setattr(pipeline,'execute',execute)
    rows=pipeline.ensure_complete_history(ledger,history,out)
    assert seen==[2] and rows[0]==history[0]
    assert len(rows)==2 and all(r['evidence'] for r in rows)


def test_exhausted_recovery_blocks_check_generation_instead_of_accepting_missing_step(tmp_path,monkeypatch):
    ledger,history,out=fixture(tmp_path);calls=[]
    def fail(jobs,limit):
        calls.append(1);return {j['packet']['batch_id']:{'error':'invalid JSON'} for j in jobs}
    monkeypatch.setattr(pipeline,'execute',fail)
    with pytest.raises(RuntimeError,match='missing history summaries'):
        pipeline.ensure_complete_history(ledger,history,out)
    assert len(calls)==2
