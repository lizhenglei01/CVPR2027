"""Selected library procedures reach both roles without changing task authority."""
import json
from unittest.mock import patch
import pytest
from config.settings import Config
from core.loop import run_attempt
from core.trace import ArtifactSink
from core.verifier import Findings
from mam.controller import Controller
from mam.smoke import FakeVM, FakeInstaller
from mam.types import MAMConfig

@pytest.mark.parametrize('requirement_notes', [False, True])
def test_native_loop_delivers_only_selected_skill_to_both_roles(tmp_path, requirement_notes):
    root=tmp_path/'library'
    text='Compare suitable phone plans over the same billing period before choosing.'
    for name,body in [('phone',text),('unrelated','Format spreadsheet cells and chart axes.')]:
        p=root/name;p.mkdir(parents=True)
        (p/'SKILL.md').write_text('---\nname: '+name+'\ndescription: phone plan comparison\n---\n'+body)
    cfg=Config(model='scripted',max_iters=5,independent_verify=True,
        verifier_requirement_evidence=requirement_notes,history_keep_pairs=0,
        split_done_gate=False,done_witness_gates=False,strict_one_action=False,wall_clock_secs=3600)
    vm=FakeVM();c=Controller('Compare phone plans',vm,cfg,tmp_path/'mam',
        MAMConfig(seed_library_enabled=True,seed_roots=[str(root)]))
    calls=[]
    class Review:
        def json(self,system,data,role):
            assert role=='mam_seed_review'
            calls.append(data)
            chosen=next(x for x in data['candidates'] if x['name']=='phone')
            assert text in chosen['text']
            return dict(accepted=True,candidate_path=chosen['path'],reason='Suitable procedure',missing_prerequisites=[])
    c.model=Review();c.installer=FakeInstaller(vm,c.store)
    replies=iter([json.dumps({'program':{'lang':'bash','code':'save-title'}}),
        json.dumps({'done':{'checks':[{'desc':'Saved','probe':'test -e /tmp/title && echo PASS'}]}})])
    actor_requests=[];verifier_contexts=[]
    def actor(_model,_system,user,**kwargs):
        actor_requests.append(user);return next(replies)
    def verifier(*args,**kwargs):
        verifier_contexts.append(kwargs['context']);return 'pass',Findings('Independent result')
    with patch('core.loop.chat',side_effect=actor),patch('core.loop.verify_independent',side_effect=verifier):
        result,_=run_attempt(c.instruction,vm,cfg,ArtifactSink(str(tmp_path/'trace')),event_handler=c)
    assert result.status=='done' and len(calls)==1
    for context in [actor_requests[0],verifier_contexts[0]]:
        assert text in context
        assert 'Format spreadsheet cells' not in context
    assert c.budget.diagnoses==0 and c.budget.candidates_generated==0
    assert c.pending is None
