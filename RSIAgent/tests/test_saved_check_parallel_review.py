from copy import deepcopy
from hashlib import sha256

from mam.parallel_field_review import aggregate
from tools.review_saved_checks_parallel import prepare, resolve_reads, validate_responses


def fixture(count=41):
    def src(sid, text, kind, scope='original'):
        return dict(source_id=sid, observed_text=text, kind=kind, scope=scope,
                    run_id='run', content_sha256=sha256(text.encode()).hexdigest(),
                    path=sid, elements=[])
    bundle = dict(task_id='task', run_id='run', sources={
        'task_instruction': src('task_instruction', 'Keep the required function.', 'task_instruction'),
        'reference': src('reference', 'Reference provides the required function.', 'initial_asset'),
        'final': src('final', 'Final lacks the function.', 'final_artifact'),
        'history': src('history', 'The original function was observed.', 'tool_observation', 'same_run_original_record'),
        'claim': src('claim', 'The required function is correct.', 'actor_statement', 'same_run_original_record')})
    tree = dict(run_id='run', groups=[dict(id='g', label='目标', operation='EDIT', subgroups=[
        dict(id='s', label='功能', items=[dict(id='i'+str(i), label='功能是否应当保留',
          expected_condition='保留功能') for i in range(count)])])])
    context = dict(run_id='run', materials=[dict(source_id='reference', name='参照')],
                   history_steps=[dict(iteration=1, sentence='只用于导航', status='OK', evidence=[
                       dict(source_id='history', quote='original', start=4, end=12)])])
    scope, graph, jobs = prepare(tree, bundle, context)
    return bundle, scope, graph, jobs


def response(job, sid, quote):
    return dict(raw=dict(axis='CHECK_REQUIREDNESS', evidence=[dict(id='e', source_ref=dict(
        source_id=sid, quote=quote))], results=[dict(id=f['id'], units=[dict(
          direction='SUPPORT', strength=1, evidence_ids=['e'], missing_conditions=[])],
          missing_conditions=[], reason='来源支持此要求。') for f in job['assigned_fields']]))


def test_balanced_all_checks_and_full_assets_without_old_verdicts():
    b, s, g, jobs = fixture()
    assert [len(j['assigned_fields']) for j in jobs] == [5]+[4]*9
    assert len({j['material_fingerprint'] for j in jobs}) == 1
    assert len({f['id'] for j in jobs for f in j['assigned_fields']}) == 41
    assert jobs[0]['materials']['comparison_only'][0]['source_id'] == 'final'
    assert all(x['source_id'] != 'final' for x in jobs[0]['materials']['sources'])
    assert jobs[0]['materials']['historical_records'][0]['excerpts'][0]['quote'] == 'original'


def test_final_is_blocked_without_deleting_the_joint_premise():
    b, s, g, jobs = fixture(1)
    raw = response(jobs[0], 'final', b['sources']['final']['observed_text'])
    norm, audit = validate_responses(b, jobs, {'batch_01': raw})
    assert audit and norm['batch_01']['raw']['results'][0]['units'][0]['evidence_ids'] == ['e']
    r = aggregate(s, b, g, jobs, norm)
    assert r['field_results'][0]['state'] == 'UNKNOWN'
    assert r['field_results'][0]['own_support'] == 0


def test_unread_raw_history_cannot_be_cited_but_registered_full_read_can():
    b, s, g, jobs = fixture(1)
    raw = response(jobs[0], 'history', b['sources']['history']['observed_text'])
    norm, _ = validate_responses(b, jobs, {'batch_01': raw})
    assert aggregate(s, b, g, jobs, norm)['field_results'][0]['state'] == 'UNKNOWN'
    jobs[0]['materials']['sources'].append(deepcopy(b['sources']['history']))
    assert aggregate(s, b, g, jobs, norm)['field_results'][0]['state'] == 'EVIDENCE_SUFFICIENT'


def test_model_request_cannot_open_arbitrary_files_or_repeat_reads():
    b, s, g, jobs = fixture(1)
    history = {'history': b['sources']['history']}
    read, errors = resolve_reads([dict(source_id='/etc/passwd', reason='读一下'),
        dict(source_id='history', reason='核实原始观察'),
        dict(source_id='history', reason='重复')], history, set(), 3)
    assert [r['source_id'] for r in read] == ['history']
    assert len(errors) == 2
    assert read[0]['observed_text'] == history['history']['observed_text']


def test_agent_claim_is_not_confirmed_and_omitted_checks_stay_unknown():
    b, s, g, jobs = fixture(2)
    jobs[0]['materials']['sources'].append(deepcopy(b['sources']['claim']))
    replies = {jobs[0]['batch_id']: response(jobs[0], 'claim', b['sources']['claim']['observed_text'])}
    norm, _ = validate_responses(b, jobs, replies)
    r = aggregate(s, b, g, jobs, norm)
    assert len(r['field_results']) == 2
    assert all(f['state'] == 'UNKNOWN' for f in r['field_results'])
    assert r['coverage_metrics']['omitted'] == 1
