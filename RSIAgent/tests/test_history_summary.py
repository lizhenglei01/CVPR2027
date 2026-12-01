from copy import deepcopy
from hashlib import sha256
import pytest
from mam.history_summary import chunks,make_jobs,assemble,summary_view,validate_chunk
from mam.history_guided_field_scoring import _full_spans


def setup_source():
    text='first\n'+'x'*700+'\ncritical middle value 123\n'+'z'*700+'\nlast'
    return {'s':{'kind':'tool_observation','observed_text':text}}


def replies(jobs):
    return {j['batch_id']:{'raw':{'summary':'中文摘要','notes':[{
        'kind':'OBSERVATION','description':'原文片段','quote':j['text']}],'limitations':[]}} for j in jobs}


def test_no_middle_or_tail_omission_and_full_original_coverage():
    sources=setup_source();jobs=make_jobs(sources,256)
    assert ''.join(j['text'] for j in jobs)==sources['s']['observed_text']
    result=assemble(sources,jobs,replies(jobs),'run')
    assert result['successfully_summarized_chars']==result['total_chars']
    assert result['summary_calls_complete'] and not result['semantic_coverage_guaranteed']
    assert 'critical middle value 123' in ''.join(c['text'] for c in _full_spans(sources['s']['observed_text'],256))


def test_failed_chunk_is_incomplete_not_absence_of_evidence():
    sources=setup_source();jobs=make_jobs(sources,256);raw=replies(jobs)
    raw[jobs[1]['batch_id']]={'error':'Model unavailable'}
    result=assemble(sources,jobs,raw,'run')
    assert not result['summary_calls_complete']
    with pytest.raises(ValueError,match='incomplete'):summary_view(result['sources']['s'],sources['s'])


def test_summary_quote_must_match_raw_and_changed_source_rejected():
    sources=setup_source();jobs=make_jobs(sources,256);raw=replies(jobs)
    raw[jobs[0]['batch_id']]['raw']['notes'][0]['quote']='fabricated'
    result=assemble(sources,jobs,raw,'run');record=result['sources']['s']
    assert record['citation_errors']==1
    assert not any(n['source_ref']['quote']=='fabricated' for n in record['notes'])
    changed=dict(sources['s'],observed_text='changed')
    with pytest.raises(ValueError,match='changed'):summary_view(record,changed)


def test_missing_middle_chunk_rejected_even_if_other_calls_succeeded():
    sources=setup_source();jobs=make_jobs(sources,256);raw=replies(jobs)
    jobs.pop(1)
    with pytest.raises(ValueError,match='Noncontiguous'):assemble(sources,jobs,raw,'run')


def test_summary_views_keep_only_verified_quotes_as_visible_evidence():
    from mam.parallel_field_review import _visible
    sources=setup_source();jobs=make_jobs(sources,256)
    raw=replies(jobs)
    for j in jobs:raw[j['batch_id']]['raw']['notes']=[]
    raw[jobs[0]['batch_id']]['raw']['notes']=[{'kind':'OBSERVATION','description':'首行','quote':'first'}]
    result=assemble(sources,jobs,raw,'run')
    view=summary_view(result['sources']['s'],sources['s'])
    ref=result['sources']['s']['notes'][0]['source_ref']
    assert _visible(ref,{'sources':[view]})
    assert not _visible({'source_id':'s','start':0,'end':len(sources['s']['observed_text']),
        'quote':sources['s']['observed_text']},{'sources':[view]})
    assert not view['read_complete'] and view['source_fully_submitted_to_summarizer']


def test_raw_packet_no_long_asset_or_middle_omission(tmp_path):
    from test_history_guided_field_scoring import fixture
    from mam.history_guided_field_scoring import prepare_history_packet
    b,f,p,g,raw,run,scope,ledger=fixture(tmp_path)
    # Keep the existing source's structured observation consistent, and make it long.
    source=b['sources']['record'];source['observed_text']='[record] '+'a'*15000+' MIDDLE_DATE '+'b'*15000
    source['elements']=[{'location':'record','text':source['observed_text'][9:]}]
    source['content_sha256']=sha256(source['observed_text'].encode()).hexdigest()
    # source_catalog hashes observation independently, no semantic grading here.
    prepared,frozen,packet=prepare_history_packet(b,scope,ledger)
    assert 'MIDDLE_DATE' in next(s for s in packet['sources'] if s['source_id']=='record')['observed_text']


def test_full_history_mode_labels_later_corroboration_separately(tmp_path):
    from test_history_guided_field_scoring import fixture
    from mam.history_guided_field_scoring import prepare_history_packet
    b,f,p,g,raw,run,scope,ledger=fixture(tmp_path)
    _,_,packet=prepare_history_packet(b,scope,ledger,include_later_history=True)
    assert {r['iteration'] for r in packet['historical_records']}=={1,2}
    assert all(r['after_last_selected_write'] for r in packet['historical_records'] if r['iteration']==2)
    assert packet['last_selected_write_iteration']==1


def test_input_manifest_metadata_not_misrepresented_as_document_content():
    j=make_jobs({'s':{'kind':'tool_observation','path':'iter_01/trace.txt','observed_text':'actual output'}},256)[0]
    raw={'summary':'摘要','notes':[{'kind':'METADATA','description':'原文件位置',
        'quote':'iter_01/trace.txt'}],'limitations':[]}
    r=validate_chunk(j,raw)
    assert not r['citation_errors'] and not r['notes']
    assert r['metadata_notes'][0]['usable_as_content_evidence'] is False
    raw['notes'][0]['kind']='OBSERVATION'
    assert validate_chunk(j,raw)['citation_errors']
