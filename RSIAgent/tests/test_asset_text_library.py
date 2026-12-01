from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
import pytest
from mam.asset_text_library import expand_assets,extract_text,save_asset,positions


def test_assets_are_full_named_separate_files_not_rewritten_by_model(tmp_path):
    original=tmp_path/'record.json';text=json.dumps({'value':'x'*14000+'MIDDLE'+'y'*14000})
    original.write_text(text)
    records=expand_assets([original],tmp_path/'cache');record=records[0]
    extraction=extract_text(record,{'sources':{}})
    out=tmp_path/'out';out.mkdir()
    meta=save_asset(out,record,extraction,{'display_name':'交易原始记录','keywords':['value'],
        'name_basis_quote':'MIDDLE','image_transcription':'model tried to rewrite'},set())
    assert (out/meta['text_file']).read_text()==text and not meta['text_truncated']
    assert meta['positions'][0]['start']==0
    assert original.read_text()==text


def test_zip_members_keep_parent_hash_and_refuse_path_escape(tmp_path):
    p=tmp_path/'original.zip'
    with ZipFile(p,'w') as z:z.writestr('folder/doc.txt','complete original')
    r=expand_assets([p],tmp_path/'cache')[0]
    assert r['archive_member']=='folder/doc.txt' and r['archive_sha256']==sha256(p.read_bytes()).hexdigest()
    with ZipFile(p,'w') as z:z.writestr('../escape.txt','bad')
    with pytest.raises(ValueError,match='Unsafe'):expand_assets([p],tmp_path/'other')


def test_cached_full_text_reused_only_when_hash_matches(tmp_path):
    p=tmp_path/'input.pdf';p.write_bytes(b'pdf original bytes')
    record=expand_assets([p],tmp_path/'cache')[0]
    text='[page1] value 100'
    bundle={'sources':{'s':{'kind':'initial_asset','artifact_sha256':record['sha256'],
        'observed_text':text,'content_sha256':sha256(text.encode()).hexdigest(),'read_complete':True,
        'elements':[{'location':'page1','text':'value 100'}]}}}
    extraction=extract_text(record,bundle)
    assert extraction['prior_source_id']=='s' and extraction['observed_text']==text
    bundle['sources']['s']['observed_text']='changed'
    with pytest.raises(ValueError,match='changed'):extract_text(record,bundle)


def test_image_ocr_is_never_labeled_independently_verified(tmp_path):
    p=tmp_path/'boarding.png';p.write_bytes(b'fake image fixture')
    record=expand_assets([p],tmp_path/'cache')[0];extraction=extract_text(record,{'sources':{}})
    out=tmp_path/'out';out.mkdir();used=set()
    raw={'display_name':'登机牌','image_transcription':'Flight ABC\n[无法辨认]',
         'uncertain_regions':['seat'],'name_basis_quote':'Flight ABC'}
    meta=save_asset(out,record,extraction,raw,used)
    assert meta['status']=='MODEL_IMAGE_TRANSCRIPTION_UNVERIFIED'
    assert meta['image_transcription_independently_verified'] is False
    second=save_asset(out,dict(record,asset_id='other'),extraction,raw,used)
    assert second['text_file']!=meta['text_file']
