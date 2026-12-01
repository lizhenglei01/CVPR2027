"""Named pre-extracted assets + step navigation, followed by targeted text reads.

No expected answers, previous scores or case-specific selection rules. Models
choose source IDs/step numbers; program only exposes those registered texts.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from mam.offline_step_ledger import _payload
from mam.object_evidence_scoring import source_catalog,fingerprint

SELECT_PROMPT='''为本批已分配检查项选择需要读取的证据，不打分、不判断填写正确。
输入包括原题、当前填写值、最终成品、资产文件目录、逐步历史导航。目录的名称
和摘要只是导航，不是事实证明。依据检查问题自主选择可能提供规则、原始事实、
历史直接观察的最小充分材料集合。不能只选最终成品来证明它自身正确。
历史动作代码只是尝试，输出才记录执行结果；后续材料可以佐证正确性，但不能
证明Actor当时已掌握它。如需要恢复当时填写依据，选择对应读材料或观察步骤。
不要因导航摘要没写某事实就认定原文没有。可选择多个早期源码/页面读取步骤，
但不要无理由选择所有历史。文件已预提取文字，不用重新转换PDF/Word。
返回 {asset_ids:[目录中的asset_id],history_iterations:[int],reason:string}。
不要提出新检查项、给分、引入外部资料或修改文件。
'''

SCORING_NOTE='''本轮材料来自命名资产文字库、同次历史原文和最终成品。
history_navigation里的模型摘要只作定位，不是可引用的原始证据。只引用sources
中实际提供的全文。IMAGE_TRANSCRIPTION类文字未经独立核验，不能单独关闭
关键事实证明。不要把Actor/Verifier的陈述或当前保存值当作正确性的独立证据。
引用尽量选逐字且唯一的原文；重复文字应提供足够长的exact_context，或具体
JSON字段路径。不得自行计算源码中没执行的结果再称为直接观察。
'''


def source(sid,text,kind,run_id,path,root_digest,**extra):
    return {'source_id':sid,'id':sid,'run_id':run_id,'kind':kind,
        'origin':'TASK_ASSET' if kind in {'initial_asset','model_image_transcription'} else
                 'CONTAINER_OBSERVATION' if kind in {'tool_observation','final_artifact'} else 'OTHER',
        'observed_text':text,'content_sha256':sha256(text.encode()).hexdigest(),
        'artifact_sha256':root_digest,'origin_root_sha256':root_digest,
        'path':path,'elements':[{'location':'entire_file','text':text}],**extra}


def prepare(scope,base_bundle,ledger,library_dir,step_rows):
    index_path=Path(library_dir)/'资产索引.json';index=json.loads(index_path.read_text())
    run_id=scope['run_id']
    if {run_id,base_bundle['run_id'],ledger['run_id'],index['run_id']}!={run_id}:
        raise ValueError('Cross-run evidence')
    source_catalog(base_bundle);bundle=deepcopy(base_bundle);catalog=[]
    for asset in index['assets']:
        path=(Path(library_dir)/asset['text_file']).resolve(strict=True)
        if path.parent!=Path(library_dir).resolve():raise ValueError('Asset text outside library')
        payload=path.read_bytes()
        if sha256(payload).hexdigest()!=asset['text_sha256']:raise ValueError('Changed library text')
        text=payload.decode('utf-8');sid='library_'+asset['asset_id']
        kind='model_image_transcription' if asset['status']=='MODEL_IMAGE_TRANSCRIPTION_UNVERIFIED' else 'initial_asset'
        bundle['sources'][sid]=source(sid,text,kind,run_id,str(path),asset['sha256'],
            original_path=asset['original_path'],extraction=asset['extraction'],
            library_metadata_path=str(path.with_suffix('.meta.json')))
        catalog.append({'asset_id':asset['asset_id'],'source_id':sid,'name':asset['display_name'],
            'original_filename':asset['original_filename'],'keywords':asset['keywords'],
            'chars':len(text),'status':asset['status'],'extraction_scope':asset['extraction'].get('scope')})
    root=Path(ledger['run_path']).resolve(strict=True);history={}
    for step in ledger['steps']:
        ids=[]
        for rel in step['record_paths']:
            name=Path(rel).name
            if name not in {'program.py','trace.txt','turn.txt','checks.json'}:continue
            # Avoid duplicate turn/code payloads except in steps with no program.
            if name=='turn.txt' and any(Path(p).name=='program.py' for p in step['record_paths']):continue
            data=_payload(root,rel)
            if sha256(data).hexdigest()!=ledger['files'][rel]['sha256']:raise ValueError('Changed archive')
            sid='history_'+fingerprint([run_id,rel])[:16]
            kind={'program.py':'actor_program','trace.txt':'tool_observation',
                  'turn.txt':'actor_statement','checks.json':'verifier_statement'}[name]
            bundle['sources'][sid]=source(sid,data.decode('utf-8','replace'),kind,run_id,str(root/rel),
                ledger['files'][rel]['sha256'],iteration=step['iteration'])
            ids.append(sid)
        history[step['iteration']]=ids
    sentences={r['iteration']:r for r in step_rows}
    if set(sentences)!={s['iteration'] for s in ledger['steps']}:raise ValueError('Step navigation incomplete')
    navigation=[{'iteration':i,'sentence':sentences[i]['sentence'],
        'evidence_positions':sentences[i]['evidence'],
        'full_record_chars':sum(len(bundle['sources'][sid]['observed_text']) for sid in ids),
        'summary_is_navigation_not_evidence':True} for i,ids in history.items()]
    finals=[{'source_id':sid,'kind':s['kind'],'path':s.get('path'),'observed_text':s['observed_text'],'read_complete':True}
            for sid,s in bundle['sources'].items() if s['kind']=='final_artifact' or sid=='task_instruction']
    fields=[]
    for f in scope['fields']:
        fields.append({k:f[k] for k in ('id','target_node_id','control_id','judgment_group','latest_attempted_value')} |
            {'writes':[{'iteration':w['iteration'],'line':w['program_line'],
                'attempted_value':w['attempted_value'],'source_ref':w['source_ref']} for w in f['writes']],
             'static_assignment_is_intent_only':True})
    packet={'task_id':base_bundle['task_id'],'run_id':run_id,'fields':fields,
        'sources':finals,'asset_catalog':catalog,'history_navigation':navigation,
        'limitations':['Model summaries and names are navigation, not independent evidence.',
            'PDF/Word text extraction scopes and unverified image transcription remain explicit.']}
    source_catalog(bundle)
    return bundle,packet,history


def select_materials(selection_packet,selection,bundle,history):
    catalog={a['asset_id']:a for a in selection_packet['materials']['asset_catalog']}
    aids=selection.get('asset_ids');iterations=selection.get('history_iterations')
    if (not isinstance(aids,list) or any(not isinstance(a,str) or a not in catalog for a in aids)
            or len(set(aids))!=len(aids)):raise ValueError('Invalid asset selection')
    if (not isinstance(iterations,list) or any(type(i) is not int or i not in history for i in iterations)
            or len(set(iterations))!=len(iterations)):raise ValueError('Invalid history selection')
    ids=[catalog[a]['source_id'] for a in aids]+[sid for i in iterations for sid in history[i]]
    material=deepcopy(selection_packet['materials']);material['selected_sources']={'asset_ids':aids,'history_iterations':iterations}
    for sid in ids:
        s=bundle['sources'][sid]
        material['sources'].append({'source_id':sid,'kind':s['kind'],'path':s['path'],
            'iteration':s.get('iteration'),'observed_text':s['observed_text'],'read_complete':True,
            'unverified_image_transcription':s['kind']=='model_image_transcription'})
    return {**selection_packet,'materials':material,'material_fingerprint':fingerprint(material)}
