#!/usr/bin/env python3
"""Offline T093 artifact-format experiment using the unchanged official rules.

The official evaluator's file getters are adapted to real local files. Its GUI
save preamble is logged and skipped; no VM, Actor, or MAM is started.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from copy import deepcopy
from contextlib import redirect_stdout
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OSWORLD=ROOT.parent/'OSWorld-V2'
sys.path.insert(0,str(OSWORLD))
from evaluation_examples.task_class.task_093 import Task093
from desktop_env.evaluators import getters

RUN=ROOT/'runtime_runs/t093_remaining_format_offline_20261021'
SOURCE=ROOT/'results/task_093/seed0_t093_restore_091_20261021/assets'
PREVIOUS_TITLE=ROOT/'runtime_runs/t093_title_only_offline_20261021/complete_title.pptx'
PPT='Physics_Force_Motion_Energy_Quiz.pptx'
PDF='Physics_Force_Motion_Energy_Quiz.pdf'
UBZ='Physics_Force_Motion_Energy_Annotated.ubz'
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
    'p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
for prefix,uri in NS.items():ET.register_namespace(prefix,uri)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def local_evaluate(guest_home,label):
    scorer=Task093();calls=[];skipped=[]
    prefix=str(guest_home)
    def command(env,config):
        argv=config['command']
        mapped=[str(v).replace('/home/user',prefix) for v in argv]
        result=subprocess.run(mapped,capture_output=True,text=True,timeout=config.get('timeout',30))
        calls.append({'guest_command':argv,'returncode':result.returncode})
        return result.stdout.replace(prefix,'/home/user')
    class Controller:
        def get_file(self,path):
            relative=Path(path).relative_to('/home/user')
            if '..' in relative.parts:raise ValueError('Getter escaped local guest root')
            return (guest_home/relative).read_bytes()
    cache=RUN/label/'grading_cache';cache.mkdir()
    env=SimpleNamespace(cache_dir=str(cache),controller=Controller(),enable_proxy=False,
        setup_controller=SimpleNamespace(setup=lambda steps,proxy:skipped.extend(steps)))
    log=io.StringIO()
    with patch.object(getters,'get_vm_command_line',command),redirect_stdout(log):
        score=scorer.evaluate(env)
    (RUN/label/'official_grading.log').write_text(log.getvalue())
    write(RUN/label/'getter_calls.json',calls)
    write(RUN/label/'skipped_gui_postconfig.json',skipped)
    return score


def main():
    if RUN.exists():raise FileExistsError(RUN)
    RUN.mkdir()
    originals={name:digest(SOURCE/name) for name in [PPT,PDF,UBZ]}
    grader=OSWORLD/'evaluation_examples/task_class/task_093.py';grader_hash=digest(grader)
    for label in ['baseline','edited']:
        home=RUN/label/'guestfs/home/user'
        (home/'Desktop').mkdir(parents=True);(home/'Documents').mkdir()
        for name in [PPT,PDF,UBZ]:shutil.copy2(SOURCE/name,home/'Desktop'/name)
    baseline_home=RUN/'baseline/guestfs/home/user'
    edited_home=RUN/'edited/guestfs/home/user'
    desktop=edited_home/'Desktop'
    baseline=local_evaluate(baseline_home,'baseline')
    assert baseline==.91
    edits=[]
    with ZipFile(PREVIOUS_TITLE) as source,ZipFile(desktop/PPT,'w') as target:
        for info in source.infolist():
            data=source.read(info.filename)
            if re.fullmatch(r'ppt/slides/slide\d+\.xml',info.filename):
                node=ET.fromstring(data)
                for t in node.findall('.//a:t',NS):
                    old=t.text or ''
                    if old=='Multiple-choice class quiz':
                        t.text='Multiple Choice Class Quiz';edits.append({'slide':info.filename,'before':old,'after':t.text})
                    elif re.match(r'^[ABCD]  ',old):
                        t.text=re.sub(r'^([ABCD])  ',r'\1) ',old)
                        edits.append({'slide':info.filename,'before':old,'after':t.text})
                if info.filename=='ppt/slides/slide1.xml':
                    # Keep the prior full title, fitted on two lines above the
                    # existing topic line rather than overflowing its box.
                    full='Physics Quiz: Multiple Choice Questions on Force, Motion, and Energy'
                    for shape in node.findall('.//p:sp',NS):
                        if full not in [t.text for t in shape.findall('.//a:t',NS)]:continue
                        paragraph=shape.find('.//a:p',NS)
                        run=paragraph.find('a:r',NS)
                        second=deepcopy(run)
                        run.find('a:t',NS).text='Physics Quiz: Multiple Choice Questions'
                        second.find('a:t',NS).text='on Force, Motion, and Energy'
                        position=list(paragraph).index(run)+1
                        paragraph.insert(position,ET.Element('{'+NS['a']+'}br'))
                        paragraph.insert(position+1,second)
                        for props in (shape.findall('.//a:rPr',NS)
                                      +shape.findall('.//a:defRPr',NS)
                                      +shape.findall('.//a:endParaRPr',NS)):
                            props.set('sz','2400')
                        shape.find('p:spPr/a:xfrm/a:ext',NS).set('cy',str(round(.9*914400)))
                data=ET.tostring(node,encoding='utf-8',xml_declaration=True)
            target.writestr(info,data)
    assert sum(x['before'].startswith(tuple('ABCD')) and ') ' in x['after'] for x in edits)==24
    assert len(edits)==25
    (desktop/PDF).unlink()
    export=subprocess.run(['libreoffice','-env:UserInstallation='+str((RUN/'lo_profile').as_uri()),
        '--headless','--convert-to','pdf','--outdir',str(desktop),str(desktop/PPT)],capture_output=True,text=True,timeout=120)
    (RUN/'pdf_export.log').write_text(export.stdout+export.stderr)
    assert export.returncode==0 and (desktop/PDF).exists()
    previews=RUN/'previews';previews.mkdir()
    subprocess.run(['pdftoppm','-scale-to','400','-jpeg',str(desktop/PDF),str(previews/'page')],check=True)
    jpgs=sorted(previews.glob('*.jpg'));assert len(jpgs)==7
    from PIL import Image
    with ZipFile(SOURCE/UBZ) as source,ZipFile(desktop/UBZ,'w') as target:
        original_images={n:source.read(n) for n in source.namelist() if n.startswith('images/')}
        for info in source.infolist():
            data=source.read(info.filename)
            if info.filename.endswith('.pdf'):data=(desktop/PDF).read_bytes()
            match=re.fullmatch(r'page(\d{3})\.thumbnail\.jpg',info.filename)
            if match:
                index=int(match.group(1));page=0 if index==0 else (index+1)//2
                thumb=Image.open(jpgs[page]).convert('RGB')
                if index and index%2==0:
                    overlay=Image.open(io.BytesIO(original_images[f'images/answer_{page}.png'])).convert('RGB')
                    overlay=overlay.resize((round(thumb.width*1720/1893.3),round(thumb.height*580/1065)))
                    thumb.paste(overlay,(round(thumb.width*(946.648-860)/1893.3),round(thumb.height*(532.5-90)/1065)))
                buffer=io.BytesIO();thumb.save(buffer,'JPEG',quality=90);data=buffer.getvalue()
            target.writestr(info,data)
    with ZipFile(desktop/UBZ) as z:
        assert z.testzip() is None
        pdfs=[n for n in z.namelist() if n.endswith('.pdf')]
        assert len(pdfs)==1 and z.read(pdfs[0])==(desktop/PDF).read_bytes()
        for name,data in original_images.items():assert z.read(name)==data
        assert len([n for n in z.namelist() if re.fullmatch(r'page\d{3}\.svg',n)])==13
    scored=local_evaluate(edited_home,'edited')
    scorer=Task093();text=scorer._extract_all_slides_text(str(desktop/PPT),'pptx')
    assert scorer._count_slides(str(desktop/PPT),'pptx')==7
    assert scorer._check_multiple_choice(text)==1
    assert all(digest(SOURCE/name)==sha for name,sha in originals.items())
    assert digest(grader)==grader_hash
    write(RUN/'changes.json',edits)
    result={'task':'task_093','mode':'offline_complete_official_rules_with_local_file_adapter',
        'uses_vm':False,'uses_mam':False,'actor_run':False,'official_live_vm_evaluation_performed':False,
        'grading_logic_modified':False,'gui_save_preamble_skipped':True,
        'baseline_score':baseline,'score':scored,'topic_score':scorer._check_quiz_topic(text),
        'multiple_choice_score':scorer._check_multiple_choice(text),'option_labels_corrected':24,
        'subtitle':'Multiple Choice Class Quiz','full_title_preserved_from_prior_trial':True,
        'pdf_regenerated':True,'ubz_embedded_pdf_updated':True,'ubz_answer_cards_unchanged':True,
        'ubz_native_reopen_verified_this_trial':False,'original_091_baseline_unchanged':True,
        'final_deliverables':str(desktop),'files':{name:{'sha256':digest(desktop/name),'bytes':(desktop/name).stat().st_size} for name in [PPT,PDF,UBZ]},
        'grader_sha256':grader_hash}
    write(RUN/'result.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
