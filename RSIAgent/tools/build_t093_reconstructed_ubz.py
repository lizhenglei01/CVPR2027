#!/usr/bin/env python3
"""Rebuild T093's lost OpenBoard candidate from archived visible sources.

Uses the archived native SVG/RDF template, original answer-card code/content,
and the PDF newly exported from the original preserved PPT in the fresh VM.
The candidate must still be opened and exported by native OpenBoard.
"""
from pathlib import Path
import ast
import hashlib
import io
import json
import re
import subprocess
import uuid
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'results/task_093/seed0_task_093_relay_roundonly_20261010_1737'
ASSETS = ROOT/'results/task_093/seed0_t093_restore_091_20261021/assets'


def main():
    pdf=ASSETS/'Physics_Force_Motion_Energy_Quiz.pdf'
    intermediate=ASSETS/'intermediate';intermediate.mkdir(exist_ok=True)
    document=intermediate/'reconstructed_openboard_document';document.mkdir()
    (document/'objects').mkdir();(document/'images').mkdir()
    cards=intermediate/'answer_cards';cards.mkdir()
    pages=intermediate/'pdf_pages';pages.mkdir()
    archived=(SOURCE/'iter_18/trace.txt').read_text()
    rdf=re.search(r'FILE metadata\.rdf \d+\n(<\?xml.*?</RDF>)',archived,re.S).group(1)
    template=re.search(r'FILE page000\.svg \d+\n(<\?xml.*?</svg>)',archived,re.S).group(1)
    object_path=re.search(r'xlink:href="(objects/[^#]+)#page=1"',template).group(1)
    (document/object_path).write_bytes(pdf.read_bytes())
    rdf=re.sub(r'<dc:title>.*?</dc:title>','<dc:title>Physics Quiz - Answer Reveal</dc:title>',rdf)
    rdf=re.sub(r'<ub:page-count>\d+</ub:page-count>','<ub:page-count>13</ub:page-count>',rdf)
    rdf=rdf.replace('171845d3-207d-4cd0-9025-fe60c12d30cc',str(uuid.uuid4()))
    (document/'metadata.rdf').write_text(rdf)
    syntax=ast.parse((SOURCE/'iter_57/program.py').read_text())
    answer_node=next(n for n in syntax.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='answers' for t in n.targets))
    answers=ast.literal_eval(answer_node.value)
    subprocess.run(['pdftoppm','-scale-to','400','-jpeg',str(pdf),str(pages/'page')],check=True)
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    def wrap(draw,s,f,maxw):
        lines=[];line=''
        for word in s.split():
            test=(line+' '+word).strip()
            if draw.textbbox((0,0),test,font=f)[2]>maxw and line:lines.append(line);line=word
            else:line=test
        if line:lines.append(line)
        return lines
    mapping=[]
    for i,(letter,explanation) in enumerate(answers,1):
        im=Image.new('RGBA',(1720,580),(7,59,89,255));d=ImageDraw.Draw(im)
        d.rounded_rectangle((4,4,1715,575),radius=28,outline=(53,216,195,255),width=8)
        d.text((100,66),f'REVEAL  |  QUESTION {i}',font=ImageFont.truetype(bold,46),fill=(88,234,217))
        d.line((100,142,1620,142),fill=(53,216,195),width=3)
        d.text((100,178),f'CORRECT ANSWER: {letter}',font=ImageFont.truetype(bold,72),fill='white')
        f=ImageFont.truetype(font,48)
        for j,line in enumerate(wrap(d,explanation,f,1500)):d.text((100,285+j*62),line,font=f,fill='white')
        d.text((100,510),'DISCUSS: What clue helped you choose?',font=ImageFont.truetype(font,32),fill=(169,234,230))
        card=cards/f'answer_{i}.png';im.save(card)
        (document/'images'/f'answer_{i}.png').write_bytes(card.read_bytes())
        mapping.append(dict(question=i,answer=letter,explanation=explanation,card_sha256=hashlib.sha256(card.read_bytes()).hexdigest()))
    jpgs=sorted(pages.glob('*.jpg'))
    assert len(jpgs)==7
    for index in range(13):
        source_page=0 if index==0 else (index+1)//2
        svg=template.replace('#page=1',f'#page={source_page+1}')
        svg=re.sub(r'(<svg[^>]*ub:uuid=")[^"]+',lambda m:m.group(1)+str(uuid.uuid4()),svg,count=1)
        thumb=Image.open(jpgs[source_page]).convert('RGB')
        if index and index%2==0:
            image_id=str(uuid.uuid4())
            image=(f'<image xlink:href="images/answer_{source_page}.png" x="0" y="0" width="1720" height="580" '
                   f'transform="matrix(1, 0, 0, 1, -860, -90)" ub:z-value="-2.000000" ub:background="false" '
                   f'ub:uuid="{image_id}" ub:layer="-1000"/>')
            svg=svg.replace('</svg>',image+'\n</svg>')
            overlay=Image.open(cards/f'answer_{source_page}.png').convert('RGB')
            overlay=overlay.resize((round(thumb.width*1720/1893.3),round(thumb.height*580/1065)))
            thumb.paste(overlay,(round(thumb.width*(946.648-860)/1893.3),round(thumb.height*(532.5-90)/1065)))
        (document/f'page{index:03d}.svg').write_text(svg)
        thumb.save(document/f'page{index:03d}.thumbnail.jpg','JPEG',quality=90)
    candidate=intermediate/'Physics_Force_Motion_Energy_reconstructed_candidate.ubz'
    with ZipFile(candidate,'w',compression=ZIP_DEFLATED) as z:
        for p in sorted(document.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(document))
    (intermediate/'answer_mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')
    (intermediate/'reconstruction_provenance.json').write_text(json.dumps(dict(
        original_native_template=str(SOURCE/'iter_18/trace.txt'),
        original_answer_content_and_render_method=str(SOURCE/'iter_57/program.py'),
        regenerated_pdf=str(pdf),original_pptx_preserved=True,
        reconstructed_bytes_not_original_ubz=True,native_import_and_export_still_required=True),indent=2)+'\n')
    print(candidate)


if __name__=='__main__':main()
