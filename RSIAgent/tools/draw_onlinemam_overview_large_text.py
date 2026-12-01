"""Non-destructive Figure 1 variant: 1.3x fonts and icon geometry, same width.

The canvas grows vertically so the enlargement survives insertion at a fixed
paper-column width. The previous overview and combined PDF are never replaced.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json

import fitz
from pypdf import PdfWriter

from draw_onlinemam_method_figures import OUT, ROOT, export
from onlinemam_hats_style import HATSSVG, BLUE, GREEN, PEACH, PURPLE
from redraw_onlinemam_overview_visual import (
    panel, sheet, monitor, lens, checklist, cursor, tag,
    PINK, ROSE, CREAM, AMBER, TEAL, NAVY, VIOLET, MUTED,
)

RATIO=1.3
STEM='OnlineMAM_Figure1_Overview_LargeText_1p3x'
COMBINED='OnlineMAM_Overview_And_Method_Framework_LargeText_1p3x.pdf'
FONTS={
    (False,False):fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf'),
    (True,False):fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf'),
    (False,True):fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSerif-Italic.ttf'),
    (True,True):fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSerif-BoldItalic.ttf'),
}
STAGES={'Structure the checks','Ground requirements','Locate deviations',
        'Reconstruct choices','Challenge premises','Explore alternatives'}


class LargeOverview(HATSSVG):
    def __init__(self):
        super().__init__(1600,1450,'Online-MAM overview: enlarged type and illustrations')
        self.affine=(1,0,0)
        self.bounds=[]
        self.parts.append('<defs><marker id="large-arrow" markerWidth="14.3" markerHeight="13" '
            'refX="13" refY="6.5" orient="auto" markerUnits="userSpaceOnUse">'
            '<path d="M0,0 L14.3,6.5 L0,13 Z" fill="#171717"/></marker></defs>')

    def text(self,x,y,text,size=22,color='#30353A',**kw):
        if text in STAGES:kw['italic']=True
        super().text(x,y,text,size,color,**kw)
        font=FONTS[(kw.get('weight')=='bold',kw.get('italic',False))]
        w=font.text_length(str(text),fontsize=size)
        left=x-w/2 if kw.get('anchor')=='middle' else x-w if kw.get('anchor')=='end' else x
        scale,tx,ty=self.affine
        self.bounds.append({'text':str(text),'x':left*scale+tx,'top':(y-size)*scale+ty,
                            'width':w*scale,'height':size*scale,'font_size':size*scale})

    def wrap(self,x,y,text,width,size,gap=None,**kw):
        font=FONTS[(kw.get('weight')=='bold',kw.get('italic',False))]
        lines=[];line=''
        for word in text.split():
            trial=(line+' '+word).strip()
            if line and font.text_length(trial,fontsize=size)>width:
                lines.append(line);line=word
            else:line=trial
        if line:lines.append(line)
        self.lines(x,y,lines,size,gap=gap or size*1.3,**kw)


@contextmanager
def enlarged(s,old,new,factor=RATIO):
    s.parts.append(f'<g transform="translate({new[0]},{new[1]}) scale({factor}) translate({-old[0]},{-old[1]})">')
    prev=s.affine
    sc,tx,ty=prev
    s.affine=(sc*factor,sc*(new[0]-old[0]*factor)+tx,sc*(new[1]-old[1]*factor)+ty)
    try:yield
    finally:
        s.affine=prev
        s.parts.append('</g>')


def link(s,points,**kw):
    s.path(points,arrow=True,**kw)
    s.parts[-1]=s.parts[-1].replace('url(#hats-arrow)','url(#large-arrow)').replace('stroke-width="2.2"','stroke-width="2.86"')


def tree_icon(s):
    s.circle(151,583,86,'#FFF9FB','#FFF9FB',0)
    s.rect(99,508,104,32,BLUE,'#8AA6BD',6)
    s.text(151,530,'Major group',17,anchor='middle')
    s.path([(151,540),(151,550),(104,550),(104,560)],color='#8B9CA9')
    s.path([(151,550),(199,550),(199,560)],color='#8B9CA9')
    for center,label in [(104,'Subgroup 1'),(199,'Subgroup 2')]:
        s.rect(center-42,560,84,31,GREEN,'#98B08C',6)
        s.text(center,581,label,15.5,anchor='middle')
    for root,children in [(104,[(80.5,1),(127.5,2)]),(199,[(174.5,3),(221.5,4)])]:
        for xx,number in children:
            s.path([(root,591),(root,599),(xx,599),(xx,609)],color='#8B9CA9')
            s.rect(xx-21.5,609,43,43,'white','#ACB8C1',5)
            s.text(xx,627,'Check',14.5,anchor='middle')
            s.text(xx,645,str(number),15,anchor='middle')


def proof_icon(s):
    s.circle(404,583,86,'#FFF9FB','#FFF9FB',0)
    tag(s,328,507,63,'H+',BLUE,'#8CA8BD',size=19)
    tag(s,420,507,63,'H−','#F0E9F5','#B0A0C1',size=19)
    for xx,yy in [(345,583),(405,612),(468,581)]:
        sheet(s,xx-16,yy-17,32,39,accent='#91A7B8')
        s.path([(xx,yy-18),(359 if xx<420 else 451,539)],color='#B4A1B8',width=1.5)
    lens(s,429,573,23,NAVY);s.check(429,573,TEAL,.65)


def artifact_icon(s):
    s.circle(650,583,86,'#FFF9FB','#FFF9FB',0)
    monitor(s,566,523,162,102)
    s.rect(609,551,86,17,'#F9E4EA','#F9E4EA',3,stroke=0)
    s.cross(686,560,scale=.55);cursor(s,706,605)


def decision_icon(s):
    s.circle(939,583,86,'#FFFCF6','#FFFCF6',0)
    for yy,title,fill in [(508,'Evidence',BLUE),(553,'Premise',PEACH),(598,'Choice',GREEN)]:
        s.rect(878,yy,122,29,fill,'#B5B2A9',6)
        s.text(939,yy+21,title,18,anchor='middle')
    s.path([(939,537),(939,553)],arrow=True)
    s.path([(939,582),(939,598)],arrow=True)
    s.text(985,573,'?',20,color=AMBER,weight='bold')


def experts_icon(s):
    s.circle(1193,583,86,'#FFFCF6','#FFFCF6',0)
    for xx,yy,label,fill in [(1148,525,'Task',BLUE),(1236,525,'Source',GREEN),
                             (1148,619,'Derive',PEACH),(1236,619,'Execute',PURPLE)]:
        s.circle(xx,yy,28,'white','#D4C5AC',1)
        s.robot(xx,yy,.75,fill)
        s.text(xx,yy+43,label,14.5,anchor='middle',color=MUTED)
        s.path([(xx,yy+(23 if yy<570 else -23)),(1193,574)],color='#B9A586',width=1.2)
    s.circle(1193,574,24,'white',VIOLET,2)
    s.text(1193,582,'p?',23,color=VIOLET,anchor='middle',italic=True)


def alternatives_icon(s):
    s.circle(1435,583,86,'#FFFCF6','#FFFCF6',0)
    s.circle(1377,574,14,BLUE,NAVY,1.5)
    s.path([(1391,574),(1410,574),(1432,532),(1450,532)],arrow=True,color='#93AD9A')
    s.path([(1410,574),(1432,611),(1450,611)],arrow=True,color='#B69B75')
    for yy,fill,border in [(508,GREEN,'#9CB28E'),(587,PEACH,'#C5A481')]:
        s.rect(1454,yy,63,46,fill,border,7)
        s.path([(1466,yy+15),(1504,yy+15)],border,2.3)
        s.path([(1466,yy+26),(1494,yy+26)],border,2.3)
        s.circle(1504,yy+36,8,'white',border,1)
        s.text(1504,yy+41,'?',13,color=border,anchor='middle')
    s.path([(1391,574),(1494,574)],color='#C7BDB1',dash='4 4')
    s.cross(1499,574,scale=.6)


def draw():
    s=LargeOverview()
    panel(s,30,20,1540,270,'#F7F8FA','#C6CED6')
    s.text(53,66,'(a) What can remain after execution and verification?',27*RATIO,weight='bold')
    with enlarged(s,(96.5,207.5),(97,170)):sheet(s,69,173,55,69)
    s.text(97,251,'Task',17*RATIO,anchor='middle',color=MUTED)
    s.robot(197,170,1.25*RATIO)
    s.text(197,250,'Actor',20*RATIO,weight='bold',anchor='middle')
    s.robot(337,170,1.25*RATIO,GREEN)
    s.text(337,250,'Verifier',20*RATIO,weight='bold',anchor='middle')
    link(s,[(140,170),(153,170)])
    link(s,[(238,170),(291,170)])
    link(s,[(381,170),(415,170)])
    with enlarged(s,(487,209.5),(500,170)):monitor(s,428,174,118,71)
    s.text(500,260,'Result + history',17*RATIO,anchor='middle',color=MUTED)
    link(s,[(337,212),(337,273),(197,273),(197,212)],dash='6 5')
    s.lines(648,162,['may still','leave'],18*RATIO,gap=31,anchor='middle',color=MUTED)
    link(s,[(588,170),(611,170)]);link(s,[(701,170),(731,170)])
    s.rect(744,100,365,168,'white','#D8C5CF',12)
    with enlarged(s,(793.5,218.5),(799,181)):
        checklist(s,760,177,67,83);lens(s,812,241,14,ROSE)
    s.lines(865,147,['Overlooked','requirements'],23*RATIO,gap=36.4,weight='bold')
    s.wrap(865,220,'A property was never checked.',226,16.5*RATIO,gap=28,color=MUTED)
    s.rect(1134,100,406,168,'white','#D9C9AD',12)
    with enlarged(s,(1200,219),(1191,185)):
        s.circle(1173,219,13,BLUE,NAVY)
        for yy in [185,219,253]:
            s.path([(1186,219),(1210,yy),(1222,yy)],color='#BDA584',width=1.7)
            s.circle(1228,yy,6,'white','#BDA584')
        s.cross(1228,185,scale=.6);s.text(1214,246,'?',20,color=AMBER,weight='bold')
    s.lines(1254,147,['Unchallenged','decision premises'],23*RATIO,gap=36.4,weight='bold')
    s.wrap(1254,220,'A feasible choice may be excluded.',268,16.5*RATIO,gap=28,color=MUTED)

    s.text(53,335,'(b) Two complementary diagnostic mechanisms',28*RATIO,weight='bold')
    s.rect(100,355,1400,43,'#F6F8FA','#C8D2DA',19)
    s.text(800,384,'Task instruction I  ·  Original assets A  ·  Available history τ  ·  Artifact Y',18*RATIO,anchor='middle',color=MUTED)
    link(s,[(412,399),(412,419)]);link(s,[(1187,399),(1187,419)])
    panel(s,30,425,755,610,PINK,'#CD9EB1')
    panel(s,815,425,755,610,CREAM,'#D8B57F')
    for cx,label,color in [(69,'1',ROSE),(854,'2',AMBER)]:
        s.circle(cx,478,26,'white',color,1.82)
        s.text(cx,488,label,22*RATIO,color=color,anchor='middle',weight='bold')
    s.text(101,486,'Hierarchical Evidence Inspection',29*RATIO,weight='bold')
    s.text(886,486,'Multi-Perspective Decision Attribution',27*RATIO,weight='bold')

    specs=[(tree_icon,151,160,'Structure the checks',['Major groups → subgroups','→ individual properties']),
           (proof_icon,404,415,'Ground requirements',['Link claims to sources;','retain uncertain conditions']),
           (artifact_icon,650,660,'Locate deviations',['Compare required state','with the actual artifact']),
           (decision_icon,939,948,'Reconstruct choices',['Observed facts → premise','→ selected action']),
           (experts_icon,1193,1198,'Challenge premises',['Four expert perspectives','examine the same','evidence']),
           (alternatives_icon,1435,1443,'Explore alternatives',['Revisit excluded choices;','propose testable','hypotheses'])]
    for fn,oldx,newx,title,desc in specs:
        with enlarged(s,(oldx,583),(newx,650)):fn(s)
        # Keep the requested scale rather than shrinking adjacent stage titles.
        first,second=title.split(' ',1)
        s.lines(newx,805,[first,second],22*RATIO,gap=35,weight='bold',italic=True,anchor='middle')
        s.lines(newx,876,desc,17*RATIO,gap=29.9,anchor='middle',color=MUTED)
    for start,end in [(289,299),(531,544),(1065,1079),(1316,1325)]:
        link(s,[(start,638),(end,638)])
    s.rect(65,956,685,63,'white','#DBBAC8',16)
    s.text(407,995,'OUTPUT: concrete artifact deviations with traceable evidence',17*RATIO,anchor='middle',color='#75566A')
    s.rect(850,956,685,63,'white','#DCC49E',16)
    s.lines(1192,981,['OUTPUT: evidence-grounded alternative decisions;','unresolved conditions retained'],17*RATIO,gap=28.6,anchor='middle',color='#85643F')

    s.parts.append('<g transform="translate(0,30)">')
    s.affine=(1,0,30)
    panel(s,30,1040,1540,360,'#EFF6F4','#AEC6C0')
    s.text(53,1088,'(c) Turn diagnosis into targeted recovery',28*RATIO,weight='bold')
    link(s,[(407,1006),(407,1023),(20,1023),(20,1175),(88,1175)])
    s.path([(1193,1006),(1193,1023),(407,1023)])
    s.circle(157,1175,45*RATIO,'white',TEAL,2.6)
    for rr in [28,17,5]:s.circle(157,1175,rr*RATIO,'none',TEAL,2.21)
    link(s,[(157,1175),(192,1141)])
    s.text(238,1148,'Repair needs',23*RATIO,weight='bold')
    s.text(238,1180,'State / method',16.7*RATIO,color=MUTED)
    link(s,[(402,1175),(419,1175)])
    with enlarged(s,(585,963),(653,1175)):
        s.rect(412,922,346,82,'white','#94ACBC',12)
        s.rect(416,926,167,74,BLUE,BLUE,9,stroke=0)
        s.rect(589,926,165,74,PEACH,PEACH,9,stroke=0)
        cursor(s,435,943)
        s.text(502,952,'Direct',23,weight='bold',anchor='middle')
        s.text(502,983,'Local action',17,anchor='middle')
        s.path([(609,943),(616,950),(626,937)],'#AA805A',2.5)
        s.path([(611,965),(635,965)],'#AA805A',2.5)
        s.text(674,952,'Skill',23,weight='bold',anchor='middle')
        s.text(674,983,'Reliable procedure',16.5,anchor='middle')
    link(s,[(879,1175),(934,1175)])
    s.text(913,1110,'Scoped guidance',17*RATIO,color=MUTED,anchor='middle')
    s.circle(1008,1175,48*RATIO,'white','#91AABC',2.6)
    s.robot(1008,1169.8,1.7*RATIO)
    s.text(1008,1274,'Actor executes',20*RATIO,weight='bold',anchor='middle')
    link(s,[(1076,1175),(1130,1175)])
    with enlarged(s,(1286.5,972),(1265,1185)):
        monitor(s,1190,918,193,108,updated=True);cursor(s,1353,1005,TEAL)
    link(s,[(1400,1175),(1440,1175)])
    s.circle(1489,1175,29*RATIO,GREEN,TEAL,2.6)
    s.check(1489,1175,TEAL,1.35*RATIO)
    s.lines(1489,1250,['Verify actual','state change'],17*RATIO,gap=28.6,anchor='middle',color=MUTED)
    s.rect(744,1320,338,40,GREEN,'#9BB48D',18)
    s.text(913,1348,'Memory: conditional knowledge',17*RATIO,anchor='middle',color='#5F7D52')
    link(s,[(157,1237),(157,1340),(741,1340)],dash='6 5')
    link(s,[(1084,1340),(1115,1340),(1115,1220),(1053,1220)],dash='6 5')
    s.text(449,1379,'Optional knowledge support',16*RATIO,color=MUTED,anchor='middle')
    link(s,[(1532,1175),(1560,1175),(1560,1384),(1128,1384),(1128,1214),(1055,1214)],dash='6 5')
    s.rect(1160,1361,375,36,'#EFF6F4','#EFF6F4',0,stroke=0)
    s.text(1348,1390,'Observe · verify · revise within budget B',16.5*RATIO,color=MUTED,anchor='middle')
    s.parts.append('</g>')
    s.affine=(1,0,0)
    return s


def original_files():
    files=[]
    for folder in [OUT,ROOT.parent]:
        for stem in ['OnlineMAM_Figure1_Overview','OnlineMAM_Figure3_Method_Framework']:
            files.extend(folder/(stem+'.'+ext) for ext in ['svg','pdf','png'])
        files.append(folder/'OnlineMAM_Overview_And_Method_Framework.pdf')
    return {str(p):sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}


def main():
    original=original_files()
    s=draw()
    bad=[b for b in s.bounds if b['x']<0 or b['x']+b['width']>s.w or b['top']<0 or b['top']+b['height']>s.h]
    assert not bad,bad
    record=export(s,STEM)
    # Carry the exact previous second page into the separately named combined file.
    previous=OUT/'OnlineMAM_Overview_And_Method_Framework.pdf'
    old=fitz.open(previous)
    assert len(old)==2
    writer=PdfWriter()
    writer.append(OUT/(STEM+'.pdf'))
    writer.append(previous,pages=(1,2))
    with (OUT/COMBINED).open('wb') as f:writer.write(f)
    (ROOT.parent/COMBINED).write_bytes((OUT/COMBINED).read_bytes())
    new=fitz.open(OUT/COMBINED)
    assert len(new)==2
    assert old[1].get_pixmap().samples==new[1].get_pixmap().samples
    assert original==original_files()
    manifest={'variant':record,'combined':str(OUT/COMBINED),'font_scale':RATIO,
        'icon_scale':RATIO,'old_canvas':[1600,1160],'new_canvas':[1600,1450],
        'layout':'Same canvas width, less top whitespace, taller panels and wrapped long output label. The PDF page itself was not merely enlarged.',
        'font':'Liberation Serif (Times-like), matching existing figure style.',
        'original_files_unchanged':True,'original_sha256':original,
        'combined_second_page_unchanged':True,'text_outside_canvas':bad,
        'texts':s.bounds,'actor_calls':0,'model_calls':0,'evaluator_calls':0}
    (OUT/'OVERVIEW_LargeText_1p3x_PROVENANCE.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (OUT/'OVERVIEW_LargeText_1p3x_README.txt').write_text(
        '图1放大排版版：内部字体和主要图形以1.3倍重新绘制，保持1600宽，增加纵向空间并减少顶部留白。\n'
        '没有直接缩放整页PDF；原文件和原版合并PDF未覆盖。\n'
        '新合并文件：'+COMBINED+'；第2页沿用旧合并PDF中的原图3页面。\n'
        '新图1单页文件：'+STEM+'.pdf/.svg/.png。\n',encoding='utf-8')
    (OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'combined':str(ROOT.parent/COMBINED),'text_labels':len(s.bounds),'old_files_unchanged':True,'second_page_unchanged':True,'text_outside_canvas':len(bad)},ensure_ascii=False))


if __name__=='__main__':main()
