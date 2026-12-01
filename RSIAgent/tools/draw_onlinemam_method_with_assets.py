"""Method schematic illustrated with original T008/T020 archived material.

Screenshots remain embedded original bitmaps cropped through SVG viewports.
All labels, graphs, connectors, data panels and panels remain editable vectors.
No models, agents, scoring code or live applications are invoked.
"""
from pathlib import Path
from hashlib import sha256
import base64
import json
import shutil
from html import escape

import fitz
from PIL import Image
from pypdf import PdfWriter

from draw_onlinemam_method_figures import OUT, ROOT, SVG, export
from onlinemam_hats_style import HATSSVG, panel, BLUE, GREEN, PURPLE, PEACH, PINK, CREAM

ASSETS = OUT/'Figure3_Asset_Selection'
FONT = fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf')
FONTS = {
    ('normal',False): FONT,
    ('bold',False): fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf'),
    ('normal',True): fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSerif-Italic.ttf'),
    ('bold',True): fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSerif-BoldItalic.ttf'),
}


class Figure(HATSSVG):
    def __init__(self):
        super().__init__(2000,1400,'Online-MAM method illustrated by archived T008 and T020 case material')
        self.image_records=[]
        self.bounds=[]
        self.image_index=0

    def text(self,x,y,text,size=22,color='#30353A',**kw):
        super().text(x,y,text,size,color,**kw)
        font=FONTS[(kw.get('weight','normal'),kw.get('italic',False))]
        width=font.text_length(str(text),fontsize=size)
        left=x-width/2 if kw.get('anchor')=='middle' else x
        self.bounds.append((left,y-size,width,size,str(text)))

    def wrap(self,x,y,text,width,size=22,gap=None,**kw):
        font=FONTS[(kw.get('weight','normal'),kw.get('italic',False))]
        lines=[];line=''
        for word in text.split():
            trial=(line+' '+word).strip()
            if line and font.text_length(trial,fontsize=size)>width:
                lines.append(line);line=word
            else:line=trial
        if line:lines.append(line)
        for i,line in enumerate(lines):self.text(x,y+i*(gap or size*1.25),line,size,**kw)
        return y+len(lines)*(gap or size*1.25)

    def card(self,x,y,w,h,title,fill='white',size=23):
        self.rect(x,y,w,h,fill,'#171717',10)
        measured=FONTS[('bold',False)].text_length(title,fontsize=1)
        size=min(size,(w-30)/measured)
        self.text(x+15,y+30,title,size,weight='bold')

    def image(self,path,x,y,w,h,crop,purpose):
        path=Path(path);im=Image.open(path);iw,ih=im.size
        mime='image/jpeg' if path.suffix.lower() in ['.jpg','.jpeg'] else 'image/png'
        data=base64.b64encode(path.read_bytes()).decode()
        cx,cy,cw,ch=crop
        scale=min(w/cw,h/ch)
        vx=x+(w-cw*scale)/2;vy=y+(h-ch*scale)/2
        self.image_index+=1
        clip=f'asset-crop-{self.image_index}'
        self.parts.append(f'<defs><clipPath id="{clip}" clipPathUnits="userSpaceOnUse">'
                          f'<rect x="{vx}" y="{vy}" width="{cw*scale}" height="{ch*scale}"/>'
                          '</clipPath></defs>'
                          f'<g clip-path="url(#{clip})">'
                          f'<image x="{vx-cx*scale}" y="{vy-cy*scale}" '
                          f'width="{iw*scale}" height="{ih*scale}" '
                          f'href="data:{mime};base64,{data}"/></g>')
        self.image_records.append({'source':str(path),'sha256':sha256(path.read_bytes()).hexdigest(),
            'source_pixels':[iw,ih],'crop_viewbox':crop,'figure_box':[x,y,w,h],
            'purpose':purpose,'processing':'SVG crop and uniform scaling only; original image bytes embedded'})


def draw():
    s=Figure()
    # Common input is separate from the two illustrative case archives.
    s.rect(30,20,1940,68,'#F4F4F4','#171717',15)
    s.text(1000,62,'Task instruction I  ·  Original assets A  ·  Execution history τ  ·  Artifact Y  ·  Remaining budget B',27,anchor='middle')
    s.path([(505,88),(505,117)],arrow=True)
    s.path([(1495,88),(1495,117)],arrow=True)

    panel(s,30,120,950,740,PINK,'none')
    panel(s,1020,120,950,740,CREAM,'none')
    s.text(55,163,'(a) Hierarchical Evidence Inspection',33,weight='bold')
    s.text(1045,163,'(b) Multi-Perspective Decision Attribution',31,weight='bold')
    s.text(55,193,'T008 archive: conference-trip reimbursement',22,italic=True)
    s.text(1045,193,'T020 archive: six-month family-plan selection',22,italic=True)

    # Archived evidence, visibly presented as task material rather than mock UI.
    s.card(55,210,260,200,'Conference evidence',size=22)
    s.image(ASSETS/'T008_conference_invoice.png',64,249,242,122,[0,0,1060,530],'Conference invoice and event dates')
    s.text(185,394,'NeurIPS · Nov 30–Dec 7',20,anchor='middle')
    s.card(335,210,300,200,'Related-event evidence',size=22)
    s.image(ASSETS/'T008_stanford_invitation.png',344,250,282,122,[45,170,790,400],'Original Stanford invitation email')
    s.text(485,394,'Stanford talk · Dec 9',20,anchor='middle')
    s.card(655,210,300,200,'Observed artifact Y',fill=PURPLE,size=22)
    s.text(673,272,'Return airfare',22,weight='bold')
    s.text(673,299,'Travelling category',22,color='#A44760')
    s.text(673,344,'Menlo Park allowance',22,weight='bold')
    s.text(673,373,'Travelling category',22,color='#A44760')
    s.path([(185,410),(185,424),(172,424),(172,436)],arrow=True)
    s.path([(485,410),(485,424),(470,424),(470,436)],arrow=True)
    s.path([(805,410),(805,424),(965,424),(965,727),(900,727),(900,736)],arrow=True)

    # Operation-scoped hierarchy: a compact diagram with explicit check leaves.
    s.card(55,438,235,270,'Generate checks',fill=BLUE,size=24)
    s.rect(91,489,163,34,'white','#171717',7)
    s.text(172.5,513,'Expense category',20,anchor='middle')
    s.path([(172.5,523),(172.5,540),(117,540),(117,552)])
    s.path([(172.5,540),(227,540),(227,552)])
    for x,label in [(69,'Airfare'),(179,'Lodging')]:
        s.rect(x,552,96,34,GREEN,'#171717',6)
        s.text(x+48,577,label,20,anchor='middle')
    for center,lines in [(117,['c₁: return','airfare']),(227,['c₂: Menlo','Park stay'])]:
        s.path([(center,586),(center,612)],arrow=True)
        s.rect(center-48,612,96,62,'white','#171717',6)
        s.lines(center,638,lines,19,gap=24,anchor='middle')
    s.text(172.5,695,'Object · operation · scope',18,anchor='middle')

    # Proof dependencies and contextual links remain distinct graphs.
    s.path([(292,574),(313,574)],arrow=True)
    s.card(320,438,300,270,'Assess H+ / H−',fill=PURPLE,size=24)
    for x,label in [(350,'I'),(432,'A'),(536,'τ')]:
        s.rect(x,490,53,34,'white','#171717',6)
        s.text(x+26.5,515,label,22,anchor='middle')
    s.rect(378,556,78,36,PEACH,'#171717',6)
    s.text(417,581,'AND',21,anchor='middle')
    s.path([(376.5,524),(376.5,541),(400,541),(400,556)],arrow=True)
    s.path([(458.5,524),(458.5,541),(435,541),(435,556)],arrow=True)
    s.rect(451,622,70,36,GREEN,'#171717',6)
    s.text(486,647,'OR',21,anchor='middle')
    s.path([(417,592),(417,640),(451,640)],arrow=True)
    s.path([(562.5,524),(562.5,640),(521,640)],arrow=True)
    s.text(470,677,'s(P) = α(P) · min w(e)',19,anchor='middle',italic=True)
    s.text(470,701,'Sself(h) = max s(P)',19,anchor='middle',italic=True)

    s.path([(622,574),(643,574)],arrow=True)
    s.card(650,438,305,270,'Contextual support',fill=GREEN,size=24)
    s.rect(713,489,180,36,'white','#171717',7)
    s.text(803,514,'Shared trip context',21,anchor='middle')
    s.path([(803,525),(803,543),(721,543),(721,557)])
    s.path([(803,543),(886,543),(886,557)])
    for x,label in [(668,'Airfare'),(833,'Allowance')]:
        s.rect(x,557,108,33,'white','#171717',6)
        s.text(x+54,581,label,19,anchor='middle')
    s.path([(724,590),(724,617),(887,617),(887,591)],arrow=True)
    s.text(804,609,'eligible evidence × 0.5',18,anchor='middle',italic=True)
    s.lines(803,650,['Transfer only when context','and judgment are aligned.'],19,gap=24,anchor='middle')
    s.text(803,699,'S = min(1, Sself + Srel)',20,anchor='middle',italic=True)

    s.path([(470,711),(470,732)],arrow=True)
    s.path([(803,711),(803,723),(555,723),(555,732)],arrow=True)
    s.card(55,738,900,99,'Deviation records Rreq: observed state versus supported requirement',size=24)
    s.text(76,799,'Return airfare / Menlo Park allowance:',22)
    s.text(476,799,'Travelling',23,color='#A44760')
    s.path([(596,792),(630,792)],arrow=True)
    s.text(643,799,'Conference',23,color='#34785C',weight='bold')
    s.text(803,825,'Retain UNKNOWN where unresolved',17,anchor='middle')

    # Right: original bill plus reconstructed reasoning, each distinctly labeled.
    s.card(1045,210,260,200,'Original task asset',size=22)
    s.image(ROOT.parent/'osworld_v2_assets/task_020/bill.jpg',1054,250,242,120,[0,365,595,475],'Original bill: monthly charges and repeated data add-ons')
    s.text(1175,394,'Bill: repeated data add-ons',19,anchor='middle')
    s.card(1325,210,620,200,'Reconstruct the evidence-to-choice relation',size=25)
    s.text(1343,275,'Request: select a 6-month plan; compare total cost.',23)
    for x,w,label,fill in [(1343,130,'Evidence',BLUE),(1535,145,'Premise',PEACH),(1740,180,'Excluded route',GREEN)]:
        s.rect(x,300,w,39,fill,'#171717',7)
        s.text(x+w/2,327,label,22,anchor='middle')
    s.path([(1476,320),(1530,320)],arrow=True)
    s.path([(1683,320),(1735,320)],arrow=True)
    s.text(1535,376,'Fixed-term products only',21,anchor='middle',color='#A44760')
    s.text(1825,376,'Monthly family plan',21,anchor='middle')
    s.path([(1307,307),(1323,307)],arrow=True)
    s.path([(1650,410),(1650,425),(1195,425),(1195,436)],arrow=True)

    s.card(1045,438,300,270,'Four diagnostic perspectives',fill=PURPLE,size=23)
    for x,y,label,fill in [(1122,535,'Requirements',BLUE),(1264,535,'Correspondence',GREEN),
                           (1122,630,'Derivation',PEACH),(1264,630,'Execution',BLUE)]:
        s.circle(x,y,31,'white','#171717',1.5)
        s.robot(x,y,.9,fill)
        s.text(x,495 if y<560 else 676,label,17,anchor='middle')
        s.path([(x,y+(31 if y<560 else -31)),(1193,582)],width=1.4)
    s.circle(1193,582,23,'white','#8A70A8',2)
    s.text(1193,590,'p?',24,anchor='middle',italic=True)
    s.text(1195,697,'Expand and check alternative premises',18,anchor='middle')
    s.path([(1348,574),(1371,574)],arrow=True)
    s.card(1378,438,567,270,'T020 archived candidate: a conditional trial',fill='white',size=25)
    s.text(1396,499,'Alternative premise',23,weight='bold')
    s.wrap(1396,529,'Monthly family service may cover the requested six-month use period.',530,23)
    s.text(1396,600,'Evidence / applicability',23,weight='bold')
    s.wrap(1396,629,'Check monthly renewal, family data terms and discounts; retain the unresolved duration interpretation.',530,22)
    s.path([(1195,711),(1195,729),(1430,729),(1430,735)],arrow=True)
    s.path([(1662,711),(1662,735)],arrow=True)
    s.card(1045,738,900,99,'Alternative decision records Rdec',size=24)
    s.text(1064,797,'Trial the monthly family route; verify cost, data terms and renewal.',23)
    s.text(1064,825,'Candidate admission: evidence · feasibility · prior attempts · budget',19)

    # Both records feed the same routing/execution mechanism.
    s.path([(505,860),(505,886),(309,886)],width=2.1)
    s.path([(1495,860),(1495,886),(309,886)],width=2.1)
    panel(s,30,916,1940,418,'#EFF6F4','none')
    s.text(55,960,'(c) Root-Cause-Conditioned Adaptive Intervention and Outcome Verification',32,weight='bold')
    s.path([(309,886),(18,886),(18,1093),(53,1093)],arrow=True)
    s.card(55,1000,230,172,'Repair-need analysis',size=24)
    s.wrap(72,1060,'Target state / execution method / reusable knowledge',194,23)
    s.text(72,1154,'Evidence + budget gate',21)
    s.rect(55,1210,230,80,GREEN,'#171717',10,dash='6 5')
    s.text(170,1240,'Memory (optional)',22,anchor='middle',weight='bold')
    s.text(170,1272,'Conditional knowledge',20,anchor='middle')
    s.path([(170,1172),(170,1206)],arrow=True,dash='6 5')

    s.card(326,990,345,94,'Direct: T008 local repair',fill=BLUE,size=25)
    s.lines(344,1048,['Change the two category fields;','preserve the other task state.'],22,gap=26)
    s.card(326,1114,345,178,'Skill: T020 actual procedure',fill=PEACH,size=24)
    s.lines(344,1173,['1  Inspect data, price and terms.','2  Replace the same cart’s lines.','3  Validate checkout; stop before','    entering payment information.'],21,gap=28)
    s.path([(285,1086),(305,1086),(305,1036),(324,1036)],arrow=True)
    s.path([(305,1086),(305,1195),(324,1195)],arrow=True)
    s.path([(671,1036),(704,1036),(704,1110),(720,1110)],arrow=True)
    s.path([(671,1195),(704,1195),(704,1110)],width=2.1)
    s.circle(787,1110,56,'white','#171717',2)
    s.robot(787,1110,1.9,BLUE)
    s.text(787,1206,'Actor executes',24,anchor='middle',weight='bold')
    s.path([(285,1250),(305,1250),(305,1310),(875,1310),(875,1155),(835,1155),(827,1148)],arrow=True,dash='6 5')
    s.path([(845,1110),(880,1110),(880,1020),(916,1020)],arrow=True)
    s.path([(880,1110),(880,986),(1625,986),(1625,995)],arrow=True)

    s.card(920,1000,400,292,'T008: saved application fields',fill='white',size=25)
    s.rect(938,1054,364,83,GREEN,'#171717',8)
    s.text(954,1084,'Return airfare',23,weight='bold')
    s.text(954,1117,'Conference – Airfare',22)
    s.check(1277,1092,'#39826D',1)
    s.rect(938,1152,364,83,GREEN,'#171717',8)
    s.text(954,1182,'Menlo Park allowance',23,weight='bold')
    s.text(954,1215,'Conference – Subsistence',22)
    s.check(1277,1190,'#39826D',1)
    s.text(1120,1269,'Two category changes; attachment bytes retained.',18,anchor='middle')

    s.card(1350,1000,595,292,'T020: archived checkout screenshot',fill='white',size=25)
    s.image(ASSETS/'T020_checkout_actual.png',1365,1048,565,182,[1012,429,566,221],'Actual checkout: monthly three-line basket, accepted discount and renewal price')
    s.text(1647,1257,'$114 / month × 6 = $684 (before taxes/fees)',23,anchor='middle',weight='bold')
    s.text(1647,1281,'Duration interpretation / SIM display: unresolved',18,anchor='middle')

    # New observations return to the shared evidence input, inside the budget.
    s.path([(1945,1140),(1985,1140),(1985,1360),(15,1360),(15,54),(29,54)],arrow=True,dash='6 5')
    s.rect(715,1344,585,31,'white','white',0,stroke=0)
    s.text(1008,1366,'New observations → verify and revise within remaining budget B',22,anchor='middle')
    return s


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    svg=draw()
    stem='OnlineMAM_Figure3_Method_Framework'
    record=export(svg,stem)
    # Both this figure and the single-figure PDF retain their original filenames.
    writer=PdfWriter()
    writer.append(OUT/'OnlineMAM_Figure1_Overview.pdf')
    writer.append(OUT/(stem+'.pdf'))
    combined=OUT/'OnlineMAM_Overview_And_Method_Framework.pdf'
    with combined.open('wb') as f:writer.write(f)
    shutil.copy2(combined,ROOT.parent/combined.name)

    audit={'figure':record,'images':svg.image_records,
           'input_manifest':str(ASSETS/'ASSET_MANIFEST.json'),
           'figure1_sha256':sha256((OUT/'OnlineMAM_Figure1_Overview.pdf').read_bytes()).hexdigest(),
           'basis':'Manuscript method schematic with illustrative archived T008 and T020 material; cases come from different archived implementations.',
           'text_panels':'Paraphrased excerpts of saved records, not screenshots of a newly executed application.',
           'historical_fusion':'Historical scoring used max; displayed capped-additive fusion follows the current manuscript design.',
           'four_experts':'The four perspectives depict the manuscript architecture; the T020 excerpt does not establish four-expert execution in that historical run.',
           'remaining_conditions':['T020 monthly service interpretation not proven','T020 visible Physical SIM differs from persisted eSIM; retained in original screenshot'],
           'memory':'Optional schematic component; no claimed Memory recovery case',
           'model_calls':0,'actor_calls':0,'evaluator_calls':0}
    (OUT/'FIGURE3_ASSET_PROVENANCE.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    (OUT/'CAPTION_Figure3_EN.txt').write_text(
        'Figure 3. Online-MAM method illustrated with archived task material. '
        '(a) For T008, conference and related-event evidence accompanies scope-constrained check generation, competing-hypothesis assessment, contextual support and artifact comparison. '
        '(b) For T020, the original bill and recorded evidence-to-choice relation illustrate premise examination and the construction of a conditional monthly-family trial. '
        '(c) Shared repair candidates inform Direct or Skill guidance; Actor execution is followed by observable state verification and budget-constrained revision, with optional conditional Memory. '
        'Images are cropped original assets or an archived UI screenshot; field panels and Skill steps summarize saved records. '
        'The architecture follows the manuscript design, and the two examples come from different historical implementations. '
        'The four diagnostic perspectives and additive fusion are method schematics; archived T020 material retains unresolved duration and SIM-display conditions.\n')
    (OUT/'CAPTION_Figure3_中文.txt').write_text(
        '图3：结合已有任务材料展示Online-MAM方法。(a) T008通过会议发票、相关事件邮件、检查项、竞争假设和情境关联分析，定位产物中的费用类别偏差。'
        '(b) T020结合原账单及决策记录，展示对原有判断前提的审查，以及具有待验证条件的月付家庭套餐替代方案。'
        '(c) 统一干预机制根据候选的修复需求生成Direct或Skill指导，由Actor实际执行后核验状态，并在预算内继续调整；Memory为可选知识支持。'
        '图片来自真实任务资产或归档界面截图，字段与Skill卡片为保存记录的摘录。整体架构依据当前论文设计，两例来自不同历史实现；四视角和加和融合为方法示意，T020保留期限解释及SIM显示的不确定性。\n')
    provenance=json.loads((OUT/'PROVENANCE.json').read_text())
    for i,item in enumerate(provenance['figures']):
        if item['name']==stem:provenance['figures'][i]=record
    provenance['figure3_asset_revision']=audit
    (OUT/'PROVENANCE.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    print(json.dumps({'file':str(OUT/(stem+'.pdf')),'images':len(svg.image_records),'text_labels':len(svg.bounds)},ensure_ascii=False))


if __name__=='__main__':main()
