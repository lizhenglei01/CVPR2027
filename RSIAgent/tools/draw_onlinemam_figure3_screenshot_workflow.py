"""Compose Figure 3 using native screenshot crops and editable vector diagrams.

T008 views are offline reconstructions. T020 views are from one historical run.
No application, model, Actor or evaluator is executed by this script.
"""
from pathlib import Path
from hashlib import sha256
from datetime import datetime
import argparse
import json
import shutil

import fitz
from pypdf import PdfWriter

from draw_onlinemam_method_with_assets import Figure, ASSETS
from draw_onlinemam_method_figures import OUT, ROOT, export
from onlinemam_hats_style import HATSSVG, panel, BLUE, GREEN, PURPLE, PEACH, PINK, CREAM
from onlinemam_context_graph import compact_context_graph, export_context_appendix

REPLAY = OUT/'Offline_Replay_Captures/t008'
ARCHIVE = ASSETS/'asset_gap_audit'
STEM = 'OnlineMAM_Figure3_Method_Framework'


class Workflow(Figure):
    def __init__(self):
        HATSSVG.__init__(self, 2000, 1460, 'Online-MAM: diagnostic mechanisms and screenshot-grounded recovery workflows')
        self.image_records=[]
        self.bounds=[]
        self.image_index=0
        self.offset_y=0

    def text(self,x,y,text,size=22,color='#30353A',**kw):
        super().text(x,y,text,size,color,**kw)
        if kw.get('anchor')=='end':
            left,top,width,height,label=self.bounds[-1]
            self.bounds[-1]=(x-width,top,width,height,label)
        if self.offset_y:
            left,top,width,height,label=self.bounds[-1]
            self.bounds[-1]=(left,top+self.offset_y,width,height,label)

    def image(self,*args,**kwargs):
        super().image(*args,**kwargs)
        self.image_records[-1]['figure_box'][1]+=self.offset_y

    def heading(self,x,y,n,title,w,fill):
        self.card(x,y,w,500 if y<500 else 400,title,fill=fill,size=25)
        self.circle(x+17,y-12,15,'white','#171717',1.5)
        self.text(x+17,y-6,n,18,weight='bold',anchor='middle')

    def view(self,path,x,y,w,h,crop,purpose):
        # Framing is vector; pixels are only clipped/scaled, never redrawn.
        self.rect(x-2,y-2,w+4,h+4,'white','#697C83',4,stroke=1)
        self.image(path,x,y,w,h,crop,purpose)


def expense_views(s,x,y,w,state):
    s.view(REPLAY/f'T008_airfare_editor_{state}_REPLAY.png',x+15,y+47,w-30,160,
           [0,95,850,340],f'T008 {state}: original application editor context, offline replay')
    s.text(x+18,y+260,'Return airfare / expense type',23,weight='bold')
    s.view(REPLAY/f'T008_airfare_editor_{state}_REPLAY.png',x+18,y+278,w-36,60,
           [175,154,250,23],f'T008 {state}: magnified native airfare category control')
    s.text(x+18,y+389,'Menlo Park stay / expense type',23,weight='bold')
    s.view(REPLAY/f'T008_subsistence_editor_{state}_REPLAY.png',x+18,y+407,w-36,55,
           [175,154,270,23],f'T008 {state}: magnified native subsistence category control')


def draw():
    s=Workflow()
    s.rect(24,14,1952,48,'#F4F4F4','#171717',13)
    s.text(1000,46,'Task instruction I  ·  Original assets A  ·  Available history τ  ·  Artifact Y  ·  Remaining budget B',26,anchor='middle')
    s.path([(254,62),(254,78)],arrow=True)

    panel(s,24,85,1952,608,PINK,'none')
    s.text(44,124,'(a) Hierarchical evidence inspection → scoped Direct repair',31,weight='bold')
    s.text(1954,123,'T008 · original assets + reconstructed GUI',21,anchor='end',italic=True)
    y=158
    s.heading(44,y,'1','Generate checks from I and A',420,BLUE)
    s.text(62,214,'I: reimbursement request (excerpt)',21,weight='bold')
    s.wrap(62,240,'“including conference registration, flights, and hotel.”',382,21,gap=24)
    s.text(62,296,'A: return-flight receipt',19,italic=True)
    s.text(263,296,'A: lodging receipt',19,italic=True)
    s.view(ASSETS/'T008_return_airfare_original.png',62,307,181,76,
           [530,692,400,168],'Original airfare attachment: return flight, departure and arrival dates')
    s.view(ASSETS/'T008_menlo_receipt_original.png',263,307,181,76,
           [145,412,282,120],'Original lodging receipt: Menlo Park, four nights and stay dates')
    s.text(254,405,'Object · operation · scope',21,anchor='middle')
    s.rect(78,419,352,35,'white','#171717',7)
    s.text(254,444,'Modify expense categories',24,anchor='middle')
    s.path([(254,454),(254,466),(152,466),(152,479)])
    s.path([(254,466),(358,466),(358,479)])
    for xx,label in [(65,'Airfare'),(271,'Subsistence')]:
        s.rect(xx,479,174,33,GREEN,'#171717',6)
        s.text(xx+87,503,label,23,anchor='middle')
    for xx,lines in [(65,['c₁: return flight','category']),(271,['c₂: Menlo Park','stay category'])]:
        s.path([(xx+87,512),(xx+87,534)],arrow=True)
        s.rect(xx,534,174,63,'white','#171717',6)
        s.lines(xx+87,558,lines,22,gap=27,anchor='middle')
    s.text(254,632,'Major group → subgroups → checks',23,anchor='middle',italic=True)

    s.heading(504,y,'2','Ground the target requirement',600,PURPLE)
    s.text(524,213,'E₁: NeurIPS invoice',21,weight='bold')
    s.view(ASSETS/'T008_conference_invoice.png',524,224,265,48,
           [365,28,650,79],'Original NeurIPS invoice heading and conference dates')
    s.text(813,213,'E₂: Stanford talk · Dec 9',21,weight='bold')
    s.view(ASSETS/'T008_stanford_invitation.png',813,224,272,48,
           [118,338,650,65],'Original Stanford invitation body: research talk and December 9')
    s.text(524,297,'E₃: reimbursement guideline',21,weight='bold')
    s.view(ASSETS/'t008_guideline_render/guideline_page_2.png',524,308,560,34,
           [210,418,795,70],'Original guideline rendered from DOCX: conference versus travelling classification rule')
    s.text(804,367,'Condition: use the Conference category',21,anchor='middle')
    for xx,lab,fill in [(548,'H+: required',BLUE),(845,'H−: not required',PEACH)]:
        s.rect(xx,378,214,34,fill,'#171717',6)
        s.text(xx+107,403,lab,22,anchor='middle')
    compact_context_graph(s)
    s.rect(566,660,478,29,'white','#171717',7)
    s.text(805,681,'S(h) = min(1, Sself(h) + Srel(h))',22,anchor='middle',italic=True)

    s.heading(1144,y,'3','Compare artifact Y with the target',370,'white')
    expense_views(s,1144,y,370,'before')
    s.text(1329,682,'Travelling ≠ supported Conference',21,anchor='middle')

    s.heading(1554,y,'4','Apply Direct and inspect the result',400,GREEN)
    expense_views(s,1554,y,400,'after')
    for a,b in [(464,504),(1104,1144),(1514,1554)]:
        s.path([(a+5,409),(b-5,409)],arrow=True)
    s.text(1754,682,'Change two fields; preserve other state.',21,anchor='middle')

    # This second example uses three genuine screenshots from a single archive.
    s.parts.append('<g transform="translate(0,160)">')
    s.offset_y=160
    panel(s,24,553,1952,507,CREAM,'none')
    s.text(44,593,'(b) Multi-perspective decision attribution → Skill-guided conditional recovery',30,weight='bold')
    s.text(1954,620,'T020 · historical GUI captures from one run',22,anchor='end',italic=True)
    y=643
    s.heading(44,y,'1','Reconstruct the original choice',420,'white')
    s.view(ARCHIVE/'T020_01_upfront_checkout.png',60,692,388,218,
           [940,200,600,295],'Historical T020 initial upfront checkout; complete order summary including SIM type')
    s.text(254,943,'Upfront six-month product',25,anchor='middle',weight='bold')
    s.text(254,976,'Premise to examine:',24,anchor='middle')
    s.text(254,1008,'“Only fixed-term products qualify.”',23,anchor='middle',italic=True)

    s.heading(504,y,'2','Challenge and expand premises',440,PURPLE)
    s.rect(528,695,392,38,'white','#171717',7)
    s.text(724,722,'Shared evidence: I, A, τ, Y',25,anchor='middle')
    for xx,yy,label,fill in [(526,758,'Requirements',BLUE),(734,758,'Correspondence',GREEN),
                             (526,837,'Derivation',PEACH),(734,837,'Execution',BLUE)]:
        s.rect(xx,yy,186,58,fill,'#171717',7)
        s.robot(xx+24,yy+31,.65,fill)
        s.text(xx+112,yy+36,label,21,anchor='middle')
    s.path([(724,733),(724,747),(619,747),(619,756)])
    s.path([(724,747),(827,747),(827,756)])
    s.path([(528,714),(516,714),(516,866),(524,866)],arrow=True)
    s.path([(920,714),(934,714),(934,866),(922,866)],arrow=True)
    s.path([(619,895),(619,913),(724,913),(724,919)],arrow=True)
    s.path([(827,895),(827,913),(724,913)])
    s.text(724,932,'Alternative premise',24,weight='bold',anchor='middle')
    s.lines(724,963,['Monthly service may cover','six months of use.'],24,gap=29,anchor='middle')
    s.text(724,1030,'Keep the duration condition unresolved.',21,anchor='middle',italic=True)

    s.heading(984,y,'3','Construct and deliver a Skill',430,PEACH)
    s.text(1199,718,'Retrieve → reuse / revise / generate',23,anchor='middle',weight='bold')
    s.text(1199,765,'Trial precondition: emptied cart',22,anchor='middle',italic=True)
    s.view(ARCHIVE/'T020_02_cart_after_removal.png',1003,783,392,86,
           [335,150,1180,260],'Historical intermediate empty cart, not an invented configuration screenshot')
    s.lines(1005,909,['1  Inspect terms and eligibility.','2  Configure lines and promotion.','3  Read back cart and checkout.'],23,gap=29)
    s.lines(1199,1007,['Preconditions · steps · validation','Preserve unknowns; stop before payment.'],21,gap=27,anchor='middle')

    s.heading(1454,y,'4','Actor executes; inspect checkout',500,GREEN)
    s.view(ARCHIVE/'T020_03_monthly_checkout.png',1470,692,468,265,
           [940,200,600,340],'Historical T020 monthly checkout summary with price, renewal and original Physical SIM display retained')
    s.text(1704,986,'$114 / month for months 1–6',25,anchor='middle',weight='bold')
    s.text(1704,1012,'Projection: $684 before taxes / fees',23,anchor='middle')
    s.text(1704,1036,'Duration / SIM display remain unresolved.',21,anchor='middle',italic=True)
    for a,b in [(464,504),(944,984),(1414,1454)]:
        s.path([(a+5,826),(b-5,826)],arrow=True)

    # General policy below the illustrative paths, avoiding a fixed cause/carrier map.
    panel(s,24,1080,1952,199,'#EFF6F4','none')
    s.text(44,1120,'(c) Shared intervention policy and budget-constrained execution loop',31,weight='bold')
    s.card(44,1140,310,76,'Candidate → repair need',size=25)
    s.text(60,1198,'Evidence · target · procedure',23)
    s.path([(356,1178),(377,1178),(377,1157),(397,1157)],arrow=True)
    s.path([(377,1178),(377,1200),(397,1200)],arrow=True)
    s.rect(399,1140,476,34,BLUE,'#171717',8)
    s.text(415,1165,'Direct: clear local state change',24,weight='bold')
    s.rect(399,1183,476,34,PEACH,'#171717',8)
    s.text(415,1208,'Skill: execution procedure needs revision',24,weight='bold')
    s.path([(877,1157),(903,1157),(903,1178)])
    s.path([(877,1200),(903,1200),(903,1178),(952,1178)],arrow=True)
    s.circle(1008,1178,43,'white','#171717',2)
    s.robot(1008,1178,1.6,BLUE)
    s.text(1008,1248,'Actor',24,anchor='middle',weight='bold')
    s.path([(1057,1178),(1110,1178)],arrow=True)
    s.card(1118,1140,383,76,'Verify the actual state change',size=25)
    s.text(1135,1198,'Target achieved? Constraints intact?',22)
    s.path([(1504,1178),(1543,1178)],arrow=True)
    s.card(1550,1140,404,76,'Revise or stop',size=25)
    s.text(1567,1198,'New evidence · remaining budget B',23)
    s.text(62,1252,'Insufficient basis → Defer',23,italic=True)
    s.rect(399,1238,476,35,GREEN,'#171717',9,dash='6 5')
    s.text(637,1263,'Optional Memory: conditions + decision rule',22,anchor='middle')
    s.path([(199,1216),(199,1229),(637,1229),(637,1236)],arrow=True,dash='6 5')
    s.path([(877,1255),(916,1255),(916,1202),(969,1202)],arrow=True,dash='6 5')
    s.path([(1750,1216),(1750,1263),(1108,1263),(1108,1210),(1041,1210)],arrow=True,dash='6 5')
    s.text(1435,1251,'Feedback → adjust guidance',22,anchor='middle',italic=True)
    s.parts.append('</g>')
    s.offset_y=0
    return s


def export_crops(images,backup):
    import sys
    sys.path.insert(0,'/tmp/onlinemam_vector_renderer')
    import cairosvg
    folder=OUT/'Figure3_Cropped_GUI'
    if folder.exists():shutil.move(str(folder),str(backup/'previous_cropped_assets'))
    folder.mkdir()
    manifest=[]
    for i,row in enumerate(images,1):
        w,h=row['figure_box'][2:]
        crop=Workflow()
        HATSSVG.__init__(crop,w,h,row['purpose'])
        crop.image_records=[];crop.image_index=0;crop.offset_y=0
        crop.image(row['source'],0,0,w,h,row['crop_viewbox'],row['purpose'])
        stem=f'{i:02d}_'+Path(row['source']).stem
        svg=folder/(stem+'.svg');svg.write_text(crop.finish())
        png=folder/(stem+'.png')
        cairosvg.svg2png(url=str(svg),write_to=str(png),output_width=int(w*3),output_height=int(h*3))
        manifest.append({'file':str(png),'svg':str(svg),**row})
    (folder/'CROP_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return manifest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--update-combined',action='store_true',
        help='Explicitly replace the original combined PDF; standalone figure updates preserve it by default.')
    args=parser.parse_args()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    backup=OUT/('previous_figure3_before_screenshot_workflow_'+stamp)
    backup.mkdir(parents=True,exist_ok=True)
    for name in [*(f'{STEM}.{ext}' for ext in ['pdf','svg','png']),
                 'FIGURE3_ASSET_PROVENANCE.json','CAPTION_Figure3_EN.txt','CAPTION_Figure3_中文.txt']:
        p=OUT/name
        if p.exists():shutil.copy2(p,backup/name)
    fig1_before=sha256((OUT/'OnlineMAM_Figure1_Overview.pdf').read_bytes()).hexdigest()
    s=draw()
    for item in s.image_records:
        x,y,w,h=item['crop_viewbox'];iw,ih=item['source_pixels']
        assert min(x,y)>=0 and x+w<=iw and y+h<=ih,item
    record=export(s,STEM)
    cropped=export_crops(s.image_records,backup)
    context_audit=export_context_appendix()
    pdf=fitz.open(OUT/(STEM+'.pdf'))
    # Separate vector panel files allow insertion at larger scale when needed.
    sections=[('A_Inspection_Direct',(16,78,1988,698)),
              ('B_Attribution_Skill',(16,707,1988,1227)),
              ('C_Intervention_Loop',(16,1233,1988,1448))]
    for name,box in sections:
        clip=fitz.Rect(*(v*.75 for v in box))
        sub=fitz.open();p=sub.new_page(width=clip.width,height=clip.height)
        p.show_pdf_page(p.rect,pdf,0,clip=clip)
        sub.save(OUT/f'OnlineMAM_Figure3_{name}.pdf')
        p.get_pixmap(matrix=fitz.Matrix(1.4,1.4),alpha=False).save(OUT/f'OnlineMAM_Figure3_{name}.png')
    if args.update_combined:
        writer=PdfWriter();writer.append(OUT/'OnlineMAM_Figure1_Overview.pdf');writer.append(OUT/(STEM+'.pdf'))
        combined=OUT/'OnlineMAM_Overview_And_Method_Framework.pdf'
        with combined.open('wb') as f:writer.write(f)
        shutil.copy2(combined,ROOT.parent/combined.name)
    audit={'figure':record,'images':s.image_records,'backup':str(backup),'combined_pdf_updated':args.update_combined,
        't008':'New offline reconstructed views from archived pre/post application state; not historical action screenshots.',
        't008_manifest':str(REPLAY/'REPLAY_MANIFEST.json'),
        't020_run':'seed0_t020_online_gpt61_refutation_20261017_175149',
        't020':'Three original captures from one historical run. The intermediate removal and monthly-enrollment Skill are sequential interventions, not proof that a single Skill caused every change.',
        't020_skill':str(ROOT/'results/task_020/seed0_t020_online_gpt61_refutation_20261017_175149/mam/versions/skill/5e05e0624d6d491785ff7caa44c1368b/conditionally-enroll-monthly-family-service/SKILL.md'),
        'schematic':'Diagnosis graphs and routing follow the current manuscript, not certification of historical controller implementation.',
        'inspection_dataflow':'Generate checks from I and A (original instruction, airfare and lodging receipts); assess with original conference invoice, invitation and reimbursement guideline; then compare with artifact Y. Artifact Y is not an input to check generation.',
        'new_asset_evidence_manifest':str(ASSETS/'T008_ASSET_EVIDENCE_MANIFEST.json'),
        'guideline_view':'New render of original task-provided guideline DOCX, not a historical application screenshot.',
        'context_graph':context_audit,
        'support_flow':'One diagram with explicit edge semantics. Solid purple edges connect Registration–NeurIPS and Menlo Park stay–Stanford talk as AND–OR proof dependencies. Dashed teal edges connect NeurIPS, Stanford talk and Return airfare to the shared inferred trip, and carry eligible evidence transfer between check leaves as contextual relations.',
        'evidence_edge_records':s.evidence_edge_records,
        'graph_labels':{'overall_title':'Evidence Reasoning and Propagation',
                        'solid_purple_edges':'AND–OR Proof Graph',
                        'dashed_teal_edges':'Contextual Relation Graph',
                        'removed_from_figure':'Scope unresolved → transfer remains conditional'},
        'historical_scoring':'Additive capped fusion is the current paper formulation; historical scoring used max and is not rerun.',
        'memory':'Optional knowledge branch, no claimed observed Memory win.',
        'remaining_conditions':['Duration interpretation unconfirmed','T020 checkout Physical SIM display differs from persisted eSIM'],
        'screenshot_processing':'Original image bytes embedded with SVG viewport crops and uniform scaling; no pixels or UI text replaced.',
        'figure1_unchanged':fig1_before==sha256((OUT/'OnlineMAM_Figure1_Overview.pdf').read_bytes()).hexdigest(),
        'actor_calls':0,'model_calls':0,'evaluator_calls':0}
    (OUT/'FIGURE3_ASSET_PROVENANCE.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    caption=('Figure 3. Screenshot-grounded illustration of Online-MAM. '
        '(a) An instruction excerpt and original airfare/lodging receipts ground scoped check generation. Original conference, invitation and guideline excerpts ground hypothesis assessment. Solid purple edges indicate AND–OR proof dependencies between Registration and NeurIPS, and between Menlo Park stay and Stanford talk. Dashed teal edges indicate contextual links to the shared inferred trip and eligible evidence transfer between check leaves. A shared trip does not imply equal expense categories; rule scope requires validation. The common capped additive support formula is retained. '
        '(b) Four diagnostic perspectives examine a restrictive decision premise, expand conditional alternatives and inform procedural guidance. The archived T020 views show an upfront checkout, an intermediate empty cart and a monthly-family checkout. '
        '(c) A shared policy selects Direct or Skill, optionally supplies conditional Memory, and verifies actual state changes within the remaining budget. '
        'T008 views are offline reconstructions from archived pre/post application state; T020 views are original captures from a single historical run. '
        'The diagrams describe the current manuscript architecture rather than proving identical historical controller execution. '
        'The intermediate removal and subsequent enrollment were sequential interventions. Duration interpretation and the SIM-display discrepancy remain unresolved.\n')
    (OUT/'CAPTION_Figure3_EN.txt').write_text(caption)
    (OUT/'CAPTION_Figure3_中文.txt').write_text('图3：结合具体界面说明Online-MAM的诊断与恢复过程。'
        '(a) 展示原任务指令片段、返程机票与住宿收据，说明检查对象与判别项的来源；结合原始会议发票、Stanford邀请邮件及报销指南进行证据评估。紫色实线将Registration与NeurIPS、Menlo Park stay与Stanford talk连接为AND–OR证明依赖；青色虚线将会议、演讲及返程机票关联至共同推断行程，并表示叶节点之间的适用证据传递。图例通过颜色及线型同时区分两类边，不将叶节点本身标为整张证明图。下方保留综合证据评分公式。'
        '(b) 四种归因视角审查限制性的判断前提，提出条件化替代解释并形成程序性指导；T020展示原预付套餐、移除后的空购物车及月付家庭套餐结账页面。'
        '(c) 两路候选由统一机制选择Direct或Skill，按需补充Memory，并在剩余预算内核验真实状态变化。'
        'T008页面为基于归档前后数据的离线复现，T020为同一次历史运行保存的原始截图；图中诊断图及路由表达当前论文方案，不表示旧运行已逐项执行相同控制器。'
        '购物车移除和后续加入月付套餐来自先后发生的干预，不将整条变化归于单个Skill；期限解释与SIM显示差异仍待确认。\n',encoding='utf-8')
    (OUT/'FIGURE3_SCREENSHOT_LAYOUT_README.txt').write_text('新版图3采用横向案例流程，原文件已备份。\n'
        '主文件：OnlineMAM_Figure3_Method_Framework.pdf / .svg / .png。\n'
        '另输出A_Inspection_Direct、B_Attribution_Skill、C_Intervention_Loop三个独立PDF与PNG，便于分栏或放大。\n'
        '截图通过SVG视窗裁切，只去除无关留白和无关页面区域；原PNG未修改，来源、裁切坐标及哈希见FIGURE3_ASSET_PROVENANCE.json。\n'
        'T008使用离线复现截图；T020使用同一历史运行的三张原始截图。原图1未改动。\n',encoding='utf-8')
    with (OUT/'FIGURE3_SCREENSHOT_LAYOUT_README.txt').open('a') as f:
        f.write('子图A步骤1新增原任务指令摘录、返程机票与住宿收据；步骤2新增会议发票、Stanford邀请邮件与报销指南原文。\n'
                '步骤2采用作者T008费用—活动—完整行程关系图的简化版本；虚线表示推断，观察类别不作为正确性证明，规则作用范围保留UNKNOWN。\n'
                '统一证据图示标题：Evidence Reasoning and Propagation；图例将紫色实线标为AND–OR Proof Graph、青色虚线标为Contextual Relation Graph。\n'
                '紫色实线：Registration—NeurIPS、Menlo Park stay—Stanford talk；青色虚线：三条共同出行情境关联和叶节点之间的证据传递。叶节点不再被命名为整张证明图。\n'
                '保留综合评分公式，按作者要求删除图中的Scope unresolved说明。\n'
                '附录英文完整关系图：Appendix_T008_Context_Relation_Graph.pdf/.svg/.png；原中文图原样保留为Appendix_T008_Context_Relation_Original.png/.pdf。\n'
                '原始任务资产、指南新渲染页面、离线复现GUI和历史GUI已分别记录来源；所有14份裁切素材保存于Figure3_Cropped_GUI/。\n')
    provenance=OUT/'PROVENANCE.json'
    if provenance.exists():
        p=json.loads(provenance.read_text())
        p['figures']=[record if r.get('name')==STEM else r for r in p['figures']]
        p['figure3_screenshot_workflow']=audit
        provenance.write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n')
    check={'images':len(s.image_records),'reusable_crops':len(cropped),'text_labels':len(s.bounds),'figure1_unchanged':audit['figure1_unchanged'],
           'out_of_canvas':[b for b in s.bounds if b[0]<0 or b[0]+b[2]>s.w or b[1]<0 or b[1]+b[3]>s.h]}
    (OUT/'FIGURE3_ASSET_CHECKS.json').write_text(json.dumps(check,ensure_ascii=False,indent=2)+'\n')
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    print(json.dumps(check,ensure_ascii=False))


if __name__=='__main__':main()
