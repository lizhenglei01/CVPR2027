"""Graphical problem-to-mechanism overview; keeps Figure 3 unchanged."""
from pathlib import Path
from hashlib import sha256
import json
import shutil

import fitz
from pypdf import PdfWriter

from draw_onlinemam_method_figures import SVG, OUT, ROOT, INK, MUTED, BLUE, GREEN, PEACH, export
from onlinemam_hats_style import HATSSVG, panel as hats_panel

PINK = '#FBE9EF'
ROSE = '#BA718F'
CREAM = '#FFF2DD'
AMBER = '#C79653'
TEAL = '#5D9C91'
NAVY = '#47627F'
VIOLET = '#9683B9'


def panel(s,x,y,w,h,fill,edge):
    hats_panel(s,x,y,w,h,fill,edge)


def tag(s,x,y,w,text,fill='white',edge='#C7D1D9',color=INK,size=18):
    s.rect(x,y,w,31,fill,edge,15,stroke=1)
    s.text(x+w/2,y+21,text,size,color=color,anchor='middle')


def sheet(s,x,y,w=68,h=84,accent=NAVY,check=False):
    s.rect(x+5,y-5,w,h,'#EFF3F6','#B5C1CD',6,stroke=1)
    s.rect(x,y,w,h,'white',accent,6,stroke=1.6)
    s.rect(x+11,y+12,w-22,7,accent,accent,2,stroke=0)
    first_line=min(33,max(24,h*.48))
    line_gap=min(12,max(2.5,(h-first_line-10)/2))
    for j,l in enumerate([.66,.78,.54]):
        s.path([(x+12,y+first_line+j*line_gap),(x+w*l,y+first_line+j*line_gap)],'#B9C5CE',2.2)
    if check:s.check(x+w-15,y+h-12,TEAL,.7)


def monitor(s,x,y,w=180,h=115,updated=False):
    s.rect(x,y,w,h,'white',NAVY,8,stroke=2)
    s.rect(x+2,y+2,w-4,20,'#E5EDF3','#E5EDF3',6,stroke=0)
    for i,c in enumerate(['#DE9C9F','#E1BF7B','#9FBFA5']):s.circle(x+12+i*12,y+11,3,c,c,0)
    s.rect(x+9,y+31,30,h-40,'#EEF3F7','#EEF3F7',4,stroke=0)
    sidebar_step=min(17,max(6,(h-51)/2))
    for j in range(3):
        s.path([(x+16,y+43+j*sidebar_step),(x+31,y+43+j*sidebar_step)],'#ACBECD',2.8)
    row_step=min(23,(h-38)/3)
    row_height=min(16,row_step*.73)
    for j in range(3):
        yy=y+35+j*row_step
        s.rect(x+49,yy,w-63,row_height,'#F0F4F7','#F0F4F7',3,stroke=0)
        if updated:s.check(x+w-24,yy+row_height*.55,TEAL,.45)
        else:s.circle(x+w-24,yy+row_height*.5,min(4,row_height*.3),'white','#B7C4CF',1)
    s.path([(x+w*.5,y+h),(x+w*.5,y+h+13)],NAVY,3)
    s.path([(x+w*.3,y+h+14),(x+w*.7,y+h+14)],NAVY,3)


def lens(s,x,y,r=22,color=NAVY):
    s.circle(x,y,r,'white',color,3)
    s.path([(x+r*.7,y+r*.7),(x+r*1.45,y+r*1.45)],color,6)


def checklist(s,x,y,w=77,h=91):
    s.rect(x,y,w,h,'white','#A5B4C1',7)
    for i in range(3):
        yy=y+21+i*25
        s.rect(x+11,yy-8,13,13,'white',TEAL if i<2 else ROSE,3)
        if i<2:s.check(x+17,yy-1,TEAL,.45)
        else:s.circle(x+17,yy-1,3,PINK,ROSE,1)
        s.path([(x+35,yy-1),(x+w-10,yy-1)],'#BCC8D2',3)


def cursor(s,x,y,color=NAVY):
    s.parts.append(f'<path d="M{x},{y} l0,28 8,-7 8,15 6,-4 -9,-13 12,-2 Z" fill="{color}" stroke="white" stroke-width="1.5"/>')


def stage_label(s,x,y,title,description):
    s.text(x,y,title,22,weight='bold',serif=True,anchor='middle')
    s.lines(x,y+28,description,size=17,gap=23,color=MUTED,anchor='middle')


def overview_visual():
    s=HATSSVG(1600,1160,'Online-MAM: problem, complementary mechanisms and targeted recovery')

    # A: Existing loop and two different blind spots, rather than a case walkthrough.
    panel(s,30,100,1540,207,'#F7F8FA','#C6CED6')
    s.text(53,135,'(a) What can remain after execution and verification?',27,weight='bold',serif=True)
    sheet(s,69,173,55,69)
    s.text(97,262,'Task',17,anchor='middle',color=MUTED)
    s.robot(197,207,1.25)
    s.text(197,259,'Actor',20,serif=True,weight='bold',anchor='middle')
    s.robot(337,207,1.25,GREEN)
    s.text(337,259,'Verifier',20,serif=True,weight='bold',anchor='middle')
    s.path([(130,207),(166,207)],arrow=True)
    s.path([(230,207),(303,207)],arrow=True)
    s.path([(367,207),(420,207)],arrow=True)
    monitor(s,428,174,118,71)
    s.text(488,282,'Result + history',17,anchor='middle',color=MUTED)
    s.path([(337,236),(337,279),(197,279),(197,235)],arrow=True,dash='5 5',color='#8493A1')
    s.text(645,206,'may still',18,color=MUTED,anchor='middle')
    s.text(645,232,'leave',18,color=MUTED,anchor='middle')
    s.path([(557,213),(593,213)],arrow=True)
    s.path([(695,213),(725,213)],arrow=True)
    s.rect(744,157,365,127,'white','#D8C5CF',12)
    checklist(s,760,177,67,83)
    lens(s,812,241,14,ROSE)
    s.lines(849,191,['Overlooked','requirements'],23,gap=28,weight='bold',serif=True)
    s.lines(849,246,['A property was never checked.'],16.5,color=MUTED)
    s.rect(1134,157,406,127,'white','#D9C9AD',12)
    s.circle(1173,219,13,BLUE,NAVY)
    for yy in [185,219,253]:
        s.path([(1186,219),(1210,yy),(1222,yy)],color='#BDA584',width=1.7)
        s.circle(1228,yy,6,'white','#BDA584')
    s.cross(1228,185,scale=.6);s.text(1214,246,'?',20,color=AMBER,weight='bold')
    s.lines(1254,191,['Unchallenged','decision premises'],23,gap=28,weight='bold',serif=True)
    s.text(1254,246,'A feasible choice may be excluded.',16.5,color=MUTED)

    s.text(53,343,'(b) Two complementary diagnostic mechanisms',28,serif=True,weight='bold')
    # Shared sources appear above both modules, not only an old-slide reference.
    tag(s,206,365,1188,'Task instruction I  ·  Original assets A  ·  Available history τ  ·  Artifact Y',
        fill='#F6F8FA',edge='#C8D2DA',color=MUTED,size=18)
    s.path([(412,396),(412,417)],arrow=True)
    s.path([(1187,396),(1187,417)],arrow=True)
    panel(s,30,420,755,395,PINK,'#CD9EB1')
    panel(s,815,420,755,395,CREAM,'#D8B57F')
    s.circle(69,458,20,'white',ROSE,1.4);s.text(69,465,'1',22,color=ROSE,anchor='middle',weight='bold')
    s.text(101,465,'Hierarchical Evidence Inspection',29,serif=True,weight='bold')
    s.circle(854,458,20,'white',AMBER,1.4);s.text(854,465,'2',22,color=AMBER,anchor='middle',weight='bold')
    s.text(886,465,'Multi-Perspective Decision Attribution',27,serif=True,weight='bold')

    # Left: a tree, grounded hypotheses and artifact comparison illustrated as icons.
    for xx in [151,404,650]:s.circle(xx,583,86,'#FFF9FB','#FFF9FB',0)
    s.rect(99,508,104,32,BLUE,'#8AA6BD',6)
    s.text(151,530,'Major group',17,anchor='middle')
    s.path([(151,540),(151,550),(104,550),(104,560)],color='#8B9CA9')
    s.path([(151,550),(199,550),(199,560)],color='#8B9CA9')
    for center,label in [(104,'Subgroup 1'),(199,'Subgroup 2')]:
        s.rect(center-42,560,84,31,GREEN,'#98B08C',6)
        s.text(center,581,label,15.5,anchor='middle')
    # Four leaf nodes are checks to generate, rather than completed verdicts.
    for rootx,children in [(104,[(80.5,1),(127.5,2)]),(199,[(174.5,3),(221.5,4)])]:
        for xx,number in children:
            s.path([(rootx,591),(rootx,599),(xx,599),(xx,609)],color='#8B9CA9')
            s.rect(xx-21.5,609,43,43,'white','#ACB8C1',5)
            s.text(xx,627,'Check',14.5,anchor='middle')
            s.text(xx,645,str(number),15,anchor='middle')
    s.path([(252,574),(285,574)],arrow=True)
    # Original facts attach to opposing requirement hypotheses.
    tag(s,328,507,63,'H+',BLUE,'#8CA8BD',size=19)
    tag(s,420,507,63,'H−','#F0E9F5','#B0A0C1',size=19)
    for (xx,yy,fill) in [(345,583,BLUE),(405,612,GREEN),(468,581,PEACH)]:
        sheet(s,xx-16,yy-17,32,39,accent='#91A7B8')
        s.path([(xx,yy-18),(359 if xx<420 else 451,539)],color='#B4A1B8',width=1.5)
    lens(s,429,573,23,NAVY)
    s.check(429,573,TEAL,.65)
    s.path([(514,574),(544,574)],arrow=True)
    monitor(s,566,523,162,102)
    s.rect(609,551,86,17,'#F9E4EA','#F9E4EA',3,stroke=0)
    s.cross(686,560,scale=.55)
    cursor(s,706,605)
    stage_label(s,151,695,'Structure the checks',['Major groups → subgroups','→ individual properties'])
    stage_label(s,404,695,'Ground requirements',['Link claims to sources;','retain uncertain conditions'])
    stage_label(s,650,695,'Locate deviations',['Compare required state','with the actual artifact'])
    s.rect(65,775,685,27,'white','#DBBAC8',13,stroke=1)
    s.text(407,794,'OUTPUT: concrete artifact deviations with traceable evidence',17,anchor='middle',color='#75566A')

    # Right: decision reconstruction, four expert views, and candidate branching.
    for xx in [939,1193,1435]:s.circle(xx,583,86,'#FFFCF6','#FFFCF6',0)
    for yy,title,fill in [(508,'Evidence',BLUE),(553,'Premise',PEACH),(598,'Choice',GREEN)]:
        s.rect(878,yy,122,29,fill,'#B5B2A9',6)
        s.text(939,yy+21,title,18,anchor='middle')
    s.path([(939,537),(939,553)],arrow=True)
    s.path([(939,582),(939,598)],arrow=True)
    s.text(985,573,'?',20,color=AMBER,weight='bold')
    s.path([(1043,574),(1075,574)],arrow=True)
    # Four views surround the disputed premise, rather than four text boxes.
    for xx,yy,label,fill in [(1148,525,'Task',BLUE),(1236,525,'Source',GREEN),
                             (1148,619,'Derive',PEACH),(1236,619,'Execute','#E9E0F3')]:
        s.circle(xx,yy,28,'white','#D4C5AC',1)
        s.robot(xx,yy,.75,fill)
        s.text(xx,yy+43,label,14.5,anchor='middle',color=MUTED)
        s.path([(xx,yy+(23 if yy<570 else -23)),(1193,574)],color='#B9A586',width=1.2)
    s.circle(1193,574,24,'white',VIOLET,2)
    s.text(1193,582,'p?',23,color=VIOLET,anchor='middle',serif=True,italic=True)
    s.path([(1292,574),(1324,574)],arrow=True)
    # Preserve observations while considering alternative premises/actions.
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
    stage_label(s,939,695,'Reconstruct choices',['Observed facts → premise','→ selected action'])
    stage_label(s,1193,695,'Challenge premises',['Four expert perspectives','examine the same evidence'])
    stage_label(s,1435,695,'Explore alternatives',['Revisit excluded choices;','propose testable hypotheses'])
    s.rect(850,775,685,27,'white','#DCC49E',13,stroke=1)
    s.text(1192,794,'OUTPUT: evidence-grounded alternative decisions; unresolved conditions retained',17,anchor='middle',color='#85643F')

    # C: One executable recovery loop; Memory stays an optional side input.
    panel(s,30,844,1540,274,'#EFF6F4','#AEC6C0')
    s.text(53,881,'(c) Turn diagnosis into targeted recovery',28,weight='bold',serif=True)
    s.path([(407,815),(407,833),(20,833),(20,965),(89,965)],arrow=True)
    s.path([(1193,815),(1193,833),(407,833)])
    s.circle(157,961,45,'white',TEAL,2)
    for rr in [28,17,5]:s.circle(157,961,rr,'none',TEAL,1.7)
    s.path([(157,961),(184,935)],color=TEAL,width=3,arrow=True)
    s.text(224,942,'Repair needs',23,serif=True,weight='bold')
    s.text(224,970,'State / method',16.7,color=MUTED)
    s.path([(350,961),(402,961)],arrow=True)
    s.rect(412,922,346,82,'white','#94ACBC',12)
    s.rect(416,926,167,74,BLUE,BLUE,9,stroke=0)
    s.rect(589,926,165,74,PEACH,PEACH,9,stroke=0)
    cursor(s,435,943)
    s.text(502,952,'Direct',23,serif=True,weight='bold',anchor='middle')
    s.text(502,983,'Local action',17,anchor='middle')
    s.path([(609,943),(616,950),(626,937)],'#AA805A',2.5)
    s.path([(611,965),(635,965)],'#AA805A',2.5)
    s.text(674,952,'Skill',23,serif=True,weight='bold',anchor='middle')
    s.text(674,983,'Reliable procedure',16.5,anchor='middle')
    s.path([(758,961),(967,961)],arrow=True)
    s.text(856,939,'Scoped guidance',17,color=MUTED,anchor='middle')
    s.circle(1040,961,48,'white','#91AABC',2)
    s.robot(1040,957,1.7)
    s.text(1040,1036,'Actor executes',20,weight='bold',serif=True,anchor='middle')
    s.path([(1090,961),(1183,961)],arrow=True)
    monitor(s,1190,918,193,108,updated=True)
    cursor(s,1353,1005,TEAL)
    s.path([(1391,961),(1467,961)],arrow=True)
    s.circle(1505,961,29,GREEN,TEAL,2)
    s.check(1505,961,TEAL,1.35)
    s.lines(1505,1011,['Verify actual','state change'],17,gap=22,anchor='middle',color=MUTED)
    tag(s,765,1061,260,'Memory: conditional knowledge',GREEN,'#9BB48D',color='#5F7D52',size=17)
    s.path([(157,1008),(157,1077),(765,1077)],arrow=True,color='#839A8C',dash='5 5')
    s.path([(1025,1077),(1114,1077),(1114,1005),(1070,1005)],arrow=True,color='#839A8C',dash='5 5')
    s.text(449,1101,'Optional knowledge support',16,color=MUTED,anchor='middle')
    s.path([(1534,961),(1550,961),(1550,1103),(1164,1103),(1164,997),(1083,997)],arrow=True,color='#82938B',dash='5 5')
    s.rect(1180,1088,350,27,'#EFF6F4','#EFF6F4',0,stroke=0)
    s.text(1355,1108,'Observe · verify · revise within budget B',16.5,color=MUTED,anchor='middle')
    return s


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    record=export(overview_visual(),'OnlineMAM_Figure1_Overview')
    framework=OUT/'OnlineMAM_Figure3_Method_Framework.pdf'
    if framework.exists():
        writer=PdfWriter()
        writer.append(OUT/'OnlineMAM_Figure1_Overview.pdf');writer.append(framework)
        combined=OUT/'OnlineMAM_Overview_And_Method_Framework.pdf'
        with combined.open('wb') as f:writer.write(f)
        shutil.copy2(combined,ROOT.parent/combined.name)
    caption=('Overview of Online-MAM. (a) Task-level execution and verification can leave both overlooked requirements '
             'and unchallenged decision premises. (b) Two complementary mechanisms investigate these blind spots: '
             'hierarchical evidence inspection structures task checks, grounds requirements in source evidence and '
             'compares them with the artifact; multi-perspective attribution reconstructs decisions, examines their '
             'premises from four perspectives and expands source-grounded alternatives. (c) Diagnosis informs local '
             'actions or procedural Skills, optionally supported by conditional Memory. Actor enacts the intervention; '
             'actual observations support outcome verification and budget-constrained revision. The schematic does not '
             'claim every alternative is correct or every diagnosis requires Memory.\n')
    (OUT/'CAPTION_Figure1_EN.txt').write_text(caption)
    (OUT/'CAPTION_Figure1_中文.txt').write_text('图1：Online-MAM的问题与核心思路。(a) 原有执行—验证循环可能留下两类盲点：具体要求未被检查，以及方案筛选前提未被质疑。(b) 层次化证据检查通过检查树、来源证据与产物对照定位偏差；多视角决策归因通过决策重构、四专家审查与替代假设扩展调查不可靠判断。(c) 两路诊断共同支持Direct或Skill，并按需补充条件化Memory；最终由Actor实际执行并观察核验。图1只呈现机制概念，内部公式、完整证明关系及候选调度细节留在图3。\n')
    (OUT/'Figure1_重绘说明.txt').write_text('本版将原图1的两个案例改成两个机制的图形表达；新增原始执行循环、检查树、来源网络、放大镜、决策链、四专家环绕、替代方案分叉、目标分析、动作指针、程序步骤和GUI状态核验。保留双路径独立输入、修复合流、Memory可选及Actor闭环。图3未改动。原图1及旧合集备份在previous_case_overview/。PDF与SVG保持矢量，所有节点与文字可编辑。\n')
    provenance=json.loads((OUT/'PROVENANCE.json').read_text())
    for i,r in enumerate(provenance['figures']):
        if r['name']==record['name']:provenance['figures'][i]=record
    provenance['figure1_revision']='Problem + graphical mechanism overview; no case walkthrough; Figure3 unchanged.'
    (OUT/'PROVENANCE.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    shutil.copy2(Path(__file__).with_name('onlinemam_hats_style.py'),OUT/'onlinemam_hats_style.py')
    print(OUT/'OnlineMAM_Figure1_Overview.pdf')


if __name__=='__main__':main()
