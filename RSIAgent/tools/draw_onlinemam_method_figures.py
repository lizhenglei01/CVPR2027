"""Original vector overview/framework based on the supplied manuscript.

Style references are inspected local CES/HATS PDFs; no artwork is extracted.
These are method schematics, not a re-run or certification of the paper's code.
"""
from pathlib import Path
from hashlib import sha256
import json
import shutil
import sys
from html import escape

import fitz
from pypdf import PdfWriter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'OnlineMAM_Method_Figures'
INK = '#30353A'
MUTED = '#66727B'
PINK = '#FCE5EA'
PINK_EDGE = '#BF8193'
CREAM = '#FFF0D9'
CREAM_EDGE = '#C6A273'
BLUE = '#DCECF8'
BLUE_EDGE = '#7F9FBA'
GREEN = '#E1EEDB'
GREEN_EDGE = '#8DA382'
PEACH = '#F9DDC5'
SERIF = 'Liberation Serif, Times New Roman, serif'
SANS = 'Liberation Sans, Arial, sans-serif'
FONT_BODY = fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf')
FONT_TITLE = fitz.Font(fontfile='/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf')


class SVG:
    def __init__(self, width, height, title):
        self.w, self.h, self.title = width, height, title
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
                      '<defs><filter id="shadow" x="-10%" y="-10%" width="125%" height="130%"><feDropShadow dx="2" dy="3" stdDeviation="2" flood-color="#333333" flood-opacity="0.10"/></filter>',
                      '<marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L9,4.5 L0,9 Z" fill="#30353A"/></marker>',
                      '<marker id="arrow-muted" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L8,4 L0,8 Z" fill="#77848A"/></marker></defs>',
                      f'<rect width="{width}" height="{height}" fill="white"/>']

    def rect(self, x, y, w, h, fill='white', edge=INK, radius=9, dash=None, shadow=False, stroke=1.5):
        extra = f' stroke-dasharray="{dash}"' if dash else ''
        if shadow:
            extra += ' filter="url(#shadow)"'
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{edge}" stroke-width="{stroke}"{extra}/>')

    def text(self, x, y, text, size=22, color=INK, weight='normal', anchor='start', serif=False, italic=False):
        font = SERIF if serif else SANS
        style = 'italic' if italic else 'normal'
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="{font}" font-size="{size}" font-weight="{weight}" font-style="{style}" text-anchor="{anchor}">{escape(str(text))}</text>')

    def lines(self, x, y, lines, size=22, gap=None, **kwargs):
        gap = gap or size * 1.3
        for i, line in enumerate(lines):
            self.text(x, y + i * gap, line, size, **kwargs)

    def path(self, points, color=INK, width=1.7, arrow=False, dash=None):
        d = ' '.join(('M' if i == 0 else 'L') + f'{p[0]},{p[1]}' for i, p in enumerate(points))
        extra = ' marker-end="url(#arrow)"' if arrow else ''
        if dash:
            extra += f' stroke-dasharray="{dash}"'
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{extra}/>')

    def circle(self, x, y, r, fill='white', edge=INK, width=1.5):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{edge}" stroke-width="{width}"/>')

    def box(self, x, y, w, h, title, lines=(), fill='white', edge=INK, size=22, title_size=None, dash=None, icon=False):
        self.rect(x, y, w, h, fill=fill, edge=edge, dash=dash)
        header_size = min(title_size or size, (w - (67 if icon else 30)) / max(FONT_TITLE.text_length(title, fontsize=1), .1))
        header_y = 22 if h < 70 and lines else 29
        if icon:
            self.robot(x + 26, y + 29, .65)
        self.text(x + (53 if icon else 15), y + header_y, title, size=header_size, weight='bold', serif=True)
        if lines:
            body_size = min(size - 2, (w - 30) / max(FONT_BODY.text_length(line, fontsize=1) for line in lines))
            body_y = 45 if h < 70 else 57
            if len(lines)>1:
                body_size=min(body_size,(h-body_y-7)/(1.3*(len(lines)-1)))
            self.lines(x + 15, y + body_y, lines, size=body_size)

    def robot(self, x, y, scale=1, fill=BLUE):
        self.parts.append(f'<g transform="translate({x},{y}) scale({scale})">')
        self.rect(-17, -15, 34, 27, fill, BLUE_EDGE, 9)
        self.circle(-7, -2, 3, '#5C88A9', '#5C88A9')
        self.circle(7, -2, 3, '#5C88A9', '#5C88A9')
        self.path([(0, -15), (0, -22)], BLUE_EDGE)
        self.circle(0, -25, 3, PEACH, BLUE_EDGE)
        self.path([(-17, -3), (-23, -3), (-23, 4)], BLUE_EDGE)
        self.path([(17, -3), (23, -3), (23, 4)], BLUE_EDGE)
        self.path([(-6, 12), (-6, 18), (6, 18), (6, 12)], BLUE_EDGE)
        self.parts.append('</g>')

    def check(self, x, y, color='#4F8D67', scale=1):
        self.path([(x - 7 * scale, y), (x - 1 * scale, y + 6 * scale), (x + 11 * scale, y - 9 * scale)], color, 3 * scale)

    def cross(self, x, y, color='#C96A78', scale=1):
        self.path([(x-7*scale,y-7*scale),(x+7*scale,y+7*scale)],color,3*scale)
        self.path([(x-7*scale,y+7*scale),(x+7*scale,y-7*scale)],color,3*scale)

    def document(self, x, y, w, h, title, linked=False):
        self.rect(x, y, w, h, '#FFFFFF', BLUE_EDGE, 5)
        self.rect(x + 9, y + 10, w - 18, 10, '#B7CBE0', '#B7CBE0', 1, stroke=0)
        self.text(x + 12, y + 44, title, 18, weight='bold')
        for dy, fraction in [(60,.82),(72,.70),(84,.77)]:
            self.path([(x+12,y+dy),(x+w*fraction,y+dy)], '#C6CFD6', 3)
        self.text(x + 12, y + h - 20, 'Reference title', 16, '#4D81AC')
        self.path([(x+12,y+h-16),(x+w-15,y+h-16)], '#4D81AC', 1)
        if linked:
            self.rect(x+w-35,y+34,21,10,'none','#4E8AA6',5)
            self.rect(x+w-29,y+41,21,10,'none','#4E8AA6',5)
        else:
            self.cross(x+w-23,y+45,scale=.8)

    def finish(self):
        return '\n'.join(self.parts + ['</svg>'])


def overview_case_version():
    s = SVG(1600, 930, 'Online-MAM overview: two diagnostic views and unified recovery')
    s.text(800, 37, 'Online-MAM: Evidence-Grounded Diagnosis and Adaptive Recovery', 32, weight='bold', serif=True, anchor='middle')
    s.rect(30, 65, 1540, 165, '#F5F5F5', '#BEC4C8', 12)
    s.text(50, 95, '(a) Residual errors after an Actor–Verifier run', 25, weight='bold', serif=True)
    s.box(55, 121, 245, 82, 'Task + source assets', ['Instructions and references'], size=22)
    s.path([(300,162),(350,162)],arrow=True)
    s.box(350, 121, 150, 82, 'Actor', ['Execute task'], fill=BLUE, size=23, icon=True)
    s.path([(500,162),(545,162)],arrow=True)
    s.box(545, 121, 180, 82, 'Verifier', ['Inspect result'], fill=GREEN, size=23, icon=True)
    s.path([(725,162),(770,162)],arrow=True)
    s.box(770, 121, 255, 82, 'Artifact Y + history τ', ['Observed task state'],size=22)
    s.path([(1025,162),(1070,162)],arrow=True)
    s.lines(1080, 139, ['Fine-grained requirement omitted', 'Decision premise left unchallenged'], size=21, gap=34)
    s.cross(1530,133,scale=.8);s.cross(1530,168,scale=.8)

    s.text(800, 265, '(b) Two independent and complementary diagnostic views', 27, weight='bold', serif=True, anchor='middle')
    s.rect(30, 285, 755, 300, PINK, PINK_EDGE, 12, shadow=True)
    s.rect(815, 285, 755, 300, CREAM, CREAM_EDGE, 12, shadow=True)
    s.text(50, 321, 'Hierarchical Evidence Inspection', 28, weight='bold', serif=True)
    s.text(835, 321, 'Multi-Perspective Decision Attribution', 28, weight='bold', serif=True)
    s.text(50, 348, 'Compare source-supported requirements with the actual artifact', 19, color=MUTED)
    s.text(835, 348, 'Revisit how observed evidence was turned into a decision', 19, color=MUTED)
    s.document(60, 370, 158, 115, 'Reference slide', linked=True)
    s.path([(222,426),(247,426)],arrow=True)
    s.document(254, 370, 158, 115, 'Edited slide', linked=False)
    s.box(444, 378, 310, 100, 'Inspect the missing property', ['Text looks linked;', 'clickable hyperlink is absent.'], fill='white',size=22)
    s.path([(416,428),(441,428)],arrow=True)
    s.rect(60, 510, 694, 52, '#FFFFFF', PINK_EDGE, 7)
    s.check(81, 538,scale=.8)
    s.text(101, 543, 'T004: localize missing citation links → propose a scoped repair', 19)

    s.rect(845, 373, 695, 40, 'white', '#D7C3A6', 6)
    s.text(1192, 400, 'Task: select a 6-month plan; compare the total 6-month cost', 20, anchor='middle')
    s.box(845, 432, 282, 75, 'Premise to examine', ['Only a fixed six-month product'], fill='#FFF7F7', edge='#CB9AA2',size=21)
    s.text(1102,462,'?',23,color='#C96A78',weight='bold',anchor='middle')
    s.path([(1132,469),(1172,469)],arrow=True)
    s.box(1178, 432, 362, 75, 'Alternative interpretation', ['Monthly service may also qualify.'], fill='#F0F6ED', edge=GREEN_EDGE,size=21)
    s.rect(845, 528, 695, 34, 'white', CREAM_EDGE, 6)
    s.text(1192, 551, 'T020: reconsider excluded plans; preserve unresolved conditions', 19, anchor='middle')

    # Both diagnostic outputs converge; neither path is forced through the other.
    s.path([(408,585),(408,615),(42,615)])
    s.path([(1192,585),(1192,615),(408,615)],width=1.7)
    s.text(800, 609, 'Deviation records / alternative decision hypotheses', 19, color=MUTED, anchor='middle')
    s.rect(30, 645, 1540, 250, '#FFF8EC', CREAM_EDGE, 12, shadow=True)
    s.text(50, 678, '(c) Unified adaptive intervention', 27, weight='bold', serif=True)
    s.box(65, 710, 230, 80, 'Repair-need analysis', ['Target · method · knowledge'],size=22)
    s.box(370, 697, 240, 55, 'Direct', ['Scoped local action'],fill=BLUE,size=21)
    s.box(370, 772, 240, 55, 'Skill', ['Procedure reuse / revision'],fill=PEACH,size=21)
    s.path([(295,750),(335,750),(335,725),(370,725)],arrow=True)
    s.path([(335,750),(335,799),(370,799)],arrow=True)
    s.path([(610,725),(850,725),(850,750),(900,750)],arrow=True)
    s.path([(610,799),(850,799),(850,750)])
    s.box(650, 830, 230, 47, 'Memory (optional)',fill=GREEN,edge=GREEN_EDGE,size=21,dash='6 4')
    s.path([(180,790),(180,853),(650,853)],arrow=True,dash='6 4',color='#77848A')
    s.box(900, 714, 190, 74, 'Actor', ['Apply intervention'],fill=BLUE,size=23,icon=True)
    s.path([(880,853),(995,853),(995,788)],arrow=True,dash='6 4',color='#77848A')
    s.path([(1090,750),(1188,750)],arrow=True)
    s.box(1195, 714, 330, 74, 'Observe and verify', ['Actual state change · task constraints'],fill='white',size=22)
    s.path([(1360,788),(1360,853),(1118,853),(1118,773),(1090,773)],arrow=True,dash='6 4')
    s.text(1227, 880, 'Feedback-driven revision within budget B', 18, color=MUTED, anchor='middle')
    s.path([(42,615),(42,750),(65,750)],arrow=True)
    s.text(800, 919, 'Two diagnostic views, one executable recovery loop · No base-model parameter updates', 18, color=MUTED,anchor='middle')
    return s


def overview():
    from redraw_onlinemam_overview_visual import overview_visual
    return overview_visual()


def framework():
    s = SVG(1800, 1125, 'Online-MAM detailed framework')
    s.text(900, 39, 'Online-MAM Framework', 34, weight='bold', serif=True, anchor='middle')
    s.rect(30, 65, 1740, 95, '#F5F7F8', '#AAB7BF', 10)
    for x, title, detail in [(55,'Instruction I','Goals and operation permissions'),
                             (400,'Original assets A','Reference facts and structure'),
                             (745,'Execution history τ','Actor actions + Verifier records'),
                             (1090,'Artifact Y','Actual final-state observations'),
                             (1435,'Budget B','Remaining execution resources')]:
        s.box(x, 84, 310, 57, title,fill='white',edge='#B6C1C8',size=22)
        s.text(x+155, 153, detail, 16, color=MUTED, anchor='middle')
    s.path([(455,160),(455,194)],arrow=True)
    s.path([(1335,160),(1335,194)],arrow=True)

    s.rect(30, 195, 840, 450, PINK, PINK_EDGE, 12, shadow=True)
    s.rect(900, 195, 870, 450, CREAM, CREAM_EDGE, 12, shadow=True)
    s.text(50, 230, '(a) Hierarchical Evidence Inspection', 27, weight='bold', serif=True)
    s.text(920, 230, '(b) Multi-Perspective Decision Attribution', 27, weight='bold', serif=True)

    # Hierarchy -> competing hypotheses and proof dependency -> comparison.
    s.box(55, 255, 235, 220, 'Scope-constrained checks', ['Object · operation · range'],size=22)
    for x,y,w,h,t,fill in [(86,330,172,32,'Major group D',BLUE),
                           (100,380,145,30,'Subgroup u',GREEN),
                           (65,431,100,29,'Check c₁','white'),(181,431,100,29,'Check c₂','white')]:
        s.rect(x,y,w,h,fill,'#9AA6AF',5)
        s.text(x+w/2,y+21,t,18,anchor='middle')
    s.path([(172,362),(172,380)],arrow=True)
    s.path([(172,410),(172,420),(115,420),(115,431)],arrow=True)
    s.path([(172,420),(231,420),(231,431)],arrow=True)
    s.path([(290,365),(319,365)],arrow=True)
    s.rect(320,255,300,220,'white',PINK_EDGE,9)
    s.text(470,284,'Competing requirements',23,anchor='middle',serif=True,weight='bold')
    s.rect(335,300,123,31,BLUE,BLUE_EDGE,5);s.text(396,322,'H+: require',18,anchor='middle')
    s.rect(480,300,125,31,'#F5F0F3','#B3A0AA',5);s.text(542,322,'H−: not require',18,anchor='middle')
    for xx in [354,424,573]:
        s.circle(xx,357,17,'#F6F7F9','#9AA6AF')
    for xx,label in [(354,'e₁'),(424,'e₂'),(573,'e₃')]:s.text(xx,363,label,17,anchor='middle')
    s.rect(359,391,60,28,PEACH,CREAM_EDGE,5);s.text(389,411,'AND',17,anchor='middle')
    s.rect(460,434,60,28,GREEN,GREEN_EDGE,5);s.text(490,454,'OR',17,anchor='middle')
    s.path([(354,374),(354,380),(375,380),(375,391)],arrow=True)
    s.path([(424,374),(424,380),(404,380),(404,391)],arrow=True)
    s.path([(419,405),(450,405),(450,448),(460,448)],arrow=True)
    s.path([(573,374),(573,448),(520,448)],arrow=True)
    s.text(470,492,'Sself = maxP [α(P) · minₑ w(e)]',18,anchor='middle',italic=True)
    s.path([(620,365),(649,365)],arrow=True)
    s.box(650,255,195,220,'Artifact comparison',[],size=22)
    s.rect(672,316,150,42,GREEN,GREEN_EDGE,5);s.text(747,343,'Required state y*',17,anchor='middle')
    s.rect(672,381,150,42,BLUE,BLUE_EDGE,5);s.text(747,408,'Actual state ŷ',17,anchor='middle')
    s.path([(747,358),(747,381)],arrow=True)
    s.text(747,453,'Locate the deviation',17,anchor='middle')
    s.rect(55,515,565,108,'#FEF8FA','#CF9DAB',8,dash='6 4')
    s.text(70,541,'Contextual relation support',22,serif=True,weight='bold')
    s.rect(80,565,152,31,'white','#A1AFBA',5);s.text(156,586,'Related check',17,anchor='middle')
    s.rect(367,565,224,31,'white','#A1AFBA',5);s.text(479,586,'Target hypothesis',17,anchor='middle')
    s.path([(232,580),(367,580)],arrow=True);s.text(299,568,'× 0.5',17,anchor='middle')
    s.text(338,612,'Shared context + aligned judgment + deduplication',16,anchor='middle',color=MUTED)
    s.path([(470,515),(470,501)],arrow=True,dash='5 4')
    s.text(747,516,'S = min(1, Sself + Srel)',17,anchor='middle',italic=True)
    s.box(650,540,195,52,'Deviations Rreq',fill=GREEN,edge=GREEN_EDGE,size=21)
    s.path([(747,475),(747,481),(638,481),(638,532),(747,532),(747,540)],arrow=True)
    s.rect(650,604,195,25,'#F4F3F4','#B4A8AE',5,dash='4 3')
    s.text(747,622,'Retain UNKNOWN',16,anchor='middle',color=MUTED)

    # Reconstructed choice and four independent expert perspectives.
    s.box(925,255,255,350,'Key decision reconstruction',[],size=22)
    for yy,title,detail,fill in [(310,'Observed evidence E','Source facts and observations',BLUE),
                                 (383,'Original premise p','Rule used to filter alternatives',PEACH),
                                 (456,'Candidate filtering','Retained / excluded plans','white'),
                                 (529,'Chosen plan → result','Action and observed effect',GREEN)]:
        s.rect(944,yy,218,54,fill,'#AAB3B7',5)
        s.text(1053,yy+23,title,19,weight='bold',anchor='middle',serif=True)
        s.text(1053,yy+44,detail,14.5,anchor='middle',color=MUTED)
    for yy in [364,437,510]:s.path([(1053,yy),(1053,yy+19)],arrow=True)
    s.path([(1180,404),(1208,404)],arrow=True)
    for x,y,title,detail in [(1210,255,'Requirements','Task interpretation / premise'),
                              (1485,255,'Correspondence','Source-to-object mapping'),
                              (1210,335,'Derivation','Observation-to-answer reasoning'),
                              (1485,335,'Execution','Action-to-state realization')]:
        s.box(x,y,260,66,title,[],fill=BLUE,edge=BLUE_EDGE,size=22,icon=True)
        s.text(x+130,y+53,detail,15,anchor='middle')
    s.path([(1340,401),(1340,419),(1475,419),(1475,440)],arrow=True)
    s.path([(1615,401),(1615,419),(1475,419)])
    s.path([(1340,321),(1340,328),(1757,328),(1757,419),(1615,419)])
    s.path([(1615,321),(1615,328)])
    s.box(1210,440,535,69,'Alternative premises and decisions',
          ['Source quotes · unknown conditions · validation plans'],size=23)
    s.path([(1475,509),(1475,531)],arrow=True)
    s.box(1210,535,535,67,'Candidate admission and scheduling',
          ['Quote binding · deduplication · previous trial history'],fill='#F4F7F1',edge=GREEN_EDGE,size=23)
    s.text(1475,625,'Rdec: supported findings + unresolved testable alternatives',18,anchor='middle')

    # A shared candidate bus feeds intervention; path B is not a fallback box.
    s.path([(845,566),(858,566),(858,675),(50,675)])
    s.path([(1475,632),(1475,675),(858,675)])
    s.text(930,702,'Shared repair candidates z',20,color=MUTED,anchor='middle')
    s.rect(30,720,1740,330,'#F4F7FA','#96ACBD',12,shadow=True)
    s.text(60,757,'(c) Root-Cause-Conditioned Adaptive Intervention',28,weight='bold',serif=True)
    s.box(70,800,290,120,'Repair-need analysis',
          ['Target state / execution method', 'Knowledge distinction / budget'],size=23)
    s.rect(70,955,250,50,'#F1F1F2','#A6ABB0',8,dash='6 4')
    s.text(195,986,'Defer if not executable',20,anchor='middle')
    s.path([(195,920),(195,955)],arrow=True,dash='5 4')
    s.box(430,790,285,88,'Direct: local action',
          ['Target + change + invariants', 'Observable effect check'],fill=BLUE,edge=BLUE_EDGE,size=22)
    s.path([(360,850),(394,850),(394,835),(430,835)],arrow=True)
    s.path([(394,850),(394,956),(430,956)],arrow=True)
    s.rect(430,900,560,110,PEACH,CREAM_EDGE,8)
    s.text(447,928,'Skill: reusable procedure',24,weight='bold',serif=True)
    for x,title in [(447,'Match / reuse'),(630,'Analyze issues'),(813,'Refine / create')]:
        s.rect(x,946,160,42,'white','#B7A79A',5)
        s.text(x+80,973,title,18,anchor='middle')
    s.path([(607,967),(628,967)],arrow=True);s.path([(790,967),(811,967)],arrow=True)
    s.path([(715,835),(879,835)],arrow=True)
    s.path([(990,956),(1005,956),(1005,875)],arrow=True)
    s.box(880,805,260,70,'Admission checks',
          ['Sources · scope · budget'],fill='white',edge='#9AAEBB',size=23)
    s.path([(1140,840),(1208,840)],arrow=True)
    s.box(1210,805,230,70,'Actor execution',
          ['Interact with the actual GUI'],fill=BLUE,edge=BLUE_EDGE,size=23,icon=True)
    s.path([(1440,840),(1478,840)],arrow=True)
    s.box(1480,805,260,70,'Outcome verification',
          ['Check state and constraints'],fill=GREEN,edge=GREEN_EDGE,size=23)
    s.box(1030,919,350,91,'Memory (optional)',
          ['Contrast premises → conditional rule', 'Applicability + boundary + sources'],fill=GREEN,edge=GREEN_EDGE,size=22,dash='6 4')
    s.path([(360,898),(378,898),(378,1027),(1012,1027),(1012,965),(1030,965)],arrow=True,dash='6 4',color='#77848A')
    s.path([(1325,919),(1325,875)],arrow=True,dash='6 4',color='#77848A')
    s.path([(50,675),(50,850),(70,850)],arrow=True)
    # New observations return to the shared evidence input, within budget.
    s.path([(1740,840),(1787,840),(1787,1074),(13,1074),(13,110),(30,110)],arrow=True,dash='7 5',color='#77848A')
    s.rect(597,1058,625,30,'white','white',0,stroke=0)
    s.text(910,1080,'New observations and execution feedback → revise within budget B',19,anchor='middle',color=MUTED)
    s.text(900,1111,'Solid arrows: task / execution flow    Dashed arrows: optional knowledge or feedback    All repairs are enacted by Actor',17,anchor='middle',color=MUTED)
    return s


def export(svg, stem):
    path = OUT / f'{stem}.svg'
    path.write_text(svg.finish(), encoding='utf-8')
    # CairoSVG respects editable SVG arrow markers and dashed optional routes.
    try:
        import cairosvg
    except ImportError:
        sys.path.insert(0, '/tmp/onlinemam_vector_renderer')
        import cairosvg
    cairosvg.svg2pdf(url=str(path), write_to=str(OUT / f'{stem}.pdf'))
    pdf = fitz.open(OUT / f'{stem}.pdf')
    page = pdf[0]
    zoom = 2200 / page.rect.width
    page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).save(OUT / f'{stem}.png')
    for ext in ['svg','pdf','png']:
        shutil.copy2(OUT / f'{stem}.{ext}', ROOT.parent / f'{stem}.{ext}')
    return {'name':stem, 'width':svg.w,'height':svg.h,
            'sha256':{ext:sha256((OUT/f'{stem}.{ext}').read_bytes()).hexdigest() for ext in ['svg','pdf','png']}}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[export(overview(),'OnlineMAM_Figure1_Overview'),
             export(framework(),'OnlineMAM_Figure3_Method_Framework')]
    combined=OUT/'OnlineMAM_Overview_And_Method_Framework.pdf'
    writer=PdfWriter()
    for record in records:writer.append(OUT/(record['name']+'.pdf'))
    with combined.open('wb') as f:writer.write(f)
    shutil.copy2(combined,ROOT.parent/combined.name)
    reference_names=[
        'Deng_Training_High-Level_Schedulers_with_Execution-Feedback_Reinforcement_Learning_for_Long-Horizon_GUI_CVPR_2026_paper.pdf',
        'Shao_HATS_Hardness-Aware_Trajectory_Synthesis_for_GUI_Agents_CVPR_2026_paper.pdf']
    references=[{'path':str(Path('/home/lzl/下载')/n), 'sha256':sha256((Path('/home/lzl/下载')/n).read_bytes()).hexdigest(),
                 'inspected_pages': [1,4] if n.startswith('Deng') else [1,3]} for n in reference_names]
    text='''Online-MAM：论文图1与图3

图1 OnlineMAM_Figure1_Overview：问题与核心机制概览。上部展示执行—验证后的两类盲点；中部以检查树、来源证据网络、产物对照，以及决策链、四专家审查、替代方案分叉表达两条独立机制；下部展示Direct或Skill、可选Memory以及Actor实际执行核验。内部公式和具体调度步骤留给图3。

图3 OnlineMAM_Figure3_Method_Framework：方法框架。共同输入分发给层次化证据检查与多视角决策归因。前者展开范围约束检查树、正反假设、AND/OR证明、情境补充和产物对照；后者展开决策重构、四专家、替代假设与候选核验调度；两种记录汇入统一干预生成和Actor反馈闭环。

样式参考：CES图1/图3与HATS图1/图3。参考浅色分区、圆角边框、模块化箭头、示例与抽象流程结合；所有图形、图标与布局由本脚本原创绘制，没有复制参考论文的截图或插画。

图件依据本轮提供的论文方法草稿绘制，不重新运行模型、Actor或评分器，也不把设计图等同于已经完成的统一协议实验。

正文公式排版纠正：图中0.5使用乘法，而非稿件误排的逗号；综合分按照用户稿件相加并截断为1，且要求去重。注意此前核对的历史评分代码采用max，图中的相加为论文设计表达，历史实验未据此重算。Memory独立可选的支路也遵循本轮论文描述，而不是声称所有旧实验都按该方式调度。

T020图示中的月付资格使用may（可能），不将待验证解释画成已证明规则。图中未使用修复后评分作为诊断输入。保留UNKNOWN；来源引用检查不自动证明关系语义。

所有SVG文字可编辑；PDF为矢量；PNG用于预览。可将SVG导入Inkscape或Illustrator调整。建议图1用于Introduction概览，图3跨双栏放入Method。各自的PDF/SVG/PNG也已复制到/mnt/docker_disk/tmp/data。
'''
    (OUT/'图件说明与图注.txt').write_text(text)
    (OUT/'CAPTION_Figure1_EN.txt').write_text('Overview of Online-MAM. Residual failures after an Actor–Verifier run are investigated from two complementary views: source-grounded requirements and historical decisions. Hierarchical inspection structures checks, grounds requirements in source evidence and compares them with the artifact. Multi-perspective attribution reconstructs decisions, examines premises and explores testable alternatives. Their outputs drive scoped actions or procedural Skills, optionally supported by conditional Memory. Actor enacts the intervention and actual observations support verification and budget-constrained revision.\n')
    (OUT/'CAPTION_Figure3_EN.txt').write_text('Method framework of Online-MAM. Shared task evidence feeds two independent diagnostic modules. Hierarchical inspection generates scope-constrained checks, evaluates competing requirements with proof and contextual graphs, and compares supported requirements with the artifact. Decision attribution reconstructs evidence-to-choice relations and expands alternatives through four perspectives. Candidate checks and scheduling precede adaptive intervention. Direct instructions and Skills specify execution; optional Memory supplies conditional knowledge. Actor interacts with the environment, and new observations feed budget-constrained verification and revision.\n')
    (OUT/'PROVENANCE.json').write_text(json.dumps({'reference_papers':references,'figures':records,
        'basis':'User-supplied manuscript schematic; not an experiment rerun',
        'diagram_fusion':'deduplicated additive capped at 1; paper design',
        'historical_scoring_code_uses_max':True,'historical_results_recomputed':False,
        'independent_optional_memory':'paper design; not a universal old-run behavior',
        'model_calls':0,'actor_calls':0,'evaluator_calls':0},ensure_ascii=False,indent=2)+'\n')
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    for record in records:
        doc=fitz.open(OUT/(record['name']+'.pdf'))
        print(record['name'],'PDF pages',len(doc),'raster images',len(doc[0].get_images()))
    print(OUT)


if __name__=='__main__':main()
