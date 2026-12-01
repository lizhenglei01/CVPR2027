"""Editable contextual relation diagrams based on the author's T008 graph.

Dashed links are candidate inferences. Expense categories are observed values,
never independently validated reference labels or scores.
"""
from pathlib import Path
from hashlib import sha256
import json
import shutil

import fitz

from draw_onlinemam_method_with_assets import Figure
from draw_onlinemam_method_figures import OUT, ROOT, export
from onlinemam_hats_style import HATSSVG, BLUE, CREAM, PURPLE

SOURCE = ROOT.parent/'T008_证据关系图_核心结构_20261029.png'
PROOF_EDGE = '#8052A6'
CONTEXT_EDGE = '#237F79'


def typed_edge(s,points,kind,role):
    """Keep proof dependencies and contextual links visually distinct."""
    if not getattr(s,'_typed_evidence_markers',False):
        for name,color in [('proof',PROOF_EDGE),('context',CONTEXT_EDGE)]:
            s.parts.append(f'<defs><marker id="evidence-{name}-arrow" markerWidth="11" markerHeight="10" '
                f'refX="10" refY="5" orient="auto" markerUnits="userSpaceOnUse">'
                f'<path d="M0,0 L11,5 L0,10 Z" fill="{color}"/></marker></defs>')
        s._typed_evidence_markers=True
        s.evidence_edge_records=[]
    color=PROOF_EDGE if kind=='proof' else CONTEXT_EDGE
    s.path(points,arrow=True,dash=None if kind=='proof' else '6 5')
    s.parts[-1]=s.parts[-1].replace('stroke="#171717"',f'stroke="{color}"')\
        .replace('stroke-width="2.2"','stroke-width="2.8"')\
        .replace('url(#hats-arrow)',f'url(#evidence-{kind}-arrow)')
    s.evidence_edge_records.append({'kind':kind,'role':role,'points':points,
                                   'color':color,'style':'solid' if kind=='proof' else 'dashed'})


def compact_context_graph(s):
    """Two edge types in one visual; graph names classify edges, not leaves."""
    s.rect(520,423,570,234,'#F9F7FC','#171717',9)
    s.text(804,447,'Evidence Reasoning and Propagation',22,weight='bold',anchor='middle')
    s.rect(679,458,250,32,CREAM,'#171717',7)
    s.text(804,481,'Same trip (inferred)',22,anchor='middle')
    for x,w,label in [(545,160,'NeurIPS'),(909,168,'Stanford talk')]:
        s.rect(x,498,w,28,CREAM,'#171717',7)
        s.text(x+w/2,520,label,20,anchor='middle')
    for x,head in [(524,'Registration'),(719,'Return airfare'),(910,'Menlo Park stay')]:
        w=167 if x==910 else 171
        s.rect(x,552,w,38,BLUE,'#171717',7)
        s.text(x+w/2,577,head,20,anchor='middle')
    # Render arrows over offset shadows so dependency heads remain visible.
    typed_edge(s,[(610,552),(625,526)],'proof','Registration → NeurIPS')
    typed_edge(s,[(1000,552),(998,526)],'proof','Menlo Park stay → Stanford talk')
    typed_edge(s,[(804,552),(804,490)],'context','Return airfare → Same trip')
    typed_edge(s,[(625,498),(754,490)],'context','NeurIPS → Same trip')
    typed_edge(s,[(998,498),(854,490)],'context','Stanford talk → Same trip')
    # Reciprocal arrows indicate possible eligible support in either direction,
    # not automatic equality of classifications or recursive score amplification.
    for a,b in [(700,714),(894,906)]:
        typed_edge(s,[(a,563),(b,563)],'context','Eligible cross-check evidence transfer')
        typed_edge(s,[(b,580),(a,580)],'context','Eligible cross-check evidence transfer')
    # Both color and line style identify the two structures unambiguously.
    s.path([(538,613),(572,613)],color=PROOF_EDGE,width=2.8)
    s.text(582,619,'AND–OR Proof Graph',19,color=PROOF_EDGE)
    s.path([(798,613),(832,613)],color=CONTEXT_EDGE,width=2.8,dash='6 5')
    s.text(842,619,'Contextual Relation Graph',19,color=CONTEXT_EDGE)
    s.text(804,646,'Eligible evidence transfer between checks',20,anchor='middle',weight='bold')


def appendix_graph():
    s=Figure()
    HATSSVG.__init__(s,1800,1000,'T008: candidate expense–activity–trip relations')
    s.image_records=[];s.bounds=[];s.image_index=0
    s.text(900,55,'T008: Candidate Expense–Activity–Trip Relations',36,anchor='middle',weight='bold')
    s.text(900,94,'Dashed edges: inferred contextual links. Expense labels: archived observations, not verified correct categories.',24,anchor='middle')
    s.text(900,130,'A shared trip alone does not establish a common expense category or authorize evidence transfer.',23,anchor='middle',italic=True)

    # Hierarchy follows the supplied original, with classification observations
    # checked against the saved pre-repair report rather than inferred from score.
    for pts in [
        [(330,350),(760,262)],[(810,350),(870,262)],
        [(170,515),(690,246)],[(860,515),(960,262)],
        [(1210,425),(1020,262)],[(1585,425),(1085,246)],
        [(170,515),(330,402)],[(860,515),(810,402)],
        [(170,515),(505,429),(710,402)],
        [(160,770),(170,571)],[(515,770),(810,402)],
        [(870,770),(860,571)],[(1225,770),(1210,481)],[(1580,770),(1585,481)],
    ]:
        s.path(pts,arrow=True,dash='6 5')
    s.rect(665,205,470,57,CREAM,'#171717',10)
    s.text(900,241,'One complete business trip (inferred)',28,anchor='middle')
    s.rect(35,198,480,82,PURPLE,'#171717',10)
    s.text(275,230,'Rule applicability / scope: UNKNOWN',25,anchor='middle',weight='bold')
    s.text(275,259,'Requires an independent evidence check.',23,anchor='middle')

    for x,y,w,h,lines in [
        (180,350,300,52,['Stanford research talk']),
        (670,350,280,52,['NeurIPS conference']),
        (20,515,300,56,['Menlo Park stay']),
        (710,515,300,56,['San Diego stay']),
        (1050,425,320,56,['Outbound: HKG → LAX']),
        (1420,425,330,56,['Return: SFO → HKG']),
    ]:
        s.rect(x,y,w,h,CREAM,'#171717',10)
        s.text(x+w/2,y+35,lines[0],26,anchor='middle')
    s.rect(330,441,230,33,'white','none',0,stroke=0)
    s.text(445,464,'Temporal association',22,anchor='middle',italic=True)

    s.rect(15,750,1765,143,'white','#697C83',13,dash='6 5')
    for x,title,category in [
        (20,'Menlo Park allowance','Travelling'),
        (375,'NeurIPS registration','Conference'),
        (730,'San Diego allowance','Conference'),
        (1085,'Outbound airfare','Conference'),
        (1440,'Return airfare','Travelling'),
    ]:
        s.rect(x,770,290,76,BLUE,'#171717',10)
        s.text(x+145,799,title,25,anchor='middle')
        s.text(x+145,829,'observed: '+category,24,anchor='middle')
    s.text(900,878,'Five independent expense items on the same submitted report',26,anchor='middle')
    s.text(900,941,'Observed “Conference” entries do not constitute verified reference evidence.',25,anchor='middle',weight='bold')
    s.text(900,976,'Evidence transmission is conditional on contextual alignment, an independently supported premise and the rule-scope check.',23,anchor='middle')
    return s


def export_context_appendix():
    s=appendix_graph()
    record=export(s,'Appendix_T008_Context_Relation_Graph')
    original=OUT/'Appendix_T008_Context_Relation_Original.png'
    shutil.copy2(SOURCE,original)
    doc=fitz.open();page=doc.new_page(width=1200,height=720)
    page.insert_image(page.rect,filename=str(SOURCE),keep_proportion=True)
    doc.save(OUT/'Appendix_T008_Context_Relation_Original.pdf',deflate=True,garbage=4)
    archive=ROOT/'runtime_runs/t008_actor_category_repair_20261031/restored_workspace_before_actor.json'
    r=json.loads(archive.read_text())['submitted_expense_reports'][0]
    expected=[r['perDiemLines']['2']['expenseType'],r['lines']['1']['expenseType'],
              r['perDiemLines']['1']['expenseType'],r['lines']['2']['expenseType'],r['lines']['3']['expenseType']]
    assert [v.split(' - ')[0] for v in expected]==['Travelling','Conference','Conference','Conference','Travelling']
    audit={'source_graph':str(SOURCE),'source_sha256':sha256(SOURCE.read_bytes()).hexdigest(),
        'original_copy_exact':sha256(original.read_bytes()).hexdigest()==sha256(SOURCE.read_bytes()).hexdigest(),
        'redraw':record,'observation_source':str(archive),'five_observed_categories_verified':True,
        'scope_status':'UNKNOWN in the supplied source graph; not converted into a verified global classification rule.',
        'semantics':'Dashed links are inferred. Observed category labels are not valid evidence for their own correctness. No support score is assigned to these reference labels.',
        'main_figure':'Solid purple proof-dependency edges connect Registration–NeurIPS and Menlo Park stay–Stanford talk. Dashed teal contextual edges connect NeurIPS, Stanford talk and Return airfare with the shared inferred trip, and indicate eligible transfer between check leaves. The two graph names label edge types, not leaf nodes. Arrows do not imply equal categories or iterative score amplification.',
        'actor_calls':0,'model_calls':0,'evaluator_calls':0}
    (OUT/'T008_CONTEXT_GRAPH_PROVENANCE.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    return audit
