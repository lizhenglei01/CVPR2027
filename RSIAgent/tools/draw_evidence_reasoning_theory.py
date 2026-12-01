"""Vector Method figure for Sections 3.4.1--3.4.2, with requested additive fusion.

This is a schematic, not a newly observed task result. No model/evaluator runs.
Proof and transfer eligibility follow existing code. Additive final fusion is
the user's revised design; the archived scorer still uses max, not this sum.
"""
from hashlib import sha256
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Ellipse, PathPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
OUT = ROOT / "runtime_runs/evidence_reasoning_theory_20261105"
INK = "#2B3442"
BLUE = "#4879A3"
BLUE_LIGHT = "#E9F1F8"
GREEN = "#488579"
GREEN_LIGHT = "#E7F1ED"
PURPLE = "#76648F"
PURPLE_LIGHT = "#EEEAF4"
ORANGE = "#C78E55"
ORANGE_LIGHT = "#FAEEDC"
GRAY = "#818A94"


def box(ax, cx, cy, width, height, label, fill=BLUE_LIGHT, edge=BLUE,
        size=6.7, weight="normal", radius=.8):
    patch = FancyBboxPatch((cx-width/2, cy-height/2), width, height,
                           boxstyle=f"round,pad=0.08,rounding_size={radius}",
                           linewidth=.72, edgecolor=edge, facecolor=fill, zorder=3)
    ax.add_patch(patch)
    ax.text(cx, cy, label, ha="center", va="center", fontsize=size,
            color=INK, fontweight=weight, linespacing=1.25, zorder=4)
    return patch


def arrow(ax, start, end, color=GRAY, dashed=False, width=.85, size=6, zorder=2):
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=size,
                            linewidth=width, color=color, shrinkA=0, shrinkB=0,
                            linestyle=(0, (3, 2)) if dashed else "solid", zorder=zorder)
    ax.add_patch(patch)


def route(ax, points, color, width=.85, dashed=False):
    path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO]*(len(points)-1))
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, linewidth=width,
                           linestyle=(0, (3, 2)) if dashed else "solid", zorder=2))
    arrow(ax, points[-2], points[-1], color=color, dashed=dashed, width=width)


def gate(ax, x, y, text, kind="AND", scale=1):
    if kind == "AND":
        points = [(x-3.7*scale,y), (x-2.7*scale,y+2*scale), (x+2.7*scale,y+2*scale),
                  (x+3.7*scale,y), (x+2.7*scale,y-2*scale), (x-2.7*scale,y-2*scale)]
    else:
        points = [(x-3.1*scale,y), (x,y+2.25*scale),
                  (x+3.1*scale,y), (x,y-2.25*scale)]
    ax.add_patch(Polygon(points, closed=True, facecolor=ORANGE_LIGHT, edgecolor=ORANGE,
                         linewidth=.72, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=6.3,
            fontweight="bold", color="#805B32", zorder=4)


def panel(ax, left, right, title, subtitle):
    ax.add_patch(FancyBboxPatch((left, 9.2), right-left, 40.8,
                                boxstyle="round,pad=0,rounding_size=1.1",
                                facecolor="#FDFDFE", edgecolor="#DCE1E7", linewidth=.6, zorder=0))
    ax.text((left+right)/2, 55.2, title, ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=INK)
    ax.text((left+right)/2, 52.5, subtitle, ha="center", va="center", fontsize=6.1, color=GRAY)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["DejaVu Sans"],
                         "font.size":6.7, "mathtext.fontset":"dejavusans",
                         "pdf.fonttype":42, "svg.fonttype":"none", "savefig.facecolor":"white"})
    fig = plt.figure(figsize=(6.875, 3.75))
    ax = fig.add_axes([.006,.006,.988,.988])
    ax.set(xlim=(0,100), ylim=(0,59))
    ax.axis("off")
    panel(ax,.8,39.5,"(a) AND / OR proof graph", "Logical dependence within a hypothesis")
    panel(ax,42,76.4,"(b) Contextual relation graph", "Relations across comparable judgments")
    panel(ax,80.3,99.2,"(c) Integration", "For the same target hypothesis")

    # (a) Necessary premises feed an AND proof; alternative complete proofs
    # feed OR. This conceptual drawing does not assert actual task facts.
    box(ax,7.2,44.1,10.5,6.8,"Rule $e_1$\n$w(e_1)$",size=6.6)
    box(ax,19.4,44.1,10.5,6.8,"Fact $e_2$\n$w(e_2)$",size=6.6)
    box(ax,32.0,44.1,10.5,6.8,"Other basis\n"+r"$e_3,\ldots$",size=6.4)
    gate(ax,13.3,35.8,"AND")
    arrow(ax,(7.2,40.7),(11.3,37.8),BLUE)
    arrow(ax,(19.4,40.7),(15.3,37.8),BLUE)
    box(ax,13.3,30.7,16.6,4.7,"Complete proof $P_1$",fill=ORANGE_LIGHT,edge=ORANGE,size=6.3)
    arrow(ax,(13.3,33.8),(13.3,33.1),ORANGE)
    box(ax,32.0,30.7,12.7,4.7,"Alternative $P_2$",fill=ORANGE_LIGHT,edge=ORANGE,size=6.0)
    arrow(ax,(32.0,40.7),(32.0,33.1),BLUE)
    ax.text(20.2,25.5,r"$s(P_j)=\alpha(P_j)\,\min_{e\in E_j}w(e)$",
            ha="center",va="center",fontsize=7.15,color=INK,
            bbox={"facecolor":"#FDFDFE","edgecolor":"none","pad":1.5},zorder=5)
    gate(ax,20.0,20.5,"OR",kind="OR")
    route(ax,[(13.3,28.3),(7.4,28.3),(7.4,20.5),(16.8,20.5)],ORANGE)
    route(ax,[(32.0,28.3),(35.7,28.3),(35.7,20.5),(23.2,20.5)],ORANGE)
    box(ax,20.0,14.0,35.7,5.1,r"$S_{\mathrm{self}}(h)=\max_j\ s(P_j)$",
        fill=BLUE_LIGHT,edge=BLUE,size=7.1)
    arrow(ax,(20.0,18.2),(20.0,16.6),ORANGE)
    ax.text(20.0,10.25,"Missing necessary premise: discard that proof.",
            ha="center",va="center",fontsize=5.5,color=GRAY)

    # (b) Association edges and support transfer have distinct visual encodings.
    ax.add_patch(Ellipse((59.2,44.0),28.6,6.5,facecolor=GREEN_LIGHT,
                         edgecolor=GREEN,linewidth=.8,zorder=3))
    ax.text(59.2,44.0,"Shared event / reference\n(e.g., one trip)",ha="center",va="center",
            fontsize=6.7,color=INK,linespacing=1.25,zorder=4)
    box(ax,49.1,33.5,11.7,9.3,"Donor A\nOwn proof\n"+r"$w=\alpha=1$",fill=GREEN_LIGHT,edge=GREEN,size=6.3)
    box(ax,68.2,33.5,12.6,9.3,"Target B\nNo strong\nown proof",fill=PURPLE_LIGHT,edge=PURPLE,size=6.2)
    arrow(ax,(53.2,40.8),(49.1,38.2),GREEN,dashed=True)
    arrow(ax,(65.1,40.8),(68.2,38.2),GREEN,dashed=True)
    arrow(ax,(55.1,33.5),(61.8,33.5),ORANGE,dashed=True,width=1.0,size=6.4,zorder=5)
    ax.text(58.5,36.0,r"$\times\,0.5$",ha="center",va="center",fontsize=6.6,color="#A36C35",zorder=5)
    ax.text(58.4,31.0,"one hop",ha="center",va="center",fontsize=5.3,color="#A36C35")
    ax.text(59.1,25.0,"Transfer only if:",ha="center",va="center",fontsize=6.1,fontweight="bold",color=GREEN)
    ax.text(59.1,21.4,"Same judgment; aligned hypotheses\nRelevant shared context; source-bound proof\nOriginal (1,1) proof only; no recursion",
            ha="center",va="center",fontsize=5.65,linespacing=1.5,color=INK,
            bbox={"facecolor":"#FDFDFE","edgecolor":"none","pad":.3},zorder=4)
    box(ax,59.1,14.0,30.6,5.1,
        r"$S_{\mathrm{rel}}(h_B)=\max_A\,[0.5\,s(P_A)]$",
        fill=GREEN_LIGHT,edge=GREEN,size=6.55)
    route(ax,[(74.6,29.0),(75.3,29.0),(75.3,17.0),(68.1,17.0),(68.1,16.6)],GREEN,dashed=True,width=.7)
    ax.text(59.2,10.25,"Shared context alone does not imply the same class.",
            ha="center",va="center",fontsize=5.15,color=GRAY)

    # Separate, explicitly routed outputs prevent conflating proof and context
    # edges. Blue travels through the top gutter; green through the right gutter.
    route(ax,[(37.9,14.0),(40.5,14.0),(40.5,50.7),(78.6,50.7),(78.6,42.4),(81.7,42.4)],BLUE,width=.95)
    route(ax,[(74.5,14.0),(78.5,14.0),(78.5,33.2),(81.7,33.2)],GREEN,width=.95)

    # (c) Requested revised fusion: add self and nonduplicated incoming support.
    # This figure change does not retrospectively change archived score runs.
    box(ax,89.5,42.4,15.4,5.8,r"$S_{\mathrm{self}}(h)$",fill=BLUE_LIGHT,edge=BLUE,size=7.5)
    box(ax,89.5,33.2,15.4,5.8,r"$S_{\mathrm{rel}}(h)$",fill=GREEN_LIGHT,edge=GREEN,size=7.5)
    box(ax,89.5,24.7,11.5,4.7,"SUM",fill=ORANGE_LIGHT,edge=ORANGE,size=6.8,weight="bold")
    route(ax,[(97.3,42.4),(98.2,42.4),(98.2,24.7),(95.4,24.7)],BLUE,width=.8)
    arrow(ax,(89.5,30.2),(89.5,27.1),GREEN,width=.8)
    box(ax,89.5,17.3,15.7,5.4,r"$S(h)$",fill=PURPLE_LIGHT,edge=PURPLE,size=8.5)
    arrow(ax,(89.5,22.3),(89.5,20.1),PURPLE,width=.85)
    ax.text(89.5,12.5,"Distinct support: 0.5 + 0.5 = 1",ha="center",va="center",fontsize=4.9,color=INK)
    ax.text(89.5,10.4,"Deduplicate before addition",ha="center",va="center",fontsize=5.0,color=PURPLE)

    ax.text(.9,6.2,r"Source weight $w\in\{1,0.5\}$; proof strength $\alpha(P)\in\{1,0.5,0\}$.",
            ha="left",va="center",fontsize=6.0,color=GRAY)
    ax.text(99.0,6.2,"Deduplicate sources and proof paths; never add repeated support.",
            ha="right",va="center",fontsize=5.6,color=GRAY)
    ax.text(50.0,2.4,
            r"Score $H^+$ and $H^-$ separately:  $S(h)=S_{\mathrm{self}}(h)+S_{\mathrm{rel}}(h)$ after deduplication.  Gaps / ties remain UNKNOWN.",
            ha="center",va="center",fontsize=6.3,color=INK)

    stem = "OnlineMAM_Proof_Context_Theory"
    for ext in ["pdf","svg","png"]:
        path = OUT / f"{stem}.{ext}"
        fig.savefig(path,dpi=600)
        shutil.copy2(path,DATA/path.name)
    fig.savefig(OUT/"PREVIEW.png",dpi=220)
    plt.close(fig)
    sources = [ROOT/"mam/evidence_proof_units.py",ROOT/"mam/check_relation_graph.py",
               ROOT/"tools/compute_saved_check_support.py"]
    audit = dict(figure="Method Sections 3.4.1--3.4.2",schematic_not_an_empirical_task_result=True,
                 sources=[dict(path=str(p),sha256=sha256(p.read_bytes()).hexdigest()) for p in sources],
                 semantics=dict(and_score="proof strength times minimum necessary source weight",
                                or_score="maximum complete proof support; no summation",
                                missing_premise="exclude entire incomplete proof",
                                transfer="original source_weight=1 and proof strength=1 only; coefficient=0.5",
                                context_gate="same judgment group; aligned hypotheses; shared concrete relevant context",
                                receiver_gate="no competing original (1,1) proof",
                                no_recursion=True,deduplicate=True,
                                integration="Requested design: own best complete proof plus nonduplicated incoming support",
                                source_binding_is_not_semantic_verification=True),
                 current_scorer_still_uses_max=True,existing_experimental_results_recomputed=False,
                 width_inches=6.875,height_inches=3.75,model_calls=0,actor_calls=0,evaluator_calls=0)
    (OUT/"FIGURE_AUDIT.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    caption=("Evidence-grounded reasoning with proof and contextual graphs. "
             "(a) For each requiredness hypothesis, necessary premises jointly form an AND proof; "
             "alternative complete proofs are combined by their maximum support. "
             "A proof is scored by its model-assessed proof-level strength times its weakest required source weight; "
             "missing premises invalidate that proof. (b) A source-bound, original (1,1) proof can provide one-hop "
             "support to a comparable target through a shared relevant event or reference, with coefficient 0.5. "
             "The receiver must have no original (1,1) proof for either competing hypothesis. "
             "Shared membership is not categorical equivalence; relation semantics remain model proposals. "
             "(c) Under the revised requested design, own support and nonduplicated incoming support are added. "
             "Repeated support must be removed across the two branches before addition. "
             "Inherited scores are not retransmitted, and indirect support does not establish a confirmed fact. "
             "The two hypothesis directions are assessed separately. The numerical example is illustrative; "
             "support scores are not calibrated probabilities. The existing archived scorer still used max fusion; "
             "this diagram revision does not imply that the archived experiments were recomputed.\n")
    (OUT/"CAPTION_EN.txt").write_text(caption)
    (OUT/"CAPTION_中文.txt").write_text(
        '图：证明依赖与情境关联协同的证据推理。'
        '(a) 同一假设内部，AND要求所有必要前提共同满足，OR取完整证明中的最高支持；'
        '证明分数为证明强度乘以必要来源权重的最小值，缺少必要前提则不计该证明。'
        '(b) 不同判断对象通过相关事件或参照关联，在判断类型与假设含义可对应时，'
        '只传递来源权重和证明强度都为1的原始证明，乘以0.5且仅传一跳；'
        '接收方任一竞争假设已有(1,1)证明时不接收。共同情境不等于必须采用同一结论。'
        '(c) 按本次修订的设计，自身支持与去除重复贡献后的有效传入支持相加；正反假设分别计算。'
        '同一原始支持不能同时在自身和传入两侧重复累加。图中数字仅为原理示例，不是T008复评分数，也不是概率。'
        '本次只修改理论图；已有评分实现仍为max，历史实验未重新计算。\n')
    print(DATA/f"{stem}.pdf")
    print(DATA/f"{stem}.svg")


if __name__ == "__main__":
    main()
