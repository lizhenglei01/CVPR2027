"""Rebuild supplied HATS screenshot as vector geometry/text with original icons.

Also exports an explicitly labelled pixel-exact facsimile for zero-loss use.
The facsimile is not claimed to be an editable-element redraw.
"""
from pathlib import Path
from hashlib import sha256
from html import escape
import base64
import json
import shutil
import sys

import fitz
from PIL import Image, ImageChops, ImageStat

sys.path.insert(0,'/tmp/onlinemam_vector_renderer')
import cairosvg
import cairocffi as cairo

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT.parent
SOURCE=DATA/'OnlineMAM_Method_Figures/截图 2026-11-09 16-52-56.png'
OUT=DATA/'HATS_Screenshot_Reproduction'
PINK='#ffe2e8'; CREAM='#fff1dd'; GRAY='#f5f5f5'; BLUE='#b3dff3'
BEIGE='#f2e8df'; GREEN='#c6e7d1'; MINT='#d1f0dc'


class Replica:
    def __init__(self):
        self.image=Image.open(SOURCE).convert('RGB')
        encoded=base64.b64encode(SOURCE.read_bytes()).decode()
        self.parts=['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="866" height="694" viewBox="0 0 866 694">',
            '<defs><marker id="a" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L9 4.5 L0 9 Z" fill="black"/></marker>',
            f'<image id="source-icons" width="866" height="694" xlink:href="data:image/png;base64,{encoded}"/></defs>',
            '<rect width="866" height="694" fill="white"/>']
        self.text_records=[];self.assets=[]
        self.ctx=cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32,2,2))

    def rect(self,x,y,w,h,fill,stroke='black',r=8,sw=1.7,dash=None):
        attr=f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{attr}/>')

    def path(self,d,sw=1.6,color='black',arrow=False,dash=None):
        attr=' marker-end="url(#a)"' if arrow else ''
        if dash:attr+=f' stroke-dasharray="{dash}"'
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{attr}/>')

    def circle(self,x,y,r,fill):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="#777" stroke-width="1.3"/>')

    def shadow_panel(self,x,y,w,h,fill,r=12):
        for dx,dy,spread,c in [(3,5,2,'#e9e9e9'),(2,4,1,'#dfdfdf'),(1,2,0,'#d6d6d6')]:
            self.rect(x+dx-spread,y+dy-spread,w+2*spread,h+2*spread,c,c,r,0)
        self.rect(x,y,w,h,fill,fill,r,0)

    def asset(self,name,box):
        x0,y0,x1,y1=box;cid='clip-'+str(len(self.assets))
        self.parts.append(f'<defs><clipPath id="{cid}"><rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}"/></clipPath></defs><use xlink:href="#source-icons" clip-path="url(#{cid})"/>')
        self.assets.append({'name':name,'source_box':box})

    def text(self,word,region,bold=False,italic=False):
        # Locate this exact text line's dark ink in the supplied image, then fit
        # a compatible Times-family font to the measured ink box.
        x0,y0,x1,y1=region; pixels=self.image.load();pts=[]
        for y in range(y0,y1):
            for x in range(x0,x1):
                rr,gg,bb=pixels[x,y]
                if max(rr,gg,bb)<65:pts.append((x,y))
        if not pts:raise ValueError(('No source text ink',word,region))
        bx=min(x for x,y in pts);by=min(y for x,y in pts)
        bw=max(x for x,y in pts)-bx+1;bh=max(y for x,y in pts)-by+1
        self.ctx.select_font_face('Liberation Serif',cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL,
                                  cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        self.ctx.set_font_size(100)
        bearingx,bearingy,width,height,_,_=self.ctx.text_extents(word)
        sx=bw/width;sy=bh/height
        transform=f'translate({bx},{by}) scale({sx:.9f},{sy:.9f}) translate({-bearingx},{-bearingy})'
        self.parts.append(f'<g transform="{transform}"><text x="0" y="0" font-family="Liberation Serif" font-size="100" font-weight="{"bold" if bold else "normal"}" font-style="{"italic" if italic else "normal"}" fill="black">{escape(word)}</text></g>')
        self.text_records.append({'text':word,'source_region':region,'ink_bbox':[bx,by,bw,bh],'bold':bold,'italic':italic})

    def draw(self):
        # Existing-method row.
        self.shadow_panel(29,23,398,131,GRAY,18)
        self.shadow_panel(492,23,365,131,GRAY,18)
        self.text('Uniform Random Exploration',(34,43,420,68),bold=True)
        self.text('Synthetic Trajectory',(570,28,795,52),bold=True)
        for x in [61,212,363]:self.circle(x,109,17,'#d3d3d3')
        for x in [104,255]:self.rect(x,93,65,33,CREAM,r=8)
        for x0,x1 in [(78,104),(169,195),(229,255),(320,346)]:self.path(f'M{x0},109 L{x1-2},109',arrow=True)
        for word,box in [('Open',(47,97,77,108)),('App1',(48,110,77,122)),
                         ('Random',(106,101,167,119)),('Click',(200,97,227,108)),
                         ('ele1',(202,110,226,121)),('Random',(258,101,320,119)),
                         ('Scroll',(351,97,380,108)),('ele2',(354,110,377,121)),('…',(389,103,414,115))]:self.text(word,box)
        self.path('M427,97 L491,97',arrow=True)
        self.rect(499,64,239,82,GRAY,r=8)
        self.rect(509,102,219,34,'#f5b3c4',r=8)
        self.text('High-level Instruction',(519,73,721,95),bold=True,italic=True)
        self.text('Trivial and Redundant Actions',(517,111,722,129))
        self.rect(786,82,65,34,CREAM,r=8)
        self.path('M738,97 L784,97',arrow=True)
        self.text('Trajectory',(787,91,850,108))
        self.text('Execute',(738,105,785,119))
        self.path('M711,132 L738,164',6.5,'#ff2d64')
        self.path('M738,132 L710,164',6.5,'#ff2d64')
        self.asset('Original OpenAI logo (large)',(433,44,477,90))
        self.asset('Original OpenAI logo (small)',(739,62,775,96))
        # Tiny raster lettering cannot be reproduced faithfully by replacing
        # its font; preserve these three small original state-node icons.
        self.asset('Original tiny Open App1 state icon',(43,91,80,128))
        self.asset('Original tiny Click ele1 state icon',(194,91,232,128))
        self.asset('Original tiny Scroll ele2 state icon',(345,91,382,128))
        # Preserve the screenshot's intentionally cropped title, not invented text.
        self.asset('Original top-edge title crop',(0,0,866,11))
        self.path('M29,174 L855,174',3.2,dash='25 28')
        self.text('(b) Ours: Hardness-Aware Trajectory Synthesis',(137,182,751,211),bold=True)

        self.shadow_panel(29,219,398,349,PINK,9)
        self.shadow_panel(440,219,417,464,CREAM,9)
        self.text('Hardness-Driven Exploration',(37,228,422,256),bold=True)
        self.text('Alignment-Guided Refinement',(449,228,849,256),bold=True)
        self.text('HD-MCTS',(79,301,180,321),bold=True)
        self.rect(45,335,365,199,'none',r=12,sw=1.7,dash='13 13')
        self.rect(60,350,150,67,BLUE,r=8)
        self.rect(242,350,150,67,BLUE,r=8)
        self.rect(60,451,150,67,BEIGE,r=8)
        self.rect(242,451,150,67,BLUE,r=8)
        self.path('M210,383 L241,383',arrow=True)
        self.path('M317,417 L317,450',arrow=True)
        self.path('M242,485 L211,485',arrow=True)
        self.path('M135,451 L135,418',arrow=True)
        self.text('Selection',(84,374,190,399),bold=True,italic=True)
        self.text('Expansion',(258,374,382,399),bold=True,italic=True)
        self.text('Back-',(99,462,168,485),bold=True,italic=True)
        self.text('propagation',(69,487,203,512),bold=True,italic=True)
        self.text('Simulation',(257,474,384,500),bold=True,italic=True)
        self.path('M227,334 L227,319 Q227,302 244,302 L475,302',arrow=True)
        self.text('HD-MCTS Path',(267,277,384,293),italic=True)

        self.rect(476,270,298,66,BLUE,r=9)
        self.text('Instruction Synthesis',(496,288,753,315),bold=True)
        self.path('M625,336 L625,367',arrow=True)
        self.rect(447,368,356,115,GRAY,r=8)
        self.text('High-level Instruction',(526,375,745,395),bold=True,italic=True)
        self.rect(542,400,166,33,CREAM,r=11)
        self.text('Context Dependence',(551,409,704,425))
        self.rect(455,443,166,34,BLUE,r=9)
        self.rect(629,443,166,34,MINT,r=9)
        self.text('Visual Ambiguity',(478,452,600,470))
        self.text('Sequential Dependency',(635,452,791,470))
        self.path('M592,484 L592,525',arrow=True)
        self.path('M658,484 L658,599',arrow=True)
        self.path('M592,551 L592,599',arrow=True)
        self.text('Execute',(559,524,626,544),bold=True)
        self.text('Refine',(795,524,852,544),bold=True)
        self.text('Execution Sequence',(454,569,589,586),italic=True)
        self.rect(459,600,332,67,BEIGE,r=9)
        self.text('Semantic Alignment',(501,605,765,632),bold=True)
        self.text('Verification',(552,639,704,662),bold=True)
        self.path('M791,650 L806,650 Q823,650 823,633 L823,552',arrow=True)
        self.path('M823,517 L823,319 Q823,302 806,302 L775,302',arrow=True)

        self.rect(29,592,315,92,GREEN,r=9)
        self.text('High-Quality',(40,617,167,638),bold=True)
        self.text('Trajectory',(53,644,161,666),bold=True)
        self.rect(174,597,84,82,'none',r=13,sw=1.7,dash='4 4')
        for x,y,fill in [(178,601,CREAM),(219,601,MINT),(178,642,BLUE),(219,642,PINK)]:self.rect(x,y,33,33,fill,r=8)
        self.text('Rich',(279,603,318,619))
        self.text('Coverage',(263,625,331,641))
        self.path('M459,633 L345,633',arrow=True)
        self.path('M459,633 L393,633 Q376,633 376,616 L376,568 Q376,551 359,551 L152,551 Q135,551 135,534 L135,519',arrow=True)
        self.asset('Original Execute robot',(514,491,560,559))
        self.asset('Original Refine robot',(750,491,796,559))
        self.asset('Original coverage chart',(279,643,314,677))
        self.asset('Original green check mark',(322,641,362,690))
        return '\n'.join(self.parts+['</svg>'])


def main():
    OUT.mkdir(exist_ok=True)
    replica=Replica();svg=replica.draw()
    stem='HATS_Figure1_AB_Redrawn'
    (OUT/(stem+'.svg')).write_text(svg)
    cairosvg.svg2pdf(bytestring=svg.encode(),write_to=str(OUT/(stem+'.pdf')))
    cairosvg.svg2png(bytestring=svg.encode(),write_to=str(OUT/(stem+'.png')))
    reference=Image.open(SOURCE).convert('RGBA');rendered=Image.open(OUT/(stem+'.png')).convert('RGBA')
    assert rendered.size==reference.size==(866,694)
    diff=ImageChops.difference(reference.convert('RGB'),rendered.convert('RGB'))
    st=ImageStat.Stat(diff)
    # Export the zero-loss option honestly as an embedded-image facsimile.
    shutil.copy2(SOURCE,OUT/'HATS_Figure1_AB_Pixel_Exact.png')
    b64=base64.b64encode(SOURCE.read_bytes()).decode()
    exact=f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="866" height="694" viewBox="0 0 866 694"><image width="866" height="694" xlink:href="data:image/png;base64,{b64}"/></svg>'
    (OUT/'HATS_Figure1_AB_Pixel_Exact.svg').write_text(exact)
    cairosvg.svg2pdf(bytestring=exact.encode(),write_to=str(OUT/'HATS_Figure1_AB_Pixel_Exact.pdf'))
    exact_diff=ImageChops.difference(reference,Image.open(OUT/'HATS_Figure1_AB_Pixel_Exact.png').convert('RGBA'))
    assert exact_diff.getbbox() is None
    manifest={'source':str(SOURCE),'source_sha256':sha256(SOURCE.read_bytes()).hexdigest(),
        'dimensions':[866,694], 'redraw':{'native_svg_text_lines':len(replica.text_records),
        'original_icon_regions':replica.assets,'text_regions':replica.text_records,
        'mean_absolute_rgb_difference':sum(st.mean)/3,'is_pixel_exact':False},
        'pixel_exact_facsimile':{'png_sha256':sha256((OUT/'HATS_Figure1_AB_Pixel_Exact.png').read_bytes()).hexdigest(),
        'rgba_pixel_difference':0,'svg_pdf_are_embedded_original_image':True},
        'reference_not_modified':True}
    (OUT/'COMPARISON_AUDIT.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (OUT/'说明.txt').write_text('HATS截图复刻，尺寸866×694。\nRedrawn：重建文字、模块、节点、箭头和连线的SVG/PDF，机器人、OpenAI标志、图表与原有顶部裁切使用截图原样素材，字体和边缘抗锯齿可能有细微差异。\nPixel_Exact：为要求视觉完全相同提供的保真副本。PNG与原图像素差为0，SVG/PDF嵌入原图，不冒充逐元素可编辑重绘。\n原截图不修改。COMPARISON_AUDIT.json记录尺寸、来源哈希和比较结果。\n')
    for name in [stem,'HATS_Figure1_AB_Pixel_Exact']:
        for ext in ['png','pdf','svg']:shutil.copy2(OUT/(name+'.'+ext),DATA/(name+'.'+ext))
    print(json.dumps({'out':str(OUT),'text_lines':len(replica.text_records),'redraw_mean_absolute_difference':sum(st.mean)/3,'pixel_exact_difference':0},ensure_ascii=False))


if __name__=='__main__':main()
