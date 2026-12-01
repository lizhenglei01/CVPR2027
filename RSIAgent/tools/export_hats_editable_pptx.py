"""Convert the redrawn SVG into native editable PowerPoint objects.

Text remains text; boxes and lines remain Office shapes. Only original artwork
icons and the screenshot's partial top-edge title stay raster picture objects.
"""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import json
import re
import shutil
import sys

from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml.xmlchemy import OxmlElement

sys.path.insert(0,'/tmp/onlinemam_vector_renderer')
import cairocffi as cairo

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT.parent/'HATS_Screenshot_Reproduction'
SVG=OUT/'HATS_Figure1_AB_Redrawn.svg'
AUDIT=OUT/'COMPARISON_AUDIT.json'
SOURCE=ROOT.parent/'OnlineMAM_Method_Figures/截图 2026-11-09 16-52-56.png'
NS={'s':'http://www.w3.org/2000/svg'}
EMU_PER_PIXEL=9144000/866
PT_PER_PIXEL=EMU_PER_PIXEL/12700


def px(value):return round(float(value)*EMU_PER_PIXEL)


def color(value):
    if value.startswith('#'):
        value=value[1:]
        if len(value)==3:value=''.join(c*2 for c in value)
        return RGBColor.from_string(value.upper())
    return RGBColor(255,255,255) if value=='white' else RGBColor(0,0,0)


def appearance(shape,node):
    fill=node.get('fill','none');stroke=node.get('stroke','none')
    if hasattr(shape,'fill'):
        if fill=='none':shape.fill.background()
        else:shape.fill.solid();shape.fill.fore_color.rgb=color(fill)
    if stroke=='none' or float(node.get('stroke-width',1))==0:shape.line.fill.background()
    else:
        shape.line.color.rgb=color(stroke)
        shape.line.width=Pt(float(node.get('stroke-width',1))*PT_PER_PIXEL)
        if node.get('stroke-dasharray'):shape.line.dash_style=MSO_LINE_DASH_STYLE.DASH
        if node.get('stroke-linecap')=='round':shape.line._get_or_add_ln().set('cap','rnd')
    if node.get('marker-end'):
        end=OxmlElement('a:tailEnd');end.set('type','triangle');end.set('w','sm');end.set('len','sm')
        shape.line._get_or_add_ln().append(end)
    # Do not inherit the presentation theme's drop shadow on every shape.
    shape._element.spPr.append(OxmlElement('a:effectLst'))


def path_points(d):
    tokens=re.findall(r'[MLQZmlqz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?',d)
    points=[];i=0;closed=False
    while i<len(tokens):
        command=tokens[i].upper();i+=1
        if command in {'M','L'}:
            points.append((float(tokens[i]),float(tokens[i+1])));i+=2
        elif command=='Q':
            cx,cy,x,y=map(float,tokens[i:i+4]);i+=4
            x0,y0=points[-1]
            for k in range(1,13):
                t=k/12;points.append(((1-t)**2*x0+2*(1-t)*t*cx+t*t*x,
                                      (1-t)**2*y0+2*(1-t)*t*cy+t*t*y))
        elif command=='Z':closed=True
        else:raise ValueError(('Unexpected SVG command',command))
    return points,closed


def add_text(slide,row,ctx,index):
    text=row['text'];bx,by,bw,bh=row['ink_bbox']
    ctx.select_font_face('Liberation Serif',cairo.FONT_SLANT_ITALIC if row['italic'] else cairo.FONT_SLANT_NORMAL,
                        cairo.FONT_WEIGHT_BOLD if row['bold'] else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(100)
    bearing_x,bearing_y,ink_w,ink_h,advance,_=ctx.text_extents(text)
    font_px=min(100*bh/ink_h,100*bw/ink_w)
    baseline=by+(bh-ink_h*font_px/100)/2-bearing_y*font_px/100
    left=bx-bearing_x*font_px/100
    # A text box uses the full font line box rather than its dark-ink bounds.
    top=baseline-font_px*.89
    width=max(bw+font_px*.35,advance*font_px/100+3)
    if index in {2,3,5,6,8,9}:
        # Keep tiny state captions editable rather than overlaying bitmap nodes.
        fixed={2:(49,95),3:(51,108),5:(201,95),6:(203,108),8:(351,95),9:(354,108)}
        left,top=fixed[index];font_px=10.6;width=30
    box=slide.shapes.add_textbox(px(left),px(top),px(width),px(font_px*1.45))
    box.name=f'Text {index+1:02d}: {text}'
    tf=box.text_frame;tf.clear();tf.word_wrap=False
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor=MSO_ANCHOR.TOP
    p=tf.paragraphs[0];p.alignment=PP_ALIGN.LEFT
    p.space_before=p.space_after=Pt(0);p.line_spacing=Pt(font_px*PT_PER_PIXEL)
    run=p.add_run();run.text=text
    run.font.name='Times New Roman';run.font.size=Pt(font_px*PT_PER_PIXEL)
    run.font.bold=row['bold'];run.font.italic=row['italic'];run.font.color.rgb=RGBColor(0,0,0)
    # Adjust inter-character spacing to retain the source line's width while
    # keeping the glyphs as editable text, rather than an SVG picture.
    if len(text)>1 and index not in {2,3,5,6,8,9}:
        target_advance=bw+(advance-ink_w)*font_px/100
        natural=advance*font_px/100
        spacing=(target_advance-natural)/(len(text)-1)
        # DrawingML character spacing uses hundredths of a point.
        run.font._rPr.set('spc',str(round(spacing*PT_PER_PIXEL*100)))
    return box


def main():
    tree=etree.parse(str(SVG));root=tree.getroot();audit=json.loads(AUDIT.read_text())
    prs=Presentation();prs.slide_width=Inches(10);prs.slide_height=px(694)
    slide=prs.slides.add_slide(prs.slide_layouts[6]);slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor(255,255,255)
    ctx=cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32,2,2))
    counts={'editable_text':0,'editable_shapes':0,'editable_lines':0,'original_picture_objects':0}
    text_index=0;pic_index=0
    for node in root:
        kind=etree.QName(node).localname
        if kind=='defs':continue
        if kind=='rect':
            x,y,w,h=[float(node.get(k,0)) for k in ['x','y','width','height']]
            radius=float(node.get('rx',0))
            shape=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                         px(x),px(y),px(w),px(h))
            if radius:shape.adjustments[0]=min(.5,radius/min(w,h))
            appearance(shape,node);counts['editable_shapes']+=1
            shape.name=f'Editable rectangle {counts["editable_shapes"]}'
        elif kind=='circle':
            x,y,r=map(float,[node.get('cx'),node.get('cy'),node.get('r')])
            shape=slide.shapes.add_shape(MSO_SHAPE.OVAL,px(x-r),px(y-r),px(2*r),px(2*r))
            appearance(shape,node);counts['editable_shapes']+=1
            shape.name=f'Editable state node {counts["editable_shapes"]}'
        elif kind=='path':
            points,closed=path_points(node.get('d'))
            if len(points)==2:
                shape=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,*[px(v) for p in points for v in p])
            else:
                shape=slide.shapes.build_freeform(points[0][0],points[0][1],scale=EMU_PER_PIXEL)
                shape.add_line_segments(points[1:],close=closed)
                shape=shape.convert_to_shape()
            appearance(shape,node);counts['editable_lines']+=1
            shape.name=f'Editable line or arrow {counts["editable_lines"]}'
        elif kind=='g':
            ts=node.findall('.//s:text',NS)
            if ts:
                assert len(ts)==1
                row=audit['redraw']['text_regions'][text_index]
                assert ''.join(ts[0].itertext())==row['text']
                add_text(slide,row,ctx,text_index);text_index+=1;counts['editable_text']+=1
        elif kind=='use':
            row=audit['redraw']['original_icon_regions'][pic_index];pic_index+=1
            if 'tiny ' in row['name']:continue
            x0,y0,x1,y1=row['source_box']
            pic=slide.shapes.add_picture(str(SOURCE),px(x0),px(y0),px(x1-x0),px(y1-y0))
            pic.crop_left=x0/866;pic.crop_right=(866-x1)/866
            pic.crop_top=y0/694;pic.crop_bottom=(694-y1)/694
            pic.name=row['name'];counts['original_picture_objects']+=1
        else:raise ValueError(('Unexpected SVG element',kind))
    assert text_index==len(audit['redraw']['text_regions'])==39
    slide.notes_slide.notes_text_frame.text=('Editable reconstruction of user-supplied HATS screenshot. '
        'Text, boxes, state nodes and arrows are native PowerPoint objects. Original robot/logo/coverage artwork '
        'and the clipped top-edge title are cropped picture objects. Pixel-exact image facsimile remains separate. '
        'Source: '+str(SOURCE))
    prs.core_properties.title='HATS screenshot: editable reconstruction'
    prs.core_properties.subject='Native PowerPoint text, shapes and connectors with original icon artwork'
    path=OUT/'HATS_Figure1_AB_Editable.pptx';prs.save(path)
    check=Presentation(path);assert len(check.slides)==1
    texts=[shape.text for shape in check.slides[0].shapes if shape.has_text_frame and shape.text]
    assert len(texts)==39
    for expected in ['Selection','Expansion','Simulation','Back-','propagation','Semantic Alignment','Verification']:
        assert expected in texts
    picture_count=sum(s.shape_type==MSO_SHAPE_TYPE.PICTURE for s in check.slides[0].shapes)
    assert picture_count==counts['original_picture_objects']
    shutil.copy2(path,ROOT.parent/path.name)
    record={'pptx':str(path),'pptx_sha256':sha256(path.read_bytes()).hexdigest(),
        'source_svg':str(SVG),'source_svg_sha256':sha256(SVG.read_bytes()).hexdigest(),
        'slides':1,'canvas_reference_pixels':[866,694], 'native_object_counts':counts,
        'total_objects':len(check.slides[0].shapes),'editable_text_content_verified':True,
        'not_a_flattened_screenshot':True,
        'artwork_limit':'Original logos, robots, chart/check mark and clipped title are movable/croppable pictures, not internal vector parts.'}
    (OUT/'PPTX_EDITABILITY_AUDIT.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    (OUT/'PPTX_编辑说明.txt').write_text('HATS_Figure1_AB_Editable.pptx：单页原生可编辑演示文稿。\n'
        '39段文字分别是文本框；矩形、圆角框、圆节点和箭头是原生Office对象，可单独选中和编辑。复杂曲线用可编辑自由曲线表示。\n'
        '机器人、OpenAI标志、覆盖图表/绿色勾与截图顶部残缺标题保留为图片对象，可移动、缩放、裁剪，内部笔画不能逐元素编辑。\n'
        '可直接用PowerPoint、WPS或LibreOffice Impress打开。跨软件字体替换、行距与箭头渲染可能有细微差异，不宣称PPT与截图像素一致。\n'
        'Pixel_Exact文件仍为原图保真副本，与本次可编辑PPT不是同一种文件。\n')
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    print(json.dumps(record,ensure_ascii=False))


if __name__=='__main__':main()
