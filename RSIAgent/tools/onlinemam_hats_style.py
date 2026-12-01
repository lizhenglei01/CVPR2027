"""Crisp vector styling inspired by the supplied HATS screenshot.

Reuses Online-MAM's own geometry and illustrations; no HATS artwork is copied.
"""
from draw_onlinemam_method_figures import SVG

INK = '#171717'
BODY = '#414141'
PINK = '#FFE3EB'
CREAM = '#FFF1DB'
BLUE = '#B5DFEF'
GREEN = '#CCE9D7'
PURPLE = '#E4D9EF'
PEACH = '#F5DCC5'

FILL_MAP = {
    '#FBE9EF': PINK, '#FFF2DD': CREAM,
    '#DCECF8': BLUE, '#E1EEDB': GREEN, '#F9DDC5': PEACH,
    '#E9E0F3': PURPLE, '#F0E9F5': PURPLE,
    '#F7F8FA': '#F4F4F4', '#EFF6F4': '#F1E9DE',
    '#F6F8FA': '#F4F4F4', '#F9E4EA': '#F4B9CD',
}
COLOR_MAP = {
    '#30353A': INK, '#66727B': BODY, '#47627F': '#374752',
    '#5D9C91': '#39826D', '#BA718F': '#C4577C',
    '#C79653': '#A77936', '#9683B9': '#8A70A8',
    '#75566A': '#4B3540', '#85643F': '#58432B',
}


def flat_shadow(s, x, y, w, h, r=12):
    # Offset vector layers, rather than a rasterized SVG filter.
    SVG.rect(s, x+5, y+9, w, h, '#E7E7E7', 'none', r, stroke=0)
    SVG.rect(s, x+3, y+6, w, h, '#D7D7D7', 'none', r, stroke=0)
    SVG.rect(s, x+1.5, y+3, w, h, '#C6C6C6', 'none', r, stroke=0)


def panel(s, x, y, w, h, fill, edge):
    fill = FILL_MAP.get(fill, fill)
    flat_shadow(s, x, y, w, h, 18)
    # HATS uses broad pastel regions without a heavy perimeter.
    SVG.rect(s, x, y, w, h, fill, 'none', 18, stroke=0)


class HATSSVG(SVG):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.parts.append(
            '<defs><marker id="hats-arrow" markerWidth="11" markerHeight="10" '
            'refX="10" refY="5" orient="auto" markerUnits="userSpaceOnUse">'
            '<path d="M0,0 L11,5 L0,10 Z" fill="#171717"/></marker></defs>')
        self.stage_index = 0

    def text(self, x, y, text, size=22, color='#30353A', **kwargs):
        # The reference's raster artwork uses a Times-like serif treatment.
        # Use the locally installed Liberation Serif consistently in the PDF;
        # do not claim that Microsoft's Times New Roman is installed.
        kwargs['serif'] = True
        if text in {
            'Structure the checks', 'Ground requirements', 'Locate deviations',
            'Reconstruct choices', 'Challenge premises', 'Explore alternatives',
        }:
            kwargs['italic'] = True
        super().text(x, y, text, size, color=COLOR_MAP.get(color, color), **kwargs)

    def rect(self, x, y, w, h, fill='white', edge='#30353A', radius=9,
             dash=None, shadow=False, stroke=1.5):
        fill = FILL_MAP.get(fill, fill)
        if stroke and edge != 'none':
            # Main nodes have dark, clean outlines; tiny illustration details
            # retain a softer neutral stroke so they do not overwhelm the flow.
            edge = INK if w >= 50 or h >= 60 else '#697C83'
            stroke = 2.1 if w >= 100 else max(stroke, 1.5)
        has_shadow = (w >= 110 and h >= 65 and stroke > 0)
        if has_shadow or shadow:
            flat_shadow(self, x, y, w, h, radius)
        super().rect(x, y, w, h, fill, edge, radius, dash, False, stroke)

    def circle(self, x, y, r, fill='white', edge='#30353A', width=1.5):
        # Replace the decorative pale circles by six schematic cards. This
        # changes appearance only: all diagrams and labels keep their positions.
        if r == 86:
            fills = [BLUE, PURPLE, GREEN, BLUE, PURPLE, GREEN]
            color = fills[self.stage_index]
            half_width = 96 if self.stage_index == 0 else r
            self.stage_index += 1
            flat_shadow(self, x-half_width, y-r, half_width*2, r*2, 13)
            SVG.rect(self, x-half_width, y-r, half_width*2, r*2, color, INK, 13, stroke=2.2)
            return
        fill = FILL_MAP.get(fill, fill)
        if width:
            edge = COLOR_MAP.get(edge, '#626D71')
            width = max(width, 1.5)
        super().circle(x, y, r, fill, edge, width)

    def path(self, points, color='#30353A', width=1.7, arrow=False, dash=None):
        # Keep meaningful error/success colors in symbols; make actual flow
        # arrows black and consistent with the reference figure.
        if arrow:
            color = INK
            width = 2.2
        else:
            color = COLOR_MAP.get(color, color)
            if color == INK:
                width = max(width, 2.0)
        if dash:
            dash = '6 5'
        if len(points) > 2 and arrow:
            # Smooth elbows avoid hard staircase corners in long return paths.
            import math
            d = f'M{points[0][0]},{points[0][1]}'
            for i in range(1, len(points)-1):
                a, b, c = points[i-1:i+2]
                l1, l2 = math.dist(a, b), math.dist(b, c)
                rad = min(9, l1/3, l2/3)
                if not l1 or not l2:
                    continue
                enter = (b[0]+(a[0]-b[0])*rad/l1, b[1]+(a[1]-b[1])*rad/l1)
                leave = (b[0]+(c[0]-b[0])*rad/l2, b[1]+(c[1]-b[1])*rad/l2)
                d += f' L{enter[0]},{enter[1]} Q{b[0]},{b[1]} {leave[0]},{leave[1]}'
            d += f' L{points[-1][0]},{points[-1][1]}'
            extra = ' stroke-dasharray="6 5"' if dash else ''
            self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" '
                              f'stroke-width="{width}" stroke-linejoin="round" '
                              f'marker-end="url(#hats-arrow)"{extra}/>')
        else:
            super().path(points, color, width, arrow, dash)
            if arrow:
                self.parts[-1] = self.parts[-1].replace('url(#arrow)', 'url(#hats-arrow)')
