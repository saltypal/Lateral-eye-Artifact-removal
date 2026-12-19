#!/usr/bin/env python3
"""Redraw Figs. 1-4 of the FTNCT-09 paper as editable diagrams.

Each figure is described once with a few primitives (boxes, text, lines, ellipses).
From that description the script writes, per figure:
  figN_*.drawio  editable source for draw.io / diagrams.net (File > Open)
  figN_*.svg     vector image with real <text> (inserted in the Word file)
  figN_*.png     high-resolution raster fallback (and for previews)

Run:  python3 make_figures.py   (writes into this folder)
"""
from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")   # metric-compatible with Arial
SCALE = 4                                                  # PNG pixels per diagram unit
SW = 1.5                                                   # default stroke width

# ----------------------------------------------------------------------------
# Rich-text mini markup inside labels:  {i:x} italic,  {_:abc} subscript,  \n new line
# ----------------------------------------------------------------------------
TOKEN = re.compile(r"\{(i|_):([^{}]*)\}")


def spans(line: str):
    """Split a line into (text, italic, sub) spans."""
    out, pos = [], 0
    for m in TOKEN.finditer(line):
        if m.start() > pos:
            out.append((line[pos:m.start()], False, False))
        out.append((m.group(2), m.group(1) == "i", m.group(1) == "_"))
        pos = m.end()
    if pos < len(line):
        out.append((line[pos:], False, False))
    return out


def to_html(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        parts = []
        for t, it, sb in spans(line):
            t = html.escape(t, quote=False)
            parts.append(f"<i>{t}</i>" if it else f"<sub>{t}</sub>" if sb else t)
        lines.append("".join(parts))
    return "<br>".join(lines)


# ----------------------------------------------------------------------------
# Primitives
# ----------------------------------------------------------------------------
@dataclass
class Box:
    x: float; y: float; w: float; h: float
    rounded: bool = True
    dashed: bool = False
    fill: str = "#FFFFFF"
    stroke: str = "#000000"
    sw: float = SW


@dataclass
class Text:
    x: float; y: float; w: float; h: float
    text: str
    size: float = 13
    bold: bool = False
    italic: bool = False
    align: str = "center"          # left | center | right
    valign: str = "middle"         # top | middle


@dataclass
class Line:
    pts: list
    arrow_end: bool = True
    arrow_start: bool = False
    dashed: bool = False
    sw: float = SW


@dataclass
class Ellipse:
    x: float; y: float; w: float; h: float
    fill: str = "#9E9E9E"
    stroke: str = "#555555"


@dataclass
class Fig:
    name: str
    w: float
    h: float
    items: list = field(default_factory=list)

    def add(self, *it):
        self.items.extend(it)
        return self


# ----------------------------------------------------------------------------
# Writers
# ----------------------------------------------------------------------------
def write_drawio(fig: Fig, path: Path):
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for n, it in enumerate(fig.items, 2):
        cid = f"c{n}"
        if isinstance(it, Box):
            st = (f"rounded={1 if it.rounded else 0};arcSize=6;whiteSpace=wrap;html=1;fillColor={it.fill};"
                  f"strokeColor={it.stroke};strokeWidth={it.sw};" + ("dashed=1;" if it.dashed else ""))
            cells.append(f'<mxCell id="{cid}" value="" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{it.x}" y="{it.y}" width="{it.w}" height="{it.h}" as="geometry"/></mxCell>')
        elif isinstance(it, Ellipse):
            st = f"ellipse;whiteSpace=wrap;html=1;fillColor={it.fill};strokeColor={it.stroke};"
            cells.append(f'<mxCell id="{cid}" value="" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{it.x}" y="{it.y}" width="{it.w}" height="{it.h}" as="geometry"/></mxCell>')
        elif isinstance(it, Text):
            fs = (1 if it.bold else 0) | (2 if it.italic else 0)
            st = (f"text;html=1;whiteSpace=nowrap;align={it.align};verticalAlign={it.valign};spacing=0;"
                  f"fontFamily=Arial;fontSize={it.size};fontStyle={fs};fontColor=#000000;")
            val = html.escape(to_html(it.text), quote=True)
            cells.append(f'<mxCell id="{cid}" value="{val}" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{it.x}" y="{it.y}" width="{it.w}" height="{it.h}" as="geometry"/></mxCell>')
        elif isinstance(it, Line):
            st = (f"html=1;rounded=0;strokeWidth={it.sw};strokeColor=#000000;"
                  f"endArrow={'block' if it.arrow_end else 'none'};endFill=1;"
                  f"startArrow={'block' if it.arrow_start else 'none'};startFill=1;"
                  + ("dashed=1;dashPattern=6 4;" if it.dashed else ""))
            (sx, sy), (tx, ty), mid = it.pts[0], it.pts[-1], it.pts[1:-1]
            pts = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in mid)
            arr = f'<Array as="points">{pts}</Array>' if mid else ""
            cells.append(f'<mxCell id="{cid}" style="{st}" edge="1" parent="1">'
                         f'<mxGeometry relative="1" as="geometry"><mxPoint x="{sx}" y="{sy}" as="sourcePoint"/>'
                         f'<mxPoint x="{tx}" y="{ty}" as="targetPoint"/>{arr}</mxGeometry></mxCell>')
    xml = ('<mxfile host="app.diagrams.net"><diagram id="{0}" name="{0}">'
           '<mxGraphModel dx="{1}" dy="{2}" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
           'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{1}" pageHeight="{2}" math="0" shadow="0">'
           '<root>{3}</root></mxGraphModel></diagram></mxfile>\n').format(
        fig.name, int(fig.w), int(fig.h), "".join(cells))
    path.write_text(xml, encoding="utf-8")


def text_lines(it: Text):
    lh = it.size * 1.2
    lines = it.text.split("\n")
    if it.valign == "top":
        y0 = it.y
    else:
        y0 = it.y + it.h / 2 - len(lines) * lh / 2
    return lines, lh, y0


def write_svg(fig: Fig, path: Path):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{fig.w}" height="{fig.h}" '
           f'viewBox="0 0 {fig.w} {fig.h}" font-family="Arial">',
           '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#000"/>'
           '</marker></defs>',
           f'<rect x="0" y="0" width="{fig.w}" height="{fig.h}" fill="#FFFFFF"/>']
    for it in fig.items:
        if isinstance(it, Box):
            r = 8 if it.rounded else 0
            d = ' stroke-dasharray="6 4"' if it.dashed else ""
            out.append(f'<rect x="{it.x}" y="{it.y}" width="{it.w}" height="{it.h}" rx="{r}" ry="{r}" '
                       f'fill="{it.fill}" stroke="{it.stroke}" stroke-width="{it.sw}"{d}/>')
        elif isinstance(it, Ellipse):
            out.append(f'<ellipse cx="{it.x + it.w / 2}" cy="{it.y + it.h / 2}" rx="{it.w / 2}" ry="{it.h / 2}" '
                       f'fill="{it.fill}" stroke="{it.stroke}" stroke-width="1"/>')
        elif isinstance(it, Line):
            pts = " ".join(f"{x},{y}" for x, y in it.pts)
            d = ' stroke-dasharray="6 4"' if it.dashed else ""
            me = ' marker-end="url(#ah)"' if it.arrow_end else ""
            ms = ' marker-start="url(#ah)"' if it.arrow_start else ""
            out.append(f'<polyline points="{pts}" fill="none" stroke="#000" stroke-width="{it.sw}"{d}{me}{ms}/>')
        elif isinstance(it, Text):
            # One <text> per run at an absolute x (measured with Arial-metric Liberation Sans).
            # LibreOffice's SVG import mis-spaces digits in anchored/tspan text, so avoid both.
            lines, lh, y0 = text_lines(it)
            for k, line in enumerate(lines):
                lw = span_width(line, it)
                x = {"left": it.x, "center": it.x + (it.w - lw) / 2, "right": it.x + it.w - lw}[it.align]
                base = y0 + k * lh + lh / 2 + it.size * 0.35
                for t, ital, sb in spans(line):
                    size = it.size * (0.72 if sb else 1)
                    f = font(size, it.bold, it.italic or ital)
                    by = base + (it.size * 0.25 if sb else 0)
                    for chunk in re.split(r"(∈)", t):
                        if not chunk:
                            continue
                        if chunk == "∈":
                            fam, cw = "Cambria Math, DejaVu Sans", ImageFont.truetype(
                                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", round(size * SCALE)).getlength(chunk)
                        else:
                            fam, cw = "Liberation Sans, Arial", f.getlength(chunk)
                        attrs = (f'font-family="{fam}" font-size="{size:.1f}"'
                                 + (' font-weight="bold"' if it.bold else "")
                                 + (' font-style="italic"' if (it.italic or ital) else ""))
                        if chunk.strip():
                            out.append(f'<text x="{x:.1f}" y="{by:.1f}" {attrs}>'
                                       f'{html.escape(chunk.strip(), quote=False)}</text>' if chunk == chunk.strip()
                                       else f'<text x="{x + f.getlength(chunk[:len(chunk) - len(chunk.lstrip())]) / SCALE:.1f}" '
                                            f'y="{by:.1f}" {attrs}>{html.escape(chunk.strip(), quote=False)}</text>')
                        x += cw / SCALE
    out.append("</svg>\n")
    path.write_text("\n".join(out), encoding="utf-8")


_FONTS = {}


def font(size: float, bold=False, italic=False):
    name = "LiberationSans-" + {(0, 0): "Regular", (1, 0): "Bold", (0, 1): "Italic", (1, 1): "BoldItalic"}[(bold, italic)]
    key = (name, round(size * SCALE))
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(str(FONT_DIR / f"{name}.ttf"), key[1])
    return _FONTS[key]


def span_width(line: str, it: Text) -> float:
    w = 0.0
    for t, ital, sb in spans(line):
        f = font(it.size * (0.72 if sb else 1), it.bold, it.italic or ital)
        w += f.getlength(t) / SCALE
    return w


def dashed_poly(dr, pts, width, dash=(6, 4)):
    on, off = dash
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        L = math.hypot(x2 - x1, y2 - y1)
        if L == 0:
            continue
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        s = 0.0
        while s < L:
            e = min(s + on, L)
            dr.line([((x1 + ux * s) * SCALE, (y1 + uy * s) * SCALE),
                     ((x1 + ux * e) * SCALE, (y1 + uy * e) * SCALE)], fill="black", width=width)
            s = e + off


def arrowhead(dr, p_from, p_to):
    (x1, y1), (x2, y2) = p_from, p_to
    a = math.atan2(y2 - y1, x2 - x1)
    L, Wd = 10, 3.6
    pts = [(x2, y2),
           (x2 - L * math.cos(a) + Wd * math.sin(a), y2 - L * math.sin(a) - Wd * math.cos(a)),
           (x2 - L * math.cos(a) - Wd * math.sin(a), y2 - L * math.sin(a) + Wd * math.cos(a))]
    dr.polygon([(x * SCALE, y * SCALE) for x, y in pts], fill="black")


def write_png(fig: Fig, path: Path, warn):
    im = Image.new("RGB", (int(fig.w * SCALE), int(fig.h * SCALE)), "white")
    dr = ImageDraw.Draw(im)
    for it in fig.items:
        if isinstance(it, Box):
            w = max(1, int(it.sw * SCALE))
            box = [it.x * SCALE, it.y * SCALE, (it.x + it.w) * SCALE, (it.y + it.h) * SCALE]
            r = 8 * SCALE if it.rounded else 0
            dr.rounded_rectangle(box, radius=r, fill=it.fill, outline=None if it.dashed else it.stroke, width=w)
            if it.dashed:
                x0, y0, x1, y1 = it.x, it.y, it.x + it.w, it.y + it.h
                dashed_poly(dr, [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], w)
        elif isinstance(it, Ellipse):
            dr.ellipse([it.x * SCALE, it.y * SCALE, (it.x + it.w) * SCALE, (it.y + it.h) * SCALE],
                       fill=it.fill, outline=it.stroke, width=SCALE)
        elif isinstance(it, Line):
            w = max(1, int(it.sw * SCALE))
            pts = list(it.pts)
            # shorten the drawn line under the arrowheads so the tip stays sharp
            draw_pts = pts[:]
            def pull(a, b, d=8):
                L = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
                return (b[0] - (b[0] - a[0]) * d / L, b[1] - (b[1] - a[1]) * d / L)
            if it.arrow_end:
                draw_pts[-1] = pull(pts[-2], pts[-1])
            if it.arrow_start:
                draw_pts[0] = pull(pts[1], pts[0])
            if it.dashed:
                dashed_poly(dr, draw_pts, w)
            else:
                dr.line([(x * SCALE, y * SCALE) for x, y in draw_pts], fill="black", width=w, joint="curve")
            if it.arrow_end:
                arrowhead(dr, pts[-2], pts[-1])
            if it.arrow_start:
                arrowhead(dr, pts[1], pts[0])
        elif isinstance(it, Text):
            lines, lh, y0 = text_lines(it)
            for k, line in enumerate(lines):
                lw = span_width(line, it)
                if lw > it.w + 0.5:
                    warn(f"{fig.name}: text overflows its cell by {lw - it.w:.0f}: {line!r}")
                x = {"left": it.x, "center": it.x + (it.w - lw) / 2, "right": it.x + it.w - lw}[it.align]
                base = y0 + k * lh + lh / 2 + it.size * 0.35
                for t, ital, sb in spans(line):
                    size = it.size * (0.72 if sb else 1)
                    f = font(size, it.bold, it.italic or ital)
                    by = base + (it.size * 0.25 if sb else 0)
                    for chunk in re.split(r"(∈)", t):       # Liberation Sans lacks U+2208
                        if not chunk:
                            continue
                        ff = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                                                round(size * SCALE)) if chunk == "∈" else f
                        dr.text((x * SCALE, by * SCALE), chunk, font=ff, fill="black", anchor="ls")
                        x += ff.getlength(chunk) / SCALE
    im.save(path, dpi=(300, 300))


# ----------------------------------------------------------------------------
# Helpers for the layered "title / separator / body" boxes
# ----------------------------------------------------------------------------
def hline(x1, x2, y, sw=1.2):
    return Line([(x1, y), (x2, y)], arrow_end=False, sw=sw)


def arrow(*pts, dashed=False, start=False):
    return Line(list(pts), arrow_end=True, arrow_start=start, dashed=dashed)


# ============================================================================
# Fig. 1  Traffic demand and route generation pipeline
# ============================================================================
def fig1() -> Fig:
    f = Fig("fig1_pipeline", 1185, 170)
    xs = [5, 172, 339, 486, 700, 895, 1050]
    ws = [125, 125, 105, 150, 150, 110, 130]
    labels = ["Raw OSM\nWard Data", "Preprocessing\nand netconvert", "SUMO\nNetwork",
              "Ward Boundaries\nand Edge\nClassification", "Boundary Traffic\nand Routes",
              "SUMO\nSimulator", "Runtime Control\nvia TraCI"]
    y, h = 12, 60
    for x, w, t in zip(xs, ws, labels):
        f.add(Box(x, y, w, h, sw=1.3), Text(x, y, w, h, t, size=13))
    for i in range(6):
        ay = y + h / 2 if i != 3 else y + 22
        f.add(arrow((xs[i] + ws[i], ay), (xs[i + 1], ay)))
    f.add(Box(520, 102, 140, 56, sw=1.3), Text(520, 102, 140, 56, "Traffic\nScenarios", size=13))
    f.add(arrow((660, 130), (680, 130), (680, y + 44), (700, y + 44)))
    return f


# ============================================================================
# Fig. 2  Three-tier architecture with timescales
# ============================================================================
def fig2() -> Fig:
    f = Fig("fig2_architecture", 1240, 668)
    cols = [(12, 275), (358, 245), (666, 255), (992, 238)]     # (x, w) of the four boxes
    heads = ["L3 – CITY LAYER\n(MACRO)", "L2 – AREA LAYER\n(MESO)", "L1 – WARD LAYER\n(MICRO)",
             "ENVIRONMENT\n(MICRO)"]
    by, bh = 58, 278
    for (x, w), t in zip(cols, heads):
        f.add(Text(x, 2, w, 44, t, size=16, bold=True))
        f.add(Box(x, by, w, bh, sw=1.6))

    def titled(x, w, title, sub):
        f.add(Text(x, by + 8, w, 22, title, size=16, bold=True),
              Text(x, by + 31, w, 20, sub, size=14),
              hline(x + 12, x + w - 12, by + 60))

    def row(x, label, y, lines, sizes=None, lab_w=70):
        f.add(Text(x + 12, y, lab_w, 20, label, size=14.5, align="left", valign="top"),
              Text(x + 12 + lab_w, y, 12, 20, ":", size=14.5, align="left", valign="top"))
        yy = y
        for k, ln in enumerate(lines):
            s = (sizes or [14.5] * len(lines))[k]
            f.add(Text(x + 30 + lab_w, yy, 300, s * 1.2, ln, size=s, align="left", valign="top"))
            yy += s * 1.2 + (0 if k < len(lines) - 1 else 0)
        return yy

    x, w = cols[0]
    titled(x, w, "NetworkX Optimisation", "(Graph Flow Solver)")
    row(x, "Input", by + 74, ["Area summaries", "(mean congestion,", "throughput,", "incident severity)"])
    row(x, "Output", by + 178, ["Capacity caps", "({i:c}{_:cap} ∈ [0.2, 1.0])"])
    row(x, "Update", by + 240, ["Every 120 s"])

    x, w = cols[1]
    titled(x, w, "STGCNN Forecaster", "(Spatio-Temporal GNN)")
    row(x, "Input", by + 74, ["Ward traffic states", "(sequence over ward graph)"], [14.5, 9.5])
    row(x, "Output", by + 132, ["Predicted ward", "pressure 30 s", "ahead ({i:p}{_:GNN})"])
    row(x, "Update", by + 222, ["Every 60 s"])

    x, w = cols[2]
    titled(x, w, "RL Policy (PPO)", "(Semantic Control)")
    row(x, "Input", by + 74, ["Previous 30 × 1-s", "state frames", "(7 features per frame:",
                              "congestion, queue, speed,", "inflow, outflow, incident,", "ambulance)"],
        [14.5, 14.5, 10.5, 10.5, 10.5, 10.5])
    row(x, "Output", by + 186, ["Semantic ward", "action", "(e.g., reroute, throttle,", "priority, etc.)"],
        [14.5, 14.5, 10.5, 10.5])
    row(x, "Update", by + 254, ["Every 30 s"])

    x, w = cols[3]
    titled(x, w, "SUMO + TraCI", "(Microscopic Simulator)")
    for k, t in enumerate(["•  Vehicles & Routes", "•  Traffic Signals", "•  Incidents (Breakdowns)",
                           "•  Ambulance &\n    Aggressive Drivers"]):
        f.add(Text(x + 16, by + 74 + k * 28, w - 20, 20, t, size=14.5, align="left", valign="top"))
    f.add(Text(x + 16, by + 238, w - 20, 20, "Simulation Step : 1 s", size=14.5, align="left", valign="top"))

    # top-down arrows with labels
    ay = by + 120
    for (x1, w1), (x2, _), lab in zip(cols, cols[1:], ["Capacity\nCaps", "Predicted\nPressure",
                                                       "Control /\nRouting\nAction"]):
        f.add(arrow((x1 + w1, ay), (x2, ay)))
        n = lab.count("\n") + 1
        f.add(Text(x1 + w1, ay - 6 - n * 15.6, x2 - x1 - w1, n * 15.6, lab, size=12.5))

    # bottom-up dashed feedback
    yb, yl = by + bh, by + bh + 36
    f.add(arrow((445, yb), (445, yl), (148, yl), (148, yb), dashed=True))
    f.add(arrow((775, yb), (775, yl), (488, yl), (488, yb), dashed=True))
    f.add(arrow((1110, yb), (1110, yl), (815, yl), (815, yb), dashed=True))
    f.add(Text(150, yl + 4, 295, 54, "Area Summaries\n(congestion, throughput,\nincident severity)", size=14))
    f.add(Text(488, yl + 4, 287, 36, "Aggregated Ward Metrics\n(e.g., queue, speed, incidents)", size=14))
    f.add(Text(815, yl + 4, 295, 20, "Traffic States (1-s)", size=14))

    # legend
    ly = 456
    f.add(Box(12, ly - 18, 790, 36, rounded=False, dashed=True, sw=1.2),
          Text(24, ly - 10, 85, 20, "LEGEND:", size=14, bold=True, align="left"),
          arrow((115, ly), (170, ly)), Text(177, ly - 10, 245, 20, "Top-down control / constraints", size=14,
                                            align="left"),
          arrow((440, ly), (495, ly), dashed=True),
          Text(502, ly - 10, 290, 20, "Bottom-up observations / summaries", size=14, align="left"))

    # timeline
    t0, t1, ty = 190, 1168, 521
    ticks = [t0 + (t1 - t0) * k / 4 for k in range(5)]
    f.add(Text(12, ty - 22, 120, 22, "TIME (s)", size=15, bold=True, align="left"),
          arrow((t0, ty), (1232, ty)))
    for k, tx in enumerate(ticks):
        f.add(hline(tx, tx, ty) if False else Line([(tx, ty - 5), (tx, ty + 5)], arrow_end=False),
              Text(tx - 20, ty - 26, 40, 18, str(30 * k), size=14))
    rows = [("Ward Layer (PPO)", 533, [f"Decision {k} (30 s)" for k in range(1, 5)]),
            ("Area Layer (STGCN)", 577, ["Update 1 (60 s)", "Update 2 (60 s)"]),
            ("City Layer (Solver)", 621, ["Optimisation 1 (120 s)"])]
    for lab, ry, cells in rows:
        f.add(Text(12, ry, 175, 34, lab, size=14.5, bold=True, align="left"))
        n = len(cells)
        for k, c in enumerate(cells):
            cx0 = t0 + (t1 - t0) * k / n
            cx1 = t0 + (t1 - t0) * (k + 1) / n
            f.add(Box(cx0, ry, cx1 - cx0, 34, rounded=False, sw=1.2), Text(cx0, ry, cx1 - cx0, 34, c, size=14))
    return f


# ============================================================================
# Fig. 3  Area coordination <-> ward agents
# ============================================================================
def fig3() -> Fig:
    f = Fig("fig3_area_ward", 1035, 428)
    A = (198, 10, 214, 158)
    B = (607, 10, 262, 158)
    for (x, y, w, h), title, per, body in [
            (A, "WARD AGENTS (PPO)", "30 s", "Act in environment\n& observe traffic"),
            (B, "AREA COORDINATION (STGCN)", "60 s", "Predicts ward pressure\n({i:p}{_:GNN}) 30 s ahead")]:
        f.add(Box(x, y, w, h, sw=1.6),
              Text(x, y + 12, w, 22, title, size=15, bold=True),
              Text(x, y + 40, w, 22, per, size=15),
              hline(x + 20, x + w - 20, y + 70),
              Text(x, y + 80, w, 64, body, size=15))
    f.add(Text(2, 62, 156, 44, "From Environment\n(1-s traffic states)", size=14),
          arrow((160, 88), (198, 88)),
          arrow((869, 88), (900, 88)),
          Text(904, 62, 116, 44, "To Environment\n(via ward agents)", size=14, align="left"))
    f.add(arrow((412, 62), (607, 62)),
          Text(412, 2, 195, 54, "Aggregated Metrics\n(queue, speed,\nincident flags)", size=13),
          arrow((607, 100), (412, 100), dashed=True),
          Text(412, 112, 195, 20, "Predicted Pressure ({i:p}{_:GNN})", size=13.5),
          Text(412, 132, 195, 18, "Hierarchical penalty / pressure", size=11.5))
    ly = 210
    f.add(arrow((195, ly), (258, ly)), Text(268, ly - 10, 210, 20, "Bottom-Up (data/metrics)", size=14, align="left"),
          arrow((522, ly), (585, ly), dashed=True),
          Text(595, ly - 10, 260, 20, "Top-Down (predictions/penalties)", size=14, align="left"))
    t0, t1, ty = 148, 915, 283
    ticks = [t0 + (t1 - t0) * k / 4 for k in range(5)]
    f.add(Text(12, ty - 20, 110, 22, "Time (s)", size=15, bold=True, align="left"), arrow((t0, ty), (1004, ty)))
    for k, tx in enumerate(ticks):
        f.add(Line([(tx, ty - 5), (tx, ty + 5)], arrow_end=False), Text(tx - 20, ty - 26, 40, 18, str(30 * k), size=14))
    for lab, ry, rh, cells in [("Ward Agents\n(PPO)", 298, 54, [f"Decision {k}\n(30 s)" for k in range(1, 5)]),
                               ("Area STGCN", 366, 54, ["Update 1\n(60 s)", "Update 2\n(60 s)"])]:
        f.add(Text(12, ry, 130, rh, lab, size=15, bold=True, align="left"))
        n = len(cells)
        for k, c in enumerate(cells):
            cx0, cx1 = t0 + (t1 - t0) * k / n, t0 + (t1 - t0) * (k + 1) / n
            f.add(Box(cx0, ry, cx1 - cx0, rh, rounded=k in (0, n - 1), sw=1.2), Text(cx0, ry, cx1 - cx0, rh, c, size=14))
    return f


# ============================================================================
# Fig. 4  City controller <-> area layers
# ============================================================================
def fig4() -> Fig:
    f = Fig("fig4_city_area", 1000, 425)
    by, bh = 8, 225
    B = [(5, 220), (285, 220), (565, 205), (830, 165)]
    heads = [("AREA SUMMARIES", "(Every 120 s)"), ("INTER-AREA MACRO\nGRAPH", "(Areas = Nodes)"),
             ("CITY GRAPH FLOW\nSOLVER", "(Every 120 s)"), ("PER-AREA CAPACITY CAPS", "(Every 120 s)")]
    for k, ((x, w), (t, s)) in enumerate(zip(B, heads)):
        two = "\n" in t
        f.add(Box(x, by, w, bh, sw=1.6),
              Text(x, by + 6, w, 40 if two else 22, t, size=11.2 if k == 3 else 15, bold=True),
              Text(x, by + (48 if two else 30), w, 18, s, size=13),
              hline(x + 14, x + w - 14, by + (72 if two else 54)))
    for (x1, w1), (x2, _) in zip(B, B[1:]):
        f.add(arrow((x1 + w1, by + 118), (x2, by + 118)),
              Text(x1 + w1, by + 80, x2 - x1 - w1, 34, "Every\n120 s", size=13))
    x, w = B[0]
    for k, t in enumerate(["•  Mean congestion", "•  Total throughput", "•  Incident severity"]):
        f.add(Text(x + 18, by + 70 + k * 30, w - 24, 20, t, size=14.5, align="left", valign="top"))
    # macro graph
    nodes = {"L": (325, 138), "T": (395, 108), "B": (395, 170), "R": (465, 138)}
    for a, b in [("L", "T"), ("L", "B"), ("T", "R"), ("B", "R"), ("L", "R")]:
        f.add(Line([nodes[a], nodes[b]], arrow_end=False, sw=1.3))
    for cx, cy in nodes.values():
        f.add(Ellipse(cx - 11, cy - 11, 22, 22))
    f.add(Text(285, by + 182, 220, 36, "Edges = Cross-area road\nconnectivity", size=13))
    x, w = B[2]
    f.add(Text(x + 14, by + 84, w - 18, 36, "•  Detects high-pressure\n    areas", size=13.5, align="left", valign="top"),
          Text(x + 14, by + 130, w - 18, 36, "•  Balances inflow across\n    neighboring areas", size=13.5, align="left",
               valign="top"))
    x, w = B[3]
    f.add(Text(x, by + 60, w, 34, "Outputs capacity cap for\neach area", size=12.5),
          Box(x + 14, by + 104, w - 28, 40, sw=1.4),
          Text(x + 14, by + 104, w - 28, 40, "{i:C}{_:cap,a} ∈ [0.2, 1.0]", size=15),
          Text(x, by + 152, w, 20, "(Top-down constraint)", size=13))
    yb, yl = by + bh, by + bh + 26
    f.add(arrow((912, yb), (912, yl), (108, yl), (108, yb), dashed=True),
          Text(300, yl + 4, 400, 20, "Top-down capacity caps sent to areas", size=14))
    t0, ty = 105, 318
    step = 232
    ticks = [t0 + step * k for k in range(4)]
    f.add(Text(5, ty - 20, 100, 22, "TIME (s)", size=15, bold=True, align="left"), arrow((t0, ty), (985, ty)))
    for k, tx in enumerate(ticks):
        f.add(Line([(tx, ty - 5), (tx, ty + 5)], arrow_end=False),
              Text(tx - 5, ty - 26, 60, 18, "0" if k == 0 else f"{120 * k} s", size=14, align="left"))
    ry, rh = 332, 34
    f.add(Box(ticks[0], ry, ticks[3] - ticks[0], rh, sw=1.3))
    for k in range(3):
        if k:
            f.add(Line([(ticks[k], ry), (ticks[k], ry + rh)], arrow_end=False, sw=1.3))
        f.add(Text(ticks[k], ry, step, rh, f"Cycle {k + 1} (120 s)", size=14, bold=True),
              Text(ticks[k], ry + rh + 4, step, 36, "Collect area summaries\nand optimize caps", size=13))
    f.add(Text(ticks[3] + 30, ry, 110, rh, "• • •", size=16, bold=True),
          Text(ticks[3] + 5, ry + rh + 4, 190, 36, "Collect area summaries\nand optimize caps", size=13))
    return f


def main():
    warnings = []
    # Text enlargement per figure, so the printed text is as readable as in the original figures.
    text_scale = {"fig1_pipeline": 1.15, "fig2_architecture": 1.08, "fig3_area_ward": 1.05, "fig4_city_area": 1.05}
    for make in (fig1, fig2, fig3, fig4):
        fig = make()
        for it in fig.items:
            if isinstance(it, Text):
                k = text_scale[fig.name]
                cx, cy = it.x + it.w / 2, it.y + it.h / 2
                it.size *= k
                if it.align == "center":      # grow the cell around its centre
                    it.w *= k
                    it.x = cx - it.w / 2
                if it.valign == "middle":
                    it.h *= k
                    it.y = cy - it.h / 2
        write_drawio(fig, HERE / f"{fig.name}.drawio")
        write_svg(fig, HERE / f"{fig.name}.svg")
        write_png(fig, HERE / f"{fig.name}.png", warnings.append)
        print("wrote", fig.name)
    for w in warnings:
        print("WARNING", w)


if __name__ == "__main__":
    main()
