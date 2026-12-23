"""Write a paper into the IEEE Access Word template (2024) with its own styles (python-docx).

The template body is cleared; its page setup, headers/footers and styles are kept. Section 1 (title block) is one
column, the rest two columns; wide figures get a one-column continuous section.
"""
import copy
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX", "XXI", "XXII", "XXIII", "XXIV"]


class Paper:
    def __init__(self, template):
        self.doc = Document(template)
        body = self.doc.element.body
        secs = [p.pPr.sectPr for p in body.iter(qn("w:p")) if p.pPr is not None and p.pPr.sectPr is not None]
        self.sect_one = copy.deepcopy(secs[0])                      # one column, title block
        self.sect_final = copy.deepcopy(body.sectPr)                  # two columns
        for el in list(body):
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        self.tab = 0; self.fig = 0; self.eq = 0; self.first_h2 = True; self.first_h1 = True

    # ----------------------------------------------------------------------- helpers
    def _p(self, style, text="", size=None):
        p = self.doc.add_paragraph(style=style)
        if text:
            self._rich(p, text, size)
        return p

    def _rich(self, p, text, size=None):
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})", text):
            if not tok:
                continue
            if tok.startswith("**"):
                r = p.add_run(tok[2:-2]); r.bold = True
            elif tok.startswith("*") and len(tok) > 1:
                r = p.add_run(tok[1:-1]); r.italic = True
            elif tok.startswith("_{"):
                r = p.add_run(tok[2:-1]); r.font.subscript = True
            elif tok.startswith("^{"):
                r = p.add_run(tok[2:-1]); r.font.superscript = True
            else:
                r = p.add_run(tok)
            if size:
                r.font.size = Pt(size)

    def _section_break(self, sect):
        p = self.doc.add_paragraph()
        s = copy.deepcopy(sect)
        t = s.find(qn("w:type"))
        if t is None:
            t = OxmlElement("w:type"); s.insert(0, t)
        t.set(qn("w:val"), "continuous")
        p._p.get_or_add_pPr().append(s)
        p.paragraph_format.space_after = Pt(0)

    # ----------------------------------------------------------------------- front matter
    def front(self, title, authors, affils, abstract, terms, note=None):
        self._p("Paper Title", title)
        self._p("AU", authors)
        for a in affils:                            # affiliations stacked tightly, a gap before the note
            self._p("PI", a).paragraph_format.space_after = Pt(2)
        if note:
            self._p("PI", note).paragraph_format.space_before = Pt(6)
        p = self._p("Abstract"); r = p.add_run("ABSTRACT "); r.bold = True; self._rich(p, abstract)
        p = self._p("IT"); r = p.add_run("INDEX TERMS "); r.bold = True; self._rich(p, terms)
        self._section_break(self.sect_one)          # end of the one-column title block

    # ----------------------------------------------------------------------- body
    def h1(self, text):
        self._p("H1_List (No Space)" if self.first_h1 else "H1_List (Space)", text.upper())
        self.first_h1 = False; self.first_h2 = True

    def h2(self, text):
        if self.first_h2:
            self.h2n = 0
        p = self._p("H2_First" if self.first_h2 else "H2_Cont", f"{chr(65 + self.h2n)}. " + text.upper())
        num = OxmlElement("w:numPr"); il = OxmlElement("w:ilvl"); il.set(qn("w:val"), "0")
        ni = OxmlElement("w:numId"); ni.set(qn("w:val"), "0"); num.append(il); num.append(ni)
        p._p.get_or_add_pPr().insert(1, num)
        self.h2n += 1
        self.first_h2 = False

    def h3(self, text):
        self._p("H3", text)

    def para(self, text, first=False):
        return self._p("PARA" if first else "PARA_Indent", text)

    def bullets(self, items):
        for it in items:
            p = self._p("PARA_Indent", "• " + it)
            p.paragraph_format.left_indent = Inches(0.15); p.paragraph_format.first_line_indent = Inches(-0.1)

    def equation(self, text):
        self.eq += 1
        p = self._p("Equation")
        self._rich(p, "\t" + text); p.add_run(f"\t({self.eq})")
        return self.eq

    def figure(self, path, caption, width=3.45, wide=False):
        if wide:
            self._section_break(self.sect_final)
        if wide:
            # A wide figure and its caption sit in one borderless, unsplittable table cell, so they move to a new page
            # together; as loose paragraphs after a section break, LibreOffice drew the caption over the picture.
            t = self.doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
            trPr = t.rows[0]._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trPr.append(cs)
            mar = OxmlElement("w:tblCellMar")
            for side in ("left", "right"):
                m = OxmlElement(f"w:{side}"); m.set(qn("w:w"), "0"); m.set(qn("w:type"), "dxa"); mar.append(m)
            t._tbl.tblPr.append(mar)
            cell = t.cell(0, 0); cell.width = Inches(width)
            p = cell.paragraphs[0]; p.style = self.doc.styles["Figure Caption"]
            cap = cell.add_paragraph(style="Fig Caption"); self._rich(cap, caption)
        else:
            p = self.doc.add_paragraph(style="Figure Caption")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(str(path), width=Inches(width))
        if not wide:
            self._p("Fig Caption", caption)
        self.fig += 1
        if wide:
            self._section_break(self.sect_one)
        return self.fig

    def table(self, title, header, rows, widths, note=None, size=7.5, wide=False):
        if wide:
            self._section_break(self.sect_final)
        self.tab += 1
        p = self._p("Table Title", f"TABLE {ROMAN[self.tab - 1]}"); p.paragraph_format.keep_with_next = True
        p = self._p("Table Title", title.upper()); p.paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for c, w in enumerate(widths):
            t.columns[c].width = Inches(w)
        tblW = t._tbl.tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW"); t._tbl.tblPr.append(tblW)
        tblW.set(qn("w:w"), str(int(sum(widths) * 1440))); tblW.set(qn("w:type"), "dxa")
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(lay)
        for r, vals in enumerate([header] + rows):
            for c, v in enumerate(vals):
                cell = t.cell(r, c); cell.width = Inches(widths[c])
                cp = cell.paragraphs[0]; cp.style = self.doc.styles["Normal"]
                cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.space_after = Pt(0); cp.paragraph_format.space_before = Pt(0)
                txt = str(v); bold = r == 0 or txt.startswith("**")
                run = cp.add_run(txt.strip("*")); run.font.size = Pt(size); run.bold = bold
        self._rules(t)
        if note:
            n = self._p("Normal"); self._rich(n, note, 7); n.paragraph_format.space_after = Pt(6)
        else:
            self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        if wide:
            self._section_break(self.sect_one)
        return self.tab

    def _rules(self, t):
        pr = t._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for edge, on in (("top", 1), ("bottom", 1), ("left", 0), ("right", 0), ("insideH", 0), ("insideV", 0)):
            e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single" if on else "nil"); e.set(qn("w:sz"), "6")
            e.set(qn("w:color"), "000000"); b.append(e)
        pr.append(b)
        for cell in t.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr(); tb = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000"); tb.append(e); tcPr.append(tb)

    def references(self, refs):
        self._p("H1", "REFERENCES")
        for r in refs:
            self._p("References", r)

    def save(self, path):
        for name, lvl in (("H1", 0), ("H1_List (Space)", 0), ("H1_List (No Space)", 0), ("H2_First", 1), ("H2_Cont", 1),
                          ("H3", 2)):
            try:
                pPr = self.doc.styles[name].element.get_or_add_pPr()
            except KeyError:
                continue
            for o in pPr.findall(qn("w:outlineLvl")):
                pPr.remove(o)
            o = OxmlElement("w:outlineLvl"); o.set(qn("w:val"), str(lvl)); pPr.append(o)
        self.doc.save(str(path))
