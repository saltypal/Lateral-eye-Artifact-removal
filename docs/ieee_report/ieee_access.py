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

import omml

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX", "XXI", "XXII", "XXIII", "XXIV"]

TEXT_W, COL_W = 6.95, 3.32          # inches: full text width and one column of the template (with a hair of slack)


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
        self._p("H1_List (No Space)" if self.first_h1 else "H1_List (Space)", text.upper()).paragraph_format.keep_with_next = True
        self.first_h1 = False; self.first_h2 = True

    def h2(self, text):
        if self.first_h2:
            self.h2n = 0
        p = self._p("H2_First" if self.first_h2 else "H2_Cont", f"{chr(65 + self.h2n)}. " + text.upper())
        num = OxmlElement("w:numPr"); il = OxmlElement("w:ilvl"); il.set(qn("w:val"), "0")
        ni = OxmlElement("w:numId"); ni.set(qn("w:val"), "0"); num.append(il); num.append(ni)
        p._p.get_or_add_pPr().insert(1, num)
        if not self._wide_before():      # LibreOffice moves a wide float to a new page when the heading after it is kept
            p.paragraph_format.keep_with_next = True
        self.h2n += 1
        self.first_h2 = False

    def _wide_before(self):
        """True when the paragraph before the last one closes a wide figure or table section."""
        prev = self.doc.paragraphs[-1]._p.getprevious()
        return prev is not None and prev.find(qn("w:pPr") + "/" + qn("w:sectPr")) is not None

    def h3(self, text):
        self._p("H3", text).paragraph_format.keep_with_next = True

    def para(self, text, first=False):
        return self._p("PARA" if first else "PARA_Indent", text)

    def bullets(self, items):
        for it in items:
            p = self._p("PARA_Indent", "• " + it)
            p.paragraph_format.left_indent = Inches(0.15); p.paragraph_format.first_line_indent = Inches(-0.1)

    def equation(self, xml):
        self.eq += 1
        omml.numbered(self.doc, xml, self.eq, COL_W)
        return self.eq

    def figure(self, path, caption, width=3.45, wide=False):
        if wide:
            self._section_break(self.sect_final)
        p = self.doc.add_paragraph(style="Figure Caption"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(6)
        # never wider than the text area: LibreOffice and Word clip the right edge or misplace the caption otherwise
        p.add_run().add_picture(str(path), width=Inches(min(width, TEXT_W if wide else COL_W)))
        c = self._p("Fig Caption", caption)
        c.paragraph_format.space_before = Pt(4); c.paragraph_format.space_after = Pt(8)
        self.fig += 1
        if wide:
            self._section_break(self.sect_one)
        return self.fig

    def table(self, title, header, rows, widths, note=None, size=7.5, wide=False):
        if wide:
            self._section_break(self.sect_final)
        self.tab += 1
        # number and title in one paragraph, so a page break can never come between them
        p = self._p("Table Title", f"TABLE {ROMAN[self.tab - 1]}"); p.runs[-1].add_break(); self._rich(p, title.upper())
        p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        k = min(1.0, (TEXT_W if wide else COL_W) / sum(widths))
        omml.set_table(t, [w * k for w in widths])
        for r, vals in enumerate([header] + rows):
            for c, v in enumerate(vals):
                cp = t.cell(r, c).paragraphs[0]; cp.style = self.doc.styles["Normal"]
                cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.space_after = Pt(0); cp.paragraph_format.space_before = Pt(0)
                txt = str(v)
                self._rich(cp, txt.strip("*"), size)
                if r == 0 or txt.startswith("**"):
                    for run in cp.runs:
                        run.bold = True
        self._rules(t)
        omml.keep_table(t, bool(note) and not wide)
        if note:
            n = self._p("Normal"); self._rich(n, note, 7)
            n.paragraph_format.space_before = Pt(2); n.paragraph_format.space_after = Pt(8)
        else:
            n = self.doc.add_paragraph(); n.paragraph_format.space_after = Pt(0)
            n.paragraph_format.line_spacing = Pt(8)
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
        # "FIGURE n." followed by a space; the template's tab leaves a wide gap from Fig. 10 on
        for lvl in self.doc.part.numbering_part.element.iter(qn("w:lvl")):
            st = lvl.find(qn("w:pStyle"))
            if st is not None and st.get(qn("w:val")) == "FigCaption":
                suff = OxmlElement("w:suff"); suff.set(qn("w:val"), "space"); st.addnext(suff)
                tabs = lvl.find(qn("w:pPr")).find(qn("w:tabs"))
                if tabs is not None:
                    lvl.find(qn("w:pPr")).remove(tabs)
        # the template types page numbers as plain digits; make them live PAGE fields
        for rel in self.doc.part.rels.values():
            if rel.reltype.endswith("/footer"):
                for t in list(rel.target_part.element.iter(qn("w:t"))):
                    if (t.text or "").strip().isdigit():
                        r = t.getparent(); r.remove(t); prev = r
                        for kind in ("begin", "instr", "separate", "text", "end"):
                            n = OxmlElement("w:r")
                            if r.rPr is not None:
                                n.append(copy.deepcopy(r.rPr))
                            if kind == "instr":
                                e = OxmlElement("w:instrText"); e.text = " PAGE "
                            elif kind == "text":
                                e = OxmlElement("w:t"); e.text = "1"
                            else:
                                e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind)
                            n.append(e); prev.addnext(n); prev = n
                    elif "2017" in (t.text or ""):
                        t.text = t.text.replace("2017", "2026")
        omml.tidy(self.doc.element); omml.tidy(self.doc.styles.element)
        self.doc.save(str(path))
