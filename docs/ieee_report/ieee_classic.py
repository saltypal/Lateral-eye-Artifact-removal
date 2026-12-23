"""Standard IEEE two-column layout (conference / Transactions look: Times 10 pt, centred small-caps headings, three-column
author block) with the same call interface as ieee_access.Paper, so build_final_report.py can emit either style."""
import re

from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

import ieee_docx
from ieee_docx import IEEE, ROMAN, _font


def _outline(p, lvl):
    """Mark a paragraph as a heading of level lvl (0 = top) so Word's navigation pane and TOC see it."""
    pPr = p._p.get_or_add_pPr(); o = OxmlElement("w:outlineLvl"); o.set(qn("w:val"), str(lvl)); pPr.append(o)
    return p


class Classic(IEEE):
    def __init__(self, *_):
        super().__init__()
        del self.h1, self.h2                      # IEEE keeps counters under these names; we want the methods
        self._n1 = 0; self._n2 = 0
        self._wide = False

    # ------------------------------------------------------------------ text helpers
    def _rich(self, p, text, size=10):
        size = size or 10
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})", text):
            if not tok:
                continue
            if tok.startswith("**"):
                r = _font(p.add_run(tok[2:-2]), size, bold=True)
            elif tok.startswith("*") and len(tok) > 1:
                r = _font(p.add_run(tok[1:-1]), size, italic=True)
            elif tok.startswith("_{"):
                r = _font(p.add_run(tok[2:-1]), size); r.font.subscript = True
            elif tok.startswith("^{"):
                r = _font(p.add_run(tok[2:-1]), size); r.font.superscript = True
            else:
                _font(p.add_run(tok), size)

    def _p(self, style, text="", size=None):
        """Only the equation-continuation line is requested by the builder."""
        p = self.doc.add_paragraph()
        if style == "Equation":
            p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(3)
            ts = p.paragraph_format.tab_stops
            ts.add_tab_stop(Inches(1.7), WD_TAB_ALIGNMENT.CENTER); ts.add_tab_stop(Inches(3.45), WD_TAB_ALIGNMENT.RIGHT)
        if text:
            self._rich(p, text, size)
        return p

    # ------------------------------------------------------------------ front matter
    def front(self, title, authors, affils, abstract, terms, note=None):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        _font(p.add_run(title), 24)
        # authors: three columns, borderless table: name, department, institution, e-mail
        recs = []
        for a in affils:
            a = re.sub(r"\^\{\d\}", "", a)
            m = re.match(r"(.*?), Amrita Vishwa Vidyapeetham, Bengaluru, India \(e-mail: (.*?)\)", a)
            dept, mail = (m.group(1), m.group(2)) if m else (a, "")
            recs.append((dept, mail))
        names = [re.sub(r"\^\{\d\}", "", n).strip().title().replace(" R", " R").replace("And ", "") for n in
                 re.split(r",\s*(?:AND\s+)?|\s+AND\s+", authors)]
        names = [n.replace("Satya Srinivas Paladugu", "Satya Srinivas Paladugu") for n in names if n]
        per = len(names) if len(names) <= 3 else -(-len(names) // -(-len(names) // 3))   # 4 authors: 2 + 2
        rows = -(-len(names) // per)
        t = self.doc.add_table(rows=rows, cols=per); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
        for i, (n, (dept, mail)) in enumerate(zip(names, recs)):
            c = t.cell(i // per, i % per); c.width = Inches(7.25 / per)
            if i >= per:
                c.paragraphs[0].paragraph_format.space_before = Pt(8)
            cp = c.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _font(cp.add_run(n), 11)
            for line, it in ((dept, True), ("Amrita Vishwa Vidyapeetham", True), ("Bengaluru, India", True), (mail, False)):
                q = c.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _font(q.add_run(line), 9, italic=it)
        sp = self.doc.add_paragraph(); sp.paragraph_format.space_after = Pt(6)
        self.two_col()                            # abstract sits in a single column
        # abstract
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _font(p.add_run("Abstract—"), 9, bold=True, italic=True); self._rich(p, abstract, 9)
        for r in p.runs[1:]:
            r.bold = True
        p.paragraph_format.space_after = Pt(4)
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _font(p.add_run("Index Terms—"), 9, bold=True, italic=True); _font(p.add_run(terms), 9, bold=True)
        p.paragraph_format.space_after = Pt(4)
        if note:
            n = self.doc.add_paragraph(); n.paragraph_format.space_after = Pt(4); _font(n.add_run(note), 8, italic=True)

    # ------------------------------------------------------------------ body
    def h1(self, text):
        self._leave_wide()
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4); p.paragraph_format.keep_with_next = True
        self._n1 += 1; self._n2 = 0
        _font(p.add_run(f"{ROMAN[self._n1 - 1]}. "), 10); _font(p.add_run(text), 10, caps=True); _outline(p, 0)

    def h2(self, text):
        self._leave_wide()
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
        _font(p.add_run(f"{chr(65 + self._n2)}. {text}"), 10, italic=True); _outline(p, 1)
        self._n2 += 1

    def h3(self, text):
        self._leave_wide()
        p = self.doc.add_paragraph(); p.paragraph_format.keep_with_next = True
        _font(p.add_run(text), 10, italic=True); _outline(p, 2)

    def heading(self, text):                      # used by IEEE.references
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4); p.paragraph_format.keep_with_next = True
        _font(p.add_run(text), 10, caps=True); _outline(p, 0)

    def para(self, text, first=False):
        self._leave_wide()
        return super().para(text, indent=not first)

    def bullets(self, items):
        self._leave_wide()
        super().bullets(items, 10)

    def equation(self, text):
        self._leave_wide()
        self.eq += 1
        p = self._p("Equation"); p.paragraph_format.space_before = Pt(3)
        self._rich(p, "\t" + text); _font(p.add_run(f"\t({self.eq})"), 10)
        for r in p.runs[:-1]:
            r.italic = True
        return self.eq

    # ------------------------------------------------------------------ floats
    def _wide_on(self, wide):
        """Back-to-back wide items share one single-column section; the two-column layout comes back lazily."""
        if wide and not getattr(self, "_in_wide", False):
            self.one_col(); self._in_wide = True
        elif not wide:
            self._leave_wide()

    def _wide_off(self, wide):
        pass

    def _leave_wide(self):
        if getattr(self, "_in_wide", False):
            self.two_col(); self._in_wide = False

    def figure(self, path, caption, width=3.45, wide=False):
        self._wide_on(wide)
        super().figure(path, caption, min(width, 7.2))
        self._wide_off(wide)
        return self.fig

    def table(self, title, header, rows, widths, note=None, size=7.5, wide=False):
        self._wide_on(wide)
        super().table(title, header, rows, widths, note, size)
        t = self.doc.tables[-1]
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(lay)
        for c, w in enumerate(widths):
            t.columns[c].width = Inches(w)
        self._wide_off(wide)
        return self.tab

    def references(self, refs):
        self._leave_wide()
        super().references([re.sub(r"^\[\d+\]\s*", "", r) for r in refs])
