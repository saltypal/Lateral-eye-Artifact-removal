"""Minimal IEEE two-column layout helpers for python-docx (Times 10 pt, US Letter, IEEE margins)."""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

FONT = "Times New Roman"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX", "XXI", "XXII", "XXIII", "XXIV"]


def _font(run, size=10, bold=False, italic=False, caps=False):
    run.font.name = FONT; run.font.size = Pt(size); run.bold = bold; run.italic = italic
    run.font.small_caps = caps
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(k), FONT)
    return run


def _cols(section, n, space_in=0.24):
    sp = section._sectPr
    for c in sp.findall(qn("w:cols")):
        sp.remove(c)
    cols = OxmlElement("w:cols"); cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(int(space_in * 1440)))
    sp.append(cols)


class IEEE:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = FONT; st.font.size = Pt(10)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = st.paragraph_format; pf.space_after = Pt(0); pf.space_before = Pt(0); pf.line_spacing = 1.0
        s = self.doc.sections[0]
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.top_margin, s.bottom_margin = Inches(0.75), Inches(1.0)
        s.left_margin = s.right_margin = Inches(0.625)
        self.h1 = 0; self.h2 = 0; self.tab = 0; self.fig = 0; self.eq = 0
        _cols(s, 1)

    # ---------------------------------------------------------------- sections
    def two_col(self):
        s = self.doc.add_section(WD_SECTION.CONTINUOUS); _cols(s, 2)

    def one_col(self):
        s = self.doc.add_section(WD_SECTION.CONTINUOUS); _cols(s, 1)

    # ---------------------------------------------------------------- text
    def title(self, text, authors, affil):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _font(p.add_run(text), 22); p.paragraph_format.space_after = Pt(10)
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _font(p.add_run(authors), 11)
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _font(p.add_run(affil), 9, italic=True); p.paragraph_format.space_after = Pt(12)

    def abstract(self, text, terms):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _font(p.add_run("Abstract—"), 9, bold=True, italic=True); _font(p.add_run(text), 9, bold=True)
        p.paragraph_format.space_after = Pt(6)
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _font(p.add_run("Index Terms—"), 9, bold=True, italic=True); _font(p.add_run(terms), 9, bold=True)
        p.paragraph_format.space_after = Pt(6)

    def heading(self, text):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4); p.paragraph_format.keep_with_next = True
        if text.lower() in ("references", "acknowledgment"):
            _font(p.add_run(text), 10, caps=True)
        else:
            _font(p.add_run(f"{ROMAN[self.h1]}. "), 10); _font(p.add_run(text), 10, caps=True)
            self.h1 += 1
        self.h2 = 0

    def sub(self, text):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
        _font(p.add_run(f"{chr(65 + self.h2)}. {text}"), 10, italic=True)
        self.h2 += 1

    def para(self, text, indent=True, size=10):
        """Plain paragraph; *word* gives italics, **word** bold."""
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if indent:
            p.paragraph_format.first_line_indent = Inches(0.14)
        self._rich(p, text, size)
        return p

    def _rich(self, p, text, size):
        import re
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if tok.startswith("**"):
                _font(p.add_run(tok[2:-2]), size, bold=True)
            elif tok.startswith("*") and len(tok) > 1:
                _font(p.add_run(tok[1:-1]), size, italic=True)
            elif tok:
                _font(p.add_run(tok), size)

    def bullets(self, items, size=10):
        for it in items:
            p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.18); p.paragraph_format.first_line_indent = Inches(-0.12)
            _font(p.add_run("• "), size); self._rich(p, it, size)

    def equation(self, text):
        self.eq += 1
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(3)
        ts = p.paragraph_format.tab_stops
        ts.add_tab_stop(Inches(1.7), WD_TAB_ALIGNMENT.CENTER); ts.add_tab_stop(Inches(3.45), WD_TAB_ALIGNMENT.RIGHT)
        _font(p.add_run("\t" + text), 10, italic=True); _font(p.add_run(f"\t({self.eq})"), 10)
        return self.eq

    # ---------------------------------------------------------------- floats
    def figure(self, path, caption, width=3.4):
        self.fig += 1
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6); p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(width))
        c = self.doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; c.paragraph_format.space_after = Pt(8)
        _font(c.add_run(f"Fig. {self.fig}.  "), 8); self._rich(c, caption, 8)
        return self.fig

    def table(self, title, header, rows, widths, note=None, size=8):
        self.tab += 1
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3); p.paragraph_format.keep_with_next = True
        _font(p.add_run(f"TABLE {ROMAN[self.tab - 1]}"), 8); p.runs[-1].add_break()   # one paragraph: never separated
        p.paragraph_format.space_after = Pt(3)
        _font(p.add_run(title), 8, caps=True)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for r, vals in enumerate([header] + rows):
            for c, v in enumerate(vals):
                cell = t.cell(r, c); cell.width = Inches(widths[c])
                cp = cell.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
                self._rich(cp, str(v).strip("*"), size)
                if r == 0 or (isinstance(v, str) and v.startswith("**")):
                    for run in cp.runs:
                        run.bold = True
        self._rules(t, len(rows))
        if note:
            n = self.doc.add_paragraph(); n.paragraph_format.space_after = Pt(6)
            self._rich(n, note, 7)
        else:
            self.doc.paragraphs[-1].paragraph_format.space_after = Pt(6)
        return self.tab

    def _rules(self, t, nrows):
        tbl = t._tbl; pr = tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for edge, on in (("top", 1), ("bottom", 1), ("left", 0), ("right", 0), ("insideH", 0), ("insideV", 0)):
            e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single" if on else "nil"); e.set(qn("w:sz"), "6"); e.set(qn("w:color"), "000000")
            b.append(e)
        pr.append(b)
        for cell in t.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr(); tb = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000"); tb.append(e); tcPr.append(tb)

    def references(self, refs):
        self.heading("References")
        for i, r in enumerate(refs, 1):
            p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.first_line_indent = Inches(-0.3)
            _font(p.add_run(f"[{i}]\t"), 8); self._rich(p, r, 8)

    def save(self, path):
        self.doc.save(str(path))
