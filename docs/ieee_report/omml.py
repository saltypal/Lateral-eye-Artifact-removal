"""Native Word equations (OMML): small builders that return XML strings, plus the numbered one-row equation layout and a
clean-up pass that puts table, paragraph and section properties in the order the Word schema requires."""
from xml.sax.saxutils import escape

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def t(s, plain=False):
    """Text run: italic variables by default, upright when plain (names such as SNR, units, numbers)."""
    sty = "<m:rPr><m:nor/></m:rPr>" if plain else ""
    return (f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="20"/>'
            f'<w:szCs w:val="20"/></w:rPr><m:t xml:space="preserve">{escape(s)}</m:t></m:r>')


def p(s):
    return t(s, True)


def _x(v):
    return v if v.startswith("<m:") else t(v)


def sub(b, s):
    return f"<m:sSub><m:e>{_x(b)}</m:e><m:sub>{_x(s)}</m:sub></m:sSub>"


def sup(b, s):
    return f"<m:sSup><m:e>{_x(b)}</m:e><m:sup>{_x(s)}</m:sup></m:sSup>"


def subsup(b, s, u):
    return f"<m:sSubSup><m:e>{_x(b)}</m:e><m:sub>{_x(s)}</m:sub><m:sup>{_x(u)}</m:sup></m:sSubSup>"


def frac(a, b):
    return f"<m:f><m:num>{_x(a)}</m:num><m:den>{_x(b)}</m:den></m:f>"


def hat(b):
    return f'<m:acc><m:accPr><m:chr m:val="&#770;"/></m:accPr><m:e>{_x(b)}</m:e></m:acc>'


def total(e, lo=None, hi=None):
    """Sum with limits above and below."""
    pr = ('<m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>' + ('' if lo else '<m:subHide m:val="1"/>')
          + ('' if hi else '<m:supHide m:val="1"/>') + '</m:naryPr>')
    return (f"<m:nary>{pr}<m:sub>{_x(lo) if lo else ''}</m:sub><m:sup>{_x(hi) if hi else ''}</m:sup>"
            f"<m:e>{_x(e)}</m:e></m:nary>")


def wrap(e, a="(", b=")"):
    """Brackets that grow with their content."""
    return (f'<m:d><m:dPr><m:begChr m:val="{a}"/><m:endChr m:val="{b}"/></m:dPr><m:e>{_x(e)}</m:e></m:d>')


def under(name, lim):
    """Operator with its variable underneath, e.g. min over u."""
    return f"<m:limLow><m:e>{p(name)}</m:e><m:lim>{_x(lim)}</m:lim></m:limLow>"


def numbered(doc, eq, n, width):
    """Equation with its number at the right edge of the column. A list gives several left-aligned lines (Word's own
    alignment marks show up as '&' in LibreOffice, so each line is its own row and the number spans them)."""
    rows = eq if isinstance(eq, list) else [eq]
    tb = doc.add_table(rows=len(rows), cols=2); tb.autofit = False
    set_table(tb, (width - 0.36, 0.36), margin=0)
    for i, xml in enumerate(rows):
        cell = tb.cell(i, 0); cell.vertical_alignment = 1
        q = cell.paragraphs[0]; many = len(rows) > 1
        q.alignment = WD_ALIGN_PARAGRAPH.LEFT if many else WD_ALIGN_PARAGRAPH.CENTER
        if many:
            q.paragraph_format.left_indent = Inches(0.1 if i == 0 else 0.35)
        q.paragraph_format.space_before = Pt(5 if i == 0 else 1); q.paragraph_format.space_after = Pt(5 if i == len(rows) - 1 else 1)
        if i < len(rows) - 1:
            q.paragraph_format.keep_with_next = True
        _mark_size(q)
        q._p.append(parse_xml(f'<m:oMathPara {M} {nsdecls("w")}><m:oMathParaPr><m:jc m:val="{"left" if many else "center"}"/>'
                              f"</m:oMathParaPr><m:oMath>{xml}</m:oMath></m:oMathPara>"))
    b = tb.cell(0, 1).merge(tb.cell(len(rows) - 1, 1)) if len(rows) > 1 else tb.cell(0, 1)
    b.vertical_alignment = 1
    r = b.paragraphs[0]; r.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = r.add_run(f"({n})"); run.font.size = Pt(10)


def _mark_size(q, half_points="20"):
    """10 pt on the paragraph mark: LibreOffice sizes a formula from it."""
    ppr = q._p.get_or_add_pPr(); rpr = OxmlElement("w:rPr")
    for tag in ("w:sz", "w:szCs"):
        e = OxmlElement(tag); e.set(qn("w:val"), half_points); rpr.append(e)
    ppr.append(rpr)


# ------------------------------------------------------------------------------------------------ tables
def set_table(tb, widths, margin=0.04):
    """Fixed column widths, cell side margins, rows that never split."""
    pr = tb._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout", "w:tblCellMar"):
        for e in pr.findall(qn(tag)):
            pr.remove(e)
    w = OxmlElement("w:tblW"); w.set(qn("w:w"), str(round(sum(widths) * 1440))); w.set(qn("w:type"), "dxa"); pr.append(w)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); pr.append(lay)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        m = OxmlElement(f"w:{side}"); m.set(qn("w:w"), str(round(margin * 1440))); m.set(qn("w:type"), "dxa"); mar.append(m)
    pr.append(mar)
    for c, wd in enumerate(widths):
        tb.columns[c].width = Inches(wd)
    for row in tb.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for c, wd in enumerate(widths):
            row.cells[c].width = Inches(wd)


def keep_table(tb, with_note=False):
    """Header row repeats if the table ever breaks; rows stay together (and with the note below, if asked)."""
    tb.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for row in tb.rows if with_note else tb.rows[:-1]:
        for cell in row.cells:
            for q in cell.paragraphs:
                q.paragraph_format.keep_with_next = True


# ------------------------------------------------------------------------------------------------ schema order
ORDER = {
    "w:tblPr": "tblStyle tblpPr tblOverlap bidiVisual tblStyleRowBandSize tblStyleColBandSize tblW jc tblCellSpacing "
               "tblInd tblBorders shd tblLayout tblCellMar tblLook tblCaption tblDescription",
    "w:tcPr": "cnfStyle tcW gridSpan hMerge vMerge tcBorders shd noWrap tcMar textDirection tcFitText vAlign hideMark",
    "w:pPr": "pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs "
             "suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi adjustRightInd "
             "snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection textAlignment "
             "textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange",
    "w:sectPr": "headerReference footerReference footnotePr endnotePr type pgSz pgMar paperSrc pgBorders lnNumType "
                "pgNumType cols formProt vAlign noEndnote titlePg textDirection bidi rtlGutter docGrid printerSettings",
}


def tidy(root):
    for tag, order in ORDER.items():
        rank = {qn("w:" + n): i for i, n in enumerate(order.split())}
        for el in root.iter(qn(tag)):
            kids = sorted(el, key=lambda k: rank.get(k.tag, 99))
            if kids != list(el):
                for k in kids:
                    el.remove(k)
                for k in kids:
                    el.append(k)


def typeset(text):
    """Plain-typed maths in running text to real subscripts, superscripts and minus signs."""
    import re
    text = re.sub(r"(?<![A-Za-z_/@])([uωmβekLREP])_(k|a|H|V|b|sup|SNR|art|band|HFD|idt|rest|keep|eog|adv|fm|out|clean)"
                  r"(?![A-Za-z_])(\^A)?", lambda m: f"*{m[1]}*_{{{m[2]}}}" + ("^{A}" if m[3] else ""), text)
    text = re.sub("⁻[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^{" + m[0].translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "−0123456789")) + "}", text)
    text = text.replace("₁₀", "_{10}")
    text = text.replace("|r|", "|\u2060r\u2060|")          # word joiners: never break inside |r|
    return re.sub(r"(?<![\w.,)–−-])-(?=\d)", "−", text)
