"""LaTeX writer for the official IEEE Access class (ieeeaccess.cls), with the same call interface as ieee_access.Paper, so
build_final_report.py writes an Overleaf-ready project from the same text, numbers and figures as the Word versions."""
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
GREEK = dict(zip("αβγδθλτωσμρΔΣ", ["alpha", "beta", "gamma", "delta", "theta", "lambda", "tau", "omega", "sigma", "mu", "rho",
                                   "Delta", "Sigma"]))
MATH = {"−": "-", "×": r"\times ", "≥": r"\ge ", "≤": r"\le ", "≈": r"\approx ", "±": r"\pm ", "→": r"\to ", "‖": r"\|",
        "∂": r"\partial ", "½": r"\tfrac{1}{2}", "²": "^{2}", "·": r"\cdot ", "ŝ": r"\hat{s}", "â": r"\hat{a}", "ê": r"\hat{e}",
        "∈": r"\in ", "⌊": r"\lfloor ", "⌋": r"\rfloor ", "∑": r"\sum ", **{k: "\\" + v + " " for k, v in GREEK.items()}}
FUNCS = {"min", "max", "arg max", "tanh", "log", "median", "mean", "cov"}


def _m(s):
    """Math characters inside math mode."""
    return "".join(MATH.get(ch, ch) for ch in s)


# ------------------------------------------------------------------------------------------ OMML string -> LaTeX
def omml2tex(xml):
    root = ET.fromstring(f'<x xmlns:m="{M[1:-1]}" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{xml}</x>')
    return _kids(root)


def _kids(e):
    return "".join(_node(k) for k in e) if e is not None else ""


def _get(e, tag):
    return _kids(e.find(M + tag))


def _node(e):
    t = e.tag.replace(M, "")
    if t == "r":
        s = "".join(x.text or "" for x in e.iter(M + "t"))
        if e.find(f"{M}rPr/{M}nor") is None:
            return _m(s)
        out = ""
        for part in re.split(r"([A-Za-z][A-Za-z ]*[A-Za-z]|[A-Za-z])", s):      # upright words, plain operators
            w = part.strip()
            out += ("" if not part else r"\operatorname{" + w.replace("arg max", r"arg\,max") + "}" if w in FUNCS
                    else r"\mathrm{" + part.replace(" ", r"\ ") + "}" if re.fullmatch(r"[A-Za-z ]+", part) else _m(part.replace("    ", r"\quad ")))
        return out
    if t == "sSub":
        return f"{{{_get(e, 'e')}}}_{{{_get(e, 'sub')}}}"
    if t == "sSup":
        return f"{{{_get(e, 'e')}}}^{{{_get(e, 'sup')}}}"
    if t == "sSubSup":
        return f"{{{_get(e, 'e')}}}_{{{_get(e, 'sub')}}}^{{{_get(e, 'sup')}}}"
    if t == "f":
        return rf"\frac{{{_get(e, 'num')}}}{{{_get(e, 'den')}}}"
    if t == "acc":
        return rf"\hat{{{_get(e, 'e')}}}"
    if t == "limLow":
        return rf"\mathop{{{_get(e, 'e')}}}_{{{_get(e, 'lim')}}}"
    if t == "nary":
        lo, hi = _get(e, "sub"), _get(e, "sup")
        return r"\sum" + (f"_{{{lo}}}" if lo else "") + (f"^{{{hi}}}" if hi else "") + f" {_get(e, 'e')}"
    if t == "d":
        a, b = (e.find(f"{M}dPr/{M}{k}Chr").get(M + "val") for k in ("beg", "end"))
        return rf"\left{_m(a)}{_get(e, 'e')}\right{_m(b)}"
    return "" if t.endswith("Pr") else _kids(e)


# ------------------------------------------------------------------------------------------ running text -> LaTeX
TOK = re.compile(r"(\x01[^\x02]*\x02|https?://[^\s,]*[^\s,.]"                                             # ready-made LaTeX (citations, references)
                 r"|\*\*[^*]+\*\*"
                 r"|\*[^*]+\*(?:_\{[^}]+\}|\^\{[^}]+\})*"
                 r"|(?:10|[A-Za-z0-9)|])?(?:_\{[^}]+\}|\^\{[^}]+\})+)")


def raw(s):
    return f"\x01{s}\x02"


def _scripts(s):
    def one(m):
        b = _m(m[2])
        return f"{m[1]}{{{b if len(m[2]) <= 1 or re.fullmatch(r'[−0-9]+', m[2]) else chr(92) + 'mathrm{' + b + '}'}}}"
    return re.sub(r"([_^])\{([^}]+)\}", one, s)


def _plain(s):
    s = s.replace("\u2060", "").replace("\\", r"\textbackslash{}")
    s = re.sub(r"([&#_$%])", r"\\\1", s)
    s = re.sub(r"(?<=\d) \\%", r"\\%", s)                                          # IEEE: 16%, not 16 %
    s = s.replace("|r|", "$|r|$").replace("~", r"\textasciitilde{}")
    s = re.sub("[" + "".join(MATH) + "]", lambda m: f"${MATH[m[0]].strip()}$", s)
    for a, b in (("“", "``"), ("”", "''"), ("’", "'"), ("—", "---"), ("–", "--"), ("…", r"\ldots{}"), ("†", r"$\dagger$"),
                 ("•", r"\textbullet{}"), ("µ", r"$\mu$"), ("|", r"$|$"), ("<", "$<$"), (">", "$>$")):
        s = s.replace(a, b)
    s = re.sub(r"(?<=\d) (dB|Hz|ms|s|\$\\mu\$V)\b", r"~\1", s)
    return s.replace("$$", "")


def tex(text):
    out = []
    for tk in TOK.split(text):
        if not tk:
            continue
        if tk[0] == "\x01":
            out.append(tk[1:-1])
        elif tk.startswith("http"):
            out.append(r"\url{" + tk + "}")
        elif tk.startswith("**"):
            out.append(r"\textbf{" + tex(tk[2:-2]) + "}")
        elif tk.startswith("*") and len(tk) > 1:
            m = re.fullmatch(r"\*([^*]+)\*(.*)", tk, re.S)
            if m[2] or len(m[1]) == 1:
                out.append(f"${_m(m[1])}{_scripts(m[2])}$")
            else:
                out.append(r"\emph{" + tex(m[1]) + "}")
        elif re.search(r"[_^]\{", tk):
            i = min(k for k in (tk.find("_{"), tk.find("^{")) if k >= 0)
            out.append(_plain(tk[:i]) + f"${_scripts(tk[i:])}$")
        else:
            out.append(_plain(tk))
    return "".join(out)


BIO = r"""% IEEE Access prints a short biography and photo of every author here. Fill in and uncomment:
% \begin{IEEEbiography}[{\includegraphics[width=1in,height=1.25in,clip,keepaspectratio]{author1.png}}]{Satya Srinivas Paladugu}
% ...
% \end{IEEEbiography}
"""


class _Props:                                      # stands in for the Word document properties
    pass


class _Doc:
    tables = []
    core_properties = _Props()


class Latex:
    """Writes main.tex plus the class files and vector figures into one folder."""

    def __init__(self, template_dir, short_title):
        self.template = Path(template_dir); self.short = short_title
        self.out = []; self.tab = 0; self.fig = 0; self.eq = 0; self.doc = _Doc(); self.figs = []; self.next_label = None
        self.first_par = True

    # single-letter variables written plainly in the prose become italic math
    VARS = re.compile(r"(?<![A-Za-z0-9_*{|'’.])([KJCFOxstkbpe])(?= = | < | and α|, α|\(t\)| − [xsŝâ]|\)/|[ ,.;:)](?=\S)|$)")
    AFTER = re.compile(r"(?:cutoffs?|channel|sample|mode|capture|share|signal|band|setting|the input|input|artifact|feeds|With|gives|largest|score|every|of|for|\(|= |− )\s?$")

    def _italic(self, s):
        out, last = [], 0
        for m in self.VARS.finditer(s):
            nxt = s[m.end():m.end() + 3]
            if nxt in (" = ", " < ") or nxt.startswith(("(t)", " − ", ", α", ")/")) or s[m.end():m.end() + 6] == " and α" or self.AFTER.search(s[:m.start()]):
                out.append(s[last:m.start()] + f"*{m[1]}*"); last = m.end()
        return "".join(out) + s[last:]

    def _t(self, s, italic=True):
        import omml
        s = omml.typeset(self.resolve(s))
        return tex("".join(x if i % 2 else self._italic(x) for i, x in enumerate(re.split(r"(\x01[^\x02]*\x02|\*[^*]+\*(?:_\{[^}]+\}|\^\{[^}]+\})*)", s)))
                   if italic else s)

    def _bold(self, s):
        """Bold text with the math left upright weight: the class has no bold Greek."""
        return "".join(x if x.startswith("$") else (("~" if x[0] == " " else "") + rf"\textbf{{{x.strip()}}}" + (" " if x[-1] == " " else "") if x.strip() else x) for x in re.split(r"(\$[^$]+\$)", self._t(s, False)))

    @staticmethod
    def resolve(s):                                # replaced by the builder: @F:name@ and @T:key@ -> \ref
        return s

    # ------------------------------------------------------------------ front matter
    def front(self, title, authors, affils, abstract, terms, note=None):
        names = [a.strip() for a in re.split(r",\s*(?:AND\s+)?|\s+AND\s+", authors) if a.strip()]
        au = []
        for n in names:
            m = re.match(r"(.*)\^\{(\d)\}", n); au.append(rf"\uppercase{{{m[1].title()}}}\authorrefmark{{{m[2]}}}")
        adr = "\n".join(rf"\address[{i}]{{{self._t(re.sub(r'^\^\{\d\}', '', a))}}}" for i, a in enumerate(affils, 1))
        self.out.append(rf"""\history{{Date of publication xxxx 00, 0000, date of current version xxxx 00, 0000.}}
\doi{{10.1109/ACCESS.2026.0000000}}

\title{{{self._t(title)}}}
\author{{{", ".join(au[:-1])}, and {au[-1]}}}
{adr}

\markboth
{{Paladugu \headeretal: {self.short}}}
{{Paladugu \headeretal: {self.short}}}

\corresp{{{self._t(note)}}}

\begin{{abstract}}
{self._t(abstract)}
\end{{abstract}}

\begin{{keywords}}
{self._t(terms)}
\end{{keywords}}

\titlepgskip=-21pt

\maketitle
""")

    # ------------------------------------------------------------------ body
    def h1(self, s): self.out.append(f"\n\\section{{{self._t(s)}}}\n")
    def h2(self, s): self.out.append(f"\n\\subsection{{{self._t(s)}}}\n")
    def h3(self, s): self.out.append(f"\n\\subsubsection{{{self._t(s)}}}\n")

    def para(self, s, first=False):
        s = self._t(s)
        if self.first_par:
            w, rest = s.split(" ", 1); s = rf"\PARstart{{{w[0]}}}{{{w[1:]}}} {rest}"; self.first_par = False
        self.out.append(s + "\n")

    def bullets(self, items):
        self.out.append("\\begin{itemize}\n" + "\n".join(r"\item " + self._t(i) for i in items) + "\n\\end{itemize}\n")

    def equation(self, eq):
        self.eq += 1
        rows = [omml2tex(x).strip() for x in (eq if isinstance(eq, list) else [eq])]
        if len(rows) == 1:
            body = rows[0]
        else:
            first = re.sub(r"(?<![\\a-zA-Z])=", "&=", rows[0], count=1) if "=" in rows[0] else "&" + rows[0]
            rest = [(re.sub("=", "&=", x, count=1) if re.match(r"[^=]*[A-Za-z}]\s*=", x) else r"&\quad " + x) for x in rows[1:]]
            body = "\\begin{aligned}\n" + " \\\\\n".join([first] + rest) + "\n\\end{aligned}"
        self.out.append(f"\\begin{{equation}}\n{body}\n\\label{{eq:{self.eq}}}\n\\end{{equation}}\n")
        return self.eq

    def figure(self, path, caption, width=3.45, wide=False):
        path = Path(path); self.fig += 1; self.figs.append(path.stem)
        env = "figure*" if wide else "figure"
        w = rf"{min(1.0, width / 7.0):.2f}\textwidth" if wide else rf"{min(1.0, width / 3.45):.2f}\columnwidth"
        self.out.append(f"\\begin{{{env}}}[!t]\n\\centering\n\\includegraphics[width={w}]{{figures/{path.stem}.pdf}}\n"
                        f"\\caption{{{self._t(caption)}}}\n\\label{{fig:{path.stem}}}\n\\end{{{env}}}\n")
        return self.fig

    def table(self, title, header, rows, widths, note=None, size=7.5, wide=False):
        self.tab += 1
        env = "table*" if wide else "table"
        # long text columns wrap at their given width; number columns are centred
        def spec(c):
            longest = max(len(re.sub(r"[*_{}^]", "", str(r[c]))) for r in rows)
            if longest > 30 and not wide:
                return f"p{{{widths[c]:.2f}in}}"
            return "l" if c == 0 else "c"

        def head(h, c):
            """Break a header at spaces so it is not much wider than its column."""
            lim = max(9, max(len(re.sub(r"[*{}^_]", "", str(r[c]))) for r in rows)); lines = [""]
            for w in h.split():
                if lines[-1] and len(lines[-1]) + 1 + len(w) > lim:
                    lines.append("")
                lines[-1] = (lines[-1] + " " + w).strip()
            al = "l" if c == 0 else "c"
            return (self._bold(lines[0]) if len(lines) == 1 else
                    rf"\begin{{tabular}}[b]{{@{{}}{al}@{{}}}}" + r"\\ ".join(self._bold(x) for x in lines) + r"\end{tabular}")

        body = " \\\\\n".join(" & ".join(self._t(str(v), False) for v in r) for r in rows)
        self.out.append(
            f"\\begin{{{env}}}[!t]\n\\caption{{{self._bold(title)}}}\n\\label{{tab:{self.next_label}}}\n\\centering\n"
            f"\\footnotesize\n\\setlength{{\\tabcolsep}}{{{5 if wide else 3.2}pt}}\n\\renewcommand{{\\arraystretch}}{{1.08}}\n"
            f"\\begin{{tabular}}{{{''.join(spec(c) for c in range(len(header)))}}}\n\\toprule\n"
            + " & ".join(head(h, c) for c, h in enumerate(header)) + " \\\\\n\\midrule\n" + body + " \\\\\n\\bottomrule\n\\end{tabular}\n"
            + (f"\n\\vspace{{3pt}}\n\\parbox{{{'0.96' + chr(92) + 'textwidth' if wide else chr(92) + 'columnwidth'}}}"
               f"{{\\scriptsize {self._t(note)}}}\n" if note else "") + f"\\end{{{env}}}\n")
        return self.tab

    def references(self, refs, keys=None):
        self.out.append("\n\\FloatBarrier\n\\begin{thebibliography}{00}\n" + "\n\n".join(
            rf"\bibitem{{{k}}} {tex(r)}" for k, r in zip(keys, refs)) + "\n\\end{thebibliography}\n\n" + BIO + "\n\\EOD\n")

    def save(self, out_dir):
        out = Path(out_dir); (out / "figures").mkdir(parents=True, exist_ok=True)
        head = (self.template / "access.tex").read_text(encoding="utf-8", errors="replace").split(r"\begin{document}")[0]
        head = head.split("%Your document starts")[0].replace(r"\usepackage{algorithmic}" + "\n", "")
        head = head.replace(r"\usepackage{textcomp}", "\\usepackage{textcomp}\n\\usepackage{booktabs}\n\\usepackage{url}\n\\usepackage{placeins}")
        (out / "main.tex").write_text(head.rstrip() + "\n\n\\begin{document}\n" + "\n".join(self.out) + "\n\\end{document}\n")
        skip = {"access.tex", "access.pdf", "access.log", "access.aux", "fig1.png", "equation3.png", "author1.png", "author2.png",
                "author3.png"}
        for f in self.template.iterdir():
            if f.is_file() and f.name not in skip:
                shutil.copy(f, out / f.name)
