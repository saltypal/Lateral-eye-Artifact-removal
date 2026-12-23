"""Vector PDFs of the SVG figures (text stays selectable), printed by headless Chrome at the exact figure size.
  python svg2pdf.py OUT_DIR name [name ...]"""
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC = Path(__file__).resolve().parent / "figure_sources" / "final"


def one(name, out):
    svg = (SRC / f"{name}.svg").read_text()
    svg = svg[svg.index("<svg"):]
    tag = re.match(r"<svg[^>]*>", svg, re.S)[0]
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', tag)[1].split()]
    w = 504.0; h = w * vb[3] / vb[2]                                                # 7 in wide; LaTeX scales it
    new = re.sub(r'\s(width|height)="[^"]*"', "", tag).replace("<svg", f'<svg width="{w}pt" height="{h}pt"', 1)
    html = (f"<!doctype html><meta charset=utf-8><style>@page{{size:{w}pt {h + 0.5}pt;margin:0}}html,body{{margin:0;padding:0}}"
            f"svg{{display:block}}</style>" + svg.replace(tag, new, 1))
    with tempfile.TemporaryDirectory(dir=str(Path.home())) as d:
        f = Path(d) / "a.html"; f.write_text(html)
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", f"--user-data-dir={d}/p", "--no-pdf-header-footer",
                        f"--print-to-pdf={Path(out).resolve() / (name + '.pdf')}", f.as_uri()], check=True, capture_output=True, timeout=90)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda n: one(n, sys.argv[1]), sys.argv[2:]))
