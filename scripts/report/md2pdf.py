#!/usr/bin/env python3
"""Markdown -> PDF for the experiment reports (2026-12-13).

No pandoc or browser on this box, so: python-markdown -> styled HTML -> weasyprint. Chinese text,
pipe tables and fenced code come out right with the system Noto CJK fonts.

Run: /jfs/liuhanzuo/venvs/pdfenv/bin/python scripts/report/md2pdf.py experiments/REPORT.md [-o out.pdf]
"""
import argparse
import os

import markdown
from weasyprint import HTML

CSS = """
@page {
  size: A4;
  margin: 17mm 15mm 15mm 15mm;
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color: #8a8f98; }
}
body { font-family: "Noto Serif CJK SC", serif; font-size: 9.8pt; line-height: 1.62; color: #1b1b1b; }
h1, h2, h3, h4 { font-family: "Noto Sans CJK SC", sans-serif; color: #101418; line-height: 1.3; }
h1 { font-size: 18.5pt; margin: 0 0 4pt; padding-bottom: 5pt; border-bottom: 1.2pt solid #1b1b1b; }
h2 { font-size: 14pt; margin: 20pt 0 6pt; padding-bottom: 3pt; border-bottom: 0.5pt solid #cfd4da; }
h3 { font-size: 11.4pt; margin: 14pt 0 4pt; }
h4 { font-size: 10.2pt; margin: 11pt 0 3pt; }
h2, h3, h4 { page-break-after: avoid; }
p { margin: 0 0 6pt; text-align: justify; }
ul, ol { margin: 0 0 7pt; padding-left: 18pt; }
li { margin: 0 0 2.5pt; }
li > p { margin-bottom: 2pt; }
hr { border: none; border-top: 0.6pt solid #d5d9df; margin: 13pt 0; }
a { color: #1a4fa0; text-decoration: none; }
code { font-family: "Noto Sans Mono CJK SC", monospace; font-size: 8.5pt;
       background: #f3f5f7; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f7f8fa; border: 0.5pt solid #e2e5e9; border-radius: 2pt;
      padding: 6pt 7pt; margin: 6pt 0 9pt; white-space: pre-wrap; word-break: break-word; }
pre code { background: none; padding: 0; font-size: 7.9pt; line-height: 1.45; }
blockquote { margin: 6pt 0; padding: 1pt 0 1pt 9pt; border-left: 2.2pt solid #ccd1d8; color: #3d4249; }
blockquote p { margin-bottom: 3pt; }
table { width: 100%; border-collapse: collapse; margin: 7pt 0 11pt;
        font-family: "Noto Sans CJK SC", sans-serif; font-size: 8.4pt; line-height: 1.42; }
th { background: #eef1f5; border: 0.5pt solid #c3c9d1; padding: 3pt 4pt; text-align: left;
     font-weight: 600; page-break-inside: avoid; }
td { border: 0.5pt solid #d7dbe1; padding: 3pt 4pt; vertical-align: top; }
tr { page-break-inside: avoid; }
table code { font-size: 7.6pt; background: #eceff3; }
strong { font-weight: 600; }
"""


def convert(src, dst):
    text = open(src, encoding="utf-8").read()
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list", "md_in_html"],
        output_format="html5",
    )
    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>{os.path.basename(src)}</title><style>{CSS}</style></head><body>{body}</body></html>"""
    HTML(string=html, base_url=os.getcwd()).write_pdf(dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("srcs", nargs="+")
    ap.add_argument("-o", "--out", help="output path (single input only)")
    a = ap.parse_args()
    if a.out and len(a.srcs) > 1:
        raise SystemExit("-o takes one input")
    for s in a.srcs:
        d = a.out or os.path.splitext(s)[0] + ".pdf"
        convert(s, d)
        print(f"{s} -> {d} ({os.path.getsize(d) / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
