"""Convertit un rapport Markdown de docs/ en PDF (HTML, puis Chrome sans interface).

Usage : uv run --with markdown-it-py python scripts/rapport_pdf.py docs/RAPPORT.md docs/rapport_partie1.pdf
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf
from markdown_it import MarkdownIt

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: A4; margin: 18mm 17mm }
* { box-sizing: border-box }
body { font: 10.3pt/1.5 "Helvetica Neue", Arial, sans-serif; color: #1c1c1c; margin: 0 }
h1 { font-size: 23pt; line-height: 1.2; margin: 0 0 4mm }
h1 + p { font-size: 13pt; color: #444; margin: 0 0 1mm }
h2 { font-size: 15pt; margin: 9mm 0 3mm; border-bottom: 1px solid #bbb; padding-bottom: 1.5mm }
h3 { font-size: 11.5pt; margin: 6mm 0 2mm }
h2, h3 { break-after: avoid }
p, ul, ol { margin: 0 0 3mm }
li { margin-bottom: 1mm }
p, li { orphans: 3; widows: 3 }
table { width: 100%; border-collapse: collapse; margin: 2mm 0 5mm; font-size: 9.3pt }
th, td { border: 1px solid #ccc; padding: 1.7mm 2.2mm; text-align: left; vertical-align: top }
th { background: #eee }
table, tr, pre, figure { break-inside: avoid }
thead { display: table-header-group }
pre { background: #f5f5f5; border: 1px solid #ddd; padding: 3mm; font-size: 8.4pt; line-height: 1.35 }
code { font-family: Menlo, monospace; font-size: .88em }
pre code { font-size: 1em }
figure { margin: 0 0 7mm; text-align: center }
figure img { max-width: 100%; max-height: 108mm; border: 1px solid #ccc }
figcaption { font-size: 9pt; color: #444; margin-top: 2mm }
"""


def main(source: Path, target: Path) -> None:
    markdown = source.read_text(encoding="utf-8")
    body = MarkdownIt("commonmark").enable("table").render(markdown)
    body = re.sub(
        r"<p>(<img[^>]*>)</p>\s*<p>(<em>.*?</em>)</p>",
        r"<figure>\1<figcaption>\2</figcaption></figure>",
        body,
        flags=re.S,
    )
    title = markdown.splitlines()[0].lstrip("# ")
    page = (
        f'<!doctype html><html lang="fr"><meta charset="utf-8"><title>{title}</title>'
        f"<style>{CSS}</style><body>{body}</body></html>"
    )
    html = source.with_name(f"_{source.stem}.html")  # à côté des images du rapport
    html.write_text(page, encoding="utf-8")
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            options = ["--headless=new", f"--user-data-dir={profile}", "--no-pdf-header-footer"]
            options += ["--allow-file-access-from-files", f"--print-to-pdf={target.resolve()}"]
            subprocess.run([CHROME, *options, html.resolve().as_uri()], capture_output=True, timeout=60)
    finally:
        html.unlink()
    with pymupdf.open(target) as doc:
        text = "".join(p.get_text() for p in doc)
        print(f"{target} : {len(doc)} pages, {target.stat().st_size // 1024} Ko")
    assert not re.search(r"/Users/|file://", text), "chemin local dans le PDF"


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
