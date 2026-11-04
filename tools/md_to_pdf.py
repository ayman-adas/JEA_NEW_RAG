"""Convert the project's English Markdown docs into styled self-contained HTML,
then print each to PDF with headless Chrome/Edge.

No third-party Python packages needed: the Markdown subset used by these docs
(headings, tables, lists, fenced code, blockquotes, inline code/bold) is handled
by a small deterministic converter. Arabic text is preserved; CSS sets a font
stack with Arabic fallbacks and LTR direction (these docs are English).

Usage:
    python tools/md_to_pdf.py <out_dir> <file1.md> [file2.md ...]
"""
from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_CSS_COMMON = """
@page { size: A4; margin: 18mm 16mm; }
* { box-sizing: border-box; }
h1 { font-size: 21pt; color: #14304f; border-bottom: 3px solid #2a6fb0;
     padding-bottom: 6px; margin: 0 0 14px; }
h2 { font-size: 15pt; color: #1b4a76; margin: 22px 0 8px;
     border-bottom: 1px solid #d7e2ee; padding-bottom: 4px; }
h3 { font-size: 12.5pt; color: #24506f; margin: 16px 0 6px; }
p, li { margin: 5px 0; }
a { color: #2a6fb0; text-decoration: none; }
code { font-family: "Cascadia Mono", Consolas, "Courier New", monospace;
       background: #eef2f7; padding: 1px 4px; border-radius: 3px; font-size: 9.5pt;
       direction: ltr; unicode-bidi: embed; }
pre { background: #f5f8fc; border: 1px solid #dce5ef; border-left: 4px solid #2a6fb0;
      border-radius: 5px; padding: 10px 12px; overflow-x: auto;
      direction: ltr; text-align: left; }
pre code { background: none; padding: 0; font-size: 9pt; line-height: 1.4; }
blockquote { border-left: 4px solid #b9c9da; margin: 8px 0; padding: 4px 12px;
             color: #4a5a6b; background: #f7fafd; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 10pt; }
th, td { border: 1px solid #cdd9e5; padding: 6px 9px; text-align: left;
         vertical-align: top; }
th { background: #e8f0f8; color: #14304f; }
tr:nth-child(even) td { background: #f8fbfe; }
hr { border: none; border-top: 1px solid #d7e2ee; margin: 18px 0; }
"""

_LTR = """
body { font-family: "Segoe UI", "Noto Sans", Arial, "Noto Naskh Arabic", sans-serif;
       line-height: 1.55; color: #1c2330; font-size: 11pt; margin: 0; }
"""

RTL = """
body { font-family: "Noto Naskh Arabic", "Segoe UI", Tahoma, Arial, sans-serif;
       direction: rtl; text-align: right; line-height: 1.9; color: #1c2330;
       font-size: 12pt; margin: 0; }
h1, h2, h3 { direction: rtl; text-align: right; }
th, td { text-align: right; }
blockquote { border-left: none; border-right: 4px solid #b9c9da; }
pre { border-left: none; border-right: 4px solid #2a6fb0; }
"""

CSS = _CSS_COMMON + _LTR


def _inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return text


def md_to_html(md: str) -> str:
    lines = md.split("\n")
    out: list[str] = []
    i = 0
    in_code = False
    code_buf: list[str] = []
    while i < len(lines):
        line = lines[i]
        fence = line.lstrip().startswith("```")
        if fence:
            if not in_code:
                in_code, code_buf = True, []
            else:
                out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
                in_code = False
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        # Table block
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1]):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            rows = []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline(h)}</th>" for h in header) + "</tr></thead><tbody>")
            for r in rows:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>")
            out.append("</tbody></table>")
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
            i += 1
            continue
        if re.match(r"^\s*---+\s*$", line):
            out.append("<hr>")
            i += 1
            continue
        if line.startswith(">"):
            out.append(f"<blockquote>{_inline(line.lstrip('> ').rstrip())}</blockquote>")
            i += 1
            continue
        if re.match(r"^\s*[-*]\s+", line):
            out.append("<ul>")
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item = re.sub(r"^\s*[-*]\s+", "", lines[i])
                out.append("<li>" + _inline(item) + "</li>")
                i += 1
            out.append("</ul>")
            continue
        if re.match(r"^\s*\d+\.\s+", line):
            out.append("<ol>")
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                item = re.sub(r"^\s*\d+\.\s+", "", lines[i])
                out.append("<li>" + _inline(item) + "</li>")
                i += 1
            out.append("</ol>")
            continue
        if not line.strip():
            out.append("")
            i += 1
            continue
        out.append(f"<p>{_inline(line)}</p>")
        i += 1
    return "\n".join(v for v in out if v != "")


def find_browser() -> str | None:
    for p in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(p).exists():
            return p
    return shutil.which("chrome") or shutil.which("msedge")


def convert(md_path: Path, out_dir: Path, browser: str, rtl: bool = False) -> Path:
    body = md_to_html(md_path.read_text(encoding="utf-8"))
    lang = "ar" if rtl else "en"
    css = _CSS_COMMON + (RTL if rtl else _LTR)
    doc = (f"<!doctype html><html lang='{lang}' dir='{'rtl' if rtl else 'ltr'}'>"
           f"<head><meta charset='utf-8'>"
           f"<title>{html.escape(md_path.stem)}</title><style>{css}</style></head>"
           f"<body>{body}</body></html>")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        html_file = Path(td) / (md_path.stem + ".html")
        html_file.write_text(doc, encoding="utf-8")
        pdf_path = (out_dir / (md_path.stem + ".pdf")).resolve()
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               f"--print-to-pdf={pdf_path}", html_file.as_uri()]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if not pdf_path.exists():
            raise RuntimeError(f"PDF not produced. stderr: {res.stderr[-800:]}")
        return pdf_path


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: md_to_pdf.py <out_dir> <file1.md> [file2.md ...]")
        return 2
    out_dir = Path(sys.argv[1])
    browser = find_browser()
    if not browser:
        print("no Chrome/Edge found")
        return 1
    print("browser:", browser)
    for arg in sys.argv[2:]:
        p = Path(arg)
        if not p.exists():
            print("MISSING:", p)
            continue
        rtl = "-ar" in p.stem.lower() or p.stem.lower().endswith("_arabic")
        out = convert(p, out_dir, browser, rtl=rtl)
        print(f"OK {p.name} -> {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
