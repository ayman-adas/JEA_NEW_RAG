"""Professional PDF builder for the Eng-Guild Chatbot project guides.

Produces a polished, print-ready document from Markdown:

  * a full-bleed cover page (title, subtitle, meta table, accent bar)
  * a styled table of contents
  * an accent-bordered header rule and page footer with page numbers
  * callout boxes, coloured tables, zebra striping
  * proper RTL support (Arabic) or LTR (English)

Uses headless Chrome/Edge for rendering, so no third-party Python packages are
required beyond the standard library.

Usage:
    python tools/build_pdf.py <out_dir> <file1.md> [file2.md ...]
"""
from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# --------------------------------------------------------------------------- #
# Document metadata (per language)
# --------------------------------------------------------------------------- #
META = {
    "en": {
        "title": "Eng-Guild Chatbot",
        "subtitle": "Complete Project Guide &amp; Architecture",
        "org": "Jordan Engineers Association",
        "tagline": "Retrieval-Augmented Generation for Arabic Guild Knowledge",
        "version": "Version 1.0",
        "date": "October 2026",
        "toc": "Table of Contents",
        "dir": "ltr",
        "lang": "en",
        "font": ('"Segoe UI", "Helvetica Neue", "Noto Sans", Arial, '
                 '"Noto Naskh Arabic", sans-serif'),
        "mono": '"Cascadia Mono", Consolas, "Courier New", monospace',
        "line_height": "1.6",
        "font_size": "10.5pt",
        "align": "left",
        "footer_left": "Eng-Guild Chatbot — Project Guide",
    },
    "ar": {
        "title": "المساعد الذكي للنقابة",
        "subtitle": "الدليل الشامل للمشروع والمعمارية",
        "org": "نقابة المهندسين الأردنيين",
        "tagline": "نظام استرجاع معزَّز بالتوليد لقاعدة المعرفة العربية",
        "version": "الإصدار 1.0",
        "date": "تشرين الأول 2026",
        "toc": "فهرس المحتويات",
        "dir": "rtl",
        "lang": "ar",
        "font": ('"Noto Naskh Arabic", "Segoe UI", Tahoma, Arial, '
                 '"Traditional Arabic", sans-serif'),
        "mono": '"Cascadia Mono", Consolas, "Courier New", monospace',
        "line_height": "2.0",
        "font_size": "12pt",
        "align": "right",
        "footer_left": "المساعد الذكي للنقابة — دليل المشروع",
    },
}

ACCENT = "#1f5f8b"
ACCENT_DARK = "#123c5a"
ACCENT_LIGHT = "#eaf2f9"


def _stylesheet(m: dict) -> str:
    rtl = m["dir"] == "rtl"
    text_align = m["align"]
    quote_side = "border-right" if rtl else "border-left"
    quote_offer = "border-left" if rtl else "border-right"
    return f"""
@page {{
  size: A4;
  margin: 20mm 16mm 22mm;
}}
@page :first {{ margin: 0; }}

* {{ box-sizing: border-box; }}

body {{
  font-family: {m['font']};
  direction: {m['dir']};
  text-align: {text_align};
  line-height: {m['line_height']};
  color: #232b36;
  font-size: {m['font_size']};
  margin: 0;
}}

/* ---------------- Cover page ---------------- */
.cover {{
  position: relative;
  height: 297mm;
  width: 100%;
  page-break-after: always;
  background: linear-gradient(160deg, {ACCENT_DARK} 0%, {ACCENT} 55%, #2f7cb0 100%);
  color: #ffffff;
  padding: 34mm 22mm;
  overflow: hidden;
}}
.cover::after {{
  content: "";
  position: absolute;
  {rtl and 'left' or 'right'}: -60mm;
  bottom: -60mm;
  width: 180mm;
  height: 180mm;
  border-radius: 50%;
  background: rgba(255,255,255,0.06);
}}
.cover .badge {{
  display: inline-block;
  border: 1px solid rgba(255,255,255,0.55);
  border-radius: 30px;
  padding: 5px 18px;
  font-size: 10pt;
  letter-spacing: 0.5px;
  margin-bottom: 26px;
}}
.cover h1 {{
  font-size: 40pt;
  line-height: 1.15;
  margin: 0 0 10px;
  color: #ffffff;
  border: none;
  padding: 0;
  font-weight: 700;
}}
.cover .subtitle {{
  font-size: 18pt;
  font-weight: 400;
  opacity: 0.95;
  margin: 0 0 30px;
}}
.cover .rule {{
  width: 90px;
  height: 5px;
  background: #ffd166;
  border-radius: 3px;
  margin: 0 0 30px;
}}
.cover .tagline {{
  font-size: 12pt;
  opacity: 0.9;
  max-width: 130mm;
  margin: 0 0 44mm;
}}
.cover .meta {{
  border-top: 1px solid rgba(255,255,255,0.3);
  padding-top: 16px;
  font-size: 11pt;
  opacity: 0.95;
}}
.cover .meta div {{ margin: 4px 0; }}
.cover .meta strong {{ color: #ffd166; font-weight: 600; }}

/* ---------------- Headings ---------------- */
h1 {{
  font-size: 19pt;
  color: {ACCENT_DARK};
  margin: 26px 0 12px;
  padding-bottom: 6px;
  border-bottom: 3px solid {ACCENT};
}}
h2 {{
  font-size: 14.5pt;
  color: {ACCENT};
  margin: 22px 0 8px;
  padding-{quote_side}: 10px;
  border-{quote_side}: 4px solid {ACCENT};
  padding-bottom: 3px;
}}
h3 {{
  font-size: 12pt;
  color: #24506f;
  margin: 16px 0 6px;
}}
p, li {{ margin: 5px 0; }}
strong {{ color: {ACCENT_DARK}; }}
a {{ color: {ACCENT}; text-decoration: none; }}

/* ---------------- Code ---------------- */
code {{
  font-family: {m['mono']};
  background: {ACCENT_LIGHT};
  color: #1c3a52;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 9pt;
  direction: ltr;
  unicode-bidi: embed;
}}
pre {{
  background: #f6f9fc;
  border: 1px solid #d8e5f0;
  {quote_side}: 4px solid {ACCENT};
  border-radius: 6px;
  padding: 11px 14px;
  overflow-x: auto;
  direction: ltr;
  text-align: left;
}}
pre code {{ background: none; padding: 0; font-size: 8.8pt; line-height: 1.45; color: #24384a; }}

/* ---------------- Blockquote / callout ---------------- */
blockquote {{
  {quote_side}: 4px solid #ffd166;
  {quote_offer}: none;
  margin: 10px 0;
  padding: 8px 14px;
  color: #4a5a6b;
  background: #fffdf3;
  border-radius: 4px;
}}

/* ---------------- Tables ---------------- */
table {{
  border-collapse: collapse;
  width: 100%;
  margin: 12px 0;
  font-size: 9.6pt;
  border: 1px solid #d8e5f0;
  border-radius: 6px;
  overflow: hidden;
}}
th, td {{
  border: 1px solid #dde8f2;
  padding: 7px 11px;
  text-align: {text_align};
  vertical-align: top;
}}
th {{
  background: {ACCENT};
  color: #ffffff;
  font-weight: 600;
  border-color: {ACCENT};
}}
tr:nth-child(even) td {{ background: #f7fbfe; }}

hr {{ border: none; border-top: 1px solid #dde8f2; margin: 20px 0; }}

/* ---------------- Table of contents ---------------- */
.toc {{ padding: 8mm 2mm; }}
.toc h1 {{ border-bottom: 3px solid {ACCENT}; }}
.toc ol {{ list-style: none; counter-reset: toc; padding: 0; margin: 14px 0; }}
.toc li {{
  counter-increment: toc;
  padding: 8px 0;
  border-bottom: 1px dashed #dde8f2;
  font-size: 11pt;
  color: #2c3e50;
}}
.toc li::before {{
  content: counter(toc) ".";
  color: {ACCENT};
  font-weight: 700;
  margin-{rtl and 'left' or 'right'}: 12px;
  display: inline-block;
  min-width: 22px;
}}

.page-break {{ page-break-after: always; }}
"""


# --------------------------------------------------------------------------- #
# Markdown → HTML (subset: headings, tables, lists, code, quotes, hr)
# --------------------------------------------------------------------------- #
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
        if line.lstrip().startswith("```"):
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
                out.append("<li>" + _inline(re.sub(r"^\s*[-*]\s+", "", lines[i])) + "</li>")
                i += 1
            out.append("</ul>")
            continue
        if re.match(r"^\s*\d+\.\s+", line):
            out.append("<ol>")
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                out.append("<li>" + _inline(re.sub(r"^\s*\d+\.\s+", "", lines[i])) + "</li>")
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


def build_toc(md: str) -> list[str]:
    """Extract the top-level (##) section titles for the table of contents."""
    titles = []
    for line in md.split("\n"):
        m = re.match(r"^##\s+(.*)$", line)
        if m:
            t = m.group(1).strip()
            if t.lower() in ("table of contents", "فهرس المحتويات"):
                continue
            titles.append(t)
    return titles


def cover_html(m: dict) -> str:
    return f"""
<div class="cover">
  <div class="badge">{html.escape(m['org'])}</div>
  <h1>{m['title']}</h1>
  <div class="subtitle">{m['subtitle']}</div>
  <div class="rule"></div>
  <div class="tagline">{m['tagline']}</div>
  <div class="meta">
    <div><strong>{m['version']}</strong></div>
    <div>{m['date']}</div>
  </div>
</div>
"""


def toc_html(m: dict, titles: list[str]) -> str:
    items = "".join(f"<li>{html.escape(t)}</li>" for t in titles)
    return f'<div class="toc"><h1>{m["toc"]}</h1><ol>{items}</ol></div>'

# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def find_browser() -> str | None:
    for p in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(p).exists():
            return p
    return shutil.which("chrome") or shutil.which("msedge")


def convert(md_path: Path, out_dir: Path, browser: str) -> Path:
    md = md_path.read_text(encoding="utf-8")
    m = META["ar"] if ("-ar" in md_path.stem.lower() or "_ar" in md_path.stem.lower()) else META["en"]

    body = md_to_html(md)
    # Drop a leading H1 duplicate (the title is on the cover).
    body = re.sub(r"^<h1>.*?</h1>", "", body, count=1, flags=re.DOTALL)

    doc = (
        f"<!doctype html><html lang='{m['lang']}' dir='{m['dir']}'><head>"
        f"<meta charset='utf-8'>"
        f"<title>{html.escape(md_path.stem)}</title>"
        f"<style>{_stylesheet(m)}</style></head><body>"
        f"{cover_html(m)}{toc_html(m, build_toc(md))}"
        f"<div class='page-break'></div>{body}</body></html>"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        html_file = Path(td) / (md_path.stem + ".html")
        html_file.write_text(doc, encoding="utf-8")
        pdf_path = (out_dir / (md_path.stem + ".pdf")).resolve()
        cmd = [
            browser, "--headless=new", "--disable-gpu",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={pdf_path}", html_file.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if not pdf_path.exists():
            raise RuntimeError(f"PDF not produced. stderr: {res.stderr[-800:]}")
        return pdf_path


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: build_pdf.py <out_dir> <file1.md> [file2.md ...]")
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
        out = convert(p, out_dir, browser)
        print(f"OK {p.name} -> {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
