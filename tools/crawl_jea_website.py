"""Crawler for official Jordan Engineers Association (JEA) portal (jea.org.jo).

Extracts official pages, council decisions, admission criteria, branch info,
engineering divisions, cancer insurance (Re'aya), and external contact details,
and writes structured Markdown into data/texts/.
"""

import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
TEXTS_DIR = BASE_DIR / "data" / "texts"
TEXTS_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

START_URLS = [
    "https://www.jea.org.jo/Default/Ar",
    "https://www.jea.org.jo/Ar/Pages/SiteMap",
    "https://www.jea.org.jo/AR/Pages/قسم_القبول_والتسجيل",
    "https://www.jea.org.jo/AR/List/متطلبات_الانتساب",
    "https://www.jea.org.jo/AR/Pages/الشعب_الهندسية",
    "https://www.jea.org.jo/AR/List/الفروع",
    "https://www.jea.org.jo/AR/Pages/لجان_الارتباط_خارج_الاردن",
    "https://www.jea.org.jo/AR/Pages/تأمين_رعاية",
    "https://www.jea.org.jo/AR/Pages/اتصل_بنا",
    "https://www.jea.org.jo/AR/List/دليل_الخدمات",
    "https://www.jea.org.jo/AR/Pages/التأمين_الصحي_الصفحة_الرئيسية",
    "https://www.jea.org.jo/AR/Pages/صندوق_التقاعد",
    "https://www.jea.org.jo/AR/Pages/صندوق_التكافل_الاجتماعي",
    "https://www.jea.org.jo/AR/Pages/المجلس_الأعلى_للتأهيل_والاعتماد_المهني_الأردني",
    "https://www.jea.org.jo/AR/Pages/التدريب_والتشغيل_وممارسة_المهنة",
    "https://www.jea.org.jo/AR/Pages/الاشتراك_السنوي_مزايا_ومنافع",
    "https://www.jea.org.jo/AR/Pages/عن_هيئة_الشركات_والمكاتب_الهندسية",
    "https://www.jea.org.jo/AR/Pages/الهيكل__التنظيمي",
    "https://www.jea.org.jo/Ar/Pages/نبذة_عن_النقابة",
    "https://www.jea.org.jo/AR/Pages/مجلس_النقابة",
    "https://www.jea.org.jo/Ar/List/هيكل_الاجهزة_النقابية",
    "https://www.jea.org.jo/AR/Pages/مركز_تدريب_المهندسين",
]

def clean_element(tag):
    """Decompose non-content elements inside a container."""
    for s in tag(["script", "style", "noscript", "iframe"]):
        s.decompose()
    # remove breadcrumbs / share buttons
    for el in tag.find_all(class_=lambda c: c and any(x in str(c).lower() for x in ["share", "breadcrumb", "userway"])):
        el.decompose()

def extract_markdown(tag) -> str:
    """Convert an HTML container into clean markdown text."""
    clean_element(tag)
    lines = []
    block_tags = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "table", "div"]
    for el in tag.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "table", "div"]):
        name = el.name
        if name in ("h1", "h2"):
            t = el.get_text(strip=True)
            if t:
                lines.append(f"\n## {t}\n")
        elif name in ("h3", "h4"):
            t = el.get_text(strip=True)
            if t:
                lines.append(f"\n### {t}\n")
        elif name in ("h5", "h6"):
            t = el.get_text(strip=True)
            if t:
                lines.append(f"\n#### {t}\n")
        elif name == "li":
            t = el.get_text(strip=True)
            if t:
                lines.append(f"• {t}")
        elif name == "p":
            t = el.get_text(strip=True)
            if t:
                lines.append(f"{t}\n")
        elif name == "tr":
            cells = [c.get_text(strip=True) for c in el.find_all(["th", "td"])]
            if any(cells):
                lines.append("| " + " | ".join(cells) + " |")
        elif name == "div" and not el.find(block_tags):
            # Capture leaf <div> nodes such as timeline years ("1948", "1958", "1972")
            t = el.get_text(" ", strip=True)
            if t:
                lines.append(t)

    # If simple tags didn't produce enough, fall back to general text
    full_text = "\n".join(lines).strip()
    if len(full_text) < 100:
        raw = tag.get_text(separator="\n", strip=True)
        raw_lines = [re.sub(r"\s+", " ", l).strip() for l in raw.splitlines() if l.strip()]
        full_text = "\n".join(raw_lines)
    return full_text

def crawl_page(url: str):
    """Fetch URL and return (title, markdown_content, sublinks)."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.encoding = "utf-8"
        if resp.status_code != 200:
            return None, "", []
        soup = BeautifulSoup(resp.text, "lxml")

        # Extract title
        title_tag = soup.find("title")
        page_title = title_tag.get_text(strip=True) if title_tag else url

        # Find main content container
        content_tag = soup.find(id=lambda i: i and "MainContent_DivContent" in i)
        if not content_tag:
            content_tag = soup.find(class_=lambda c: c and "contentbdody" in c)
        if not content_tag:
            content_tag = soup.find("main") or soup.find("article")

        # Collect internal sublinks
        sublinks = []
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            full = urljoin(url, href)
            p = urlparse(full)
            if "jea.org.jo" in p.netloc and any(
                seg in full for seg in ("/AR/Pages/", "/AR/List/", "/AR/ListDetails/", "/Ar/Pages/", "/Ar/List/", "/Ar/ListDetails/")
            ):
                clean_full = full.split("#")[0]
                if clean_full not in sublinks:
                    sublinks.append(clean_full)

        if not content_tag:
            return page_title, "", sublinks

        md = extract_markdown(content_tag)
        return page_title, md, sublinks
    except Exception as exc:
        print(f"Error crawling {url}: {exc}")
        return None, "", []

def main():
    print("[crawl] Starting official JEA portal crawler ...")
    queue = list(START_URLS)
    visited = set()
    pages_data = {}

    while queue and len(visited) < 120:
        url = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)
        print(f"[crawl] ({len(visited)}/120) Fetching: {url}")
        title, md, sublinks = crawl_page(url)
        if md and len(md.strip()) > 80:
            pages_data[url] = {
                "title": title or url,
                "url": url,
                "content": md.strip()
            }
            print(f"       -> Extracted {len(md)} chars: {title[:60]}")
        for sl in sublinks:
            if sl not in visited and sl not in queue:
                queue.append(sl)
        time.sleep(0.3)

    print(f"\n[crawl] Completed crawling. Successfully extracted {len(pages_data)} pages.")

    # Group extracted data into themed markdown documents
    categories = {
        "قرارات_القبول_والتسجيل_والجامعات": [],
        "فروع_النقابة_بالمحافظات_وارقام_التواصل": [],
        "الشعب_الهندسية_والتخصصات": [],
        "لجان_الارتباط_خارج_الاردن": [],
        "تأمين_رعاية_لعلاج_السرطان": [],
        "صناديق_النقابة_والتأمين_والتقاعد": [],
        "الهيكل_التنظيمي_ومعلومات_الاتصال": [],
        "معلومات_عامة_ودليل_الخدمات": []
    }

    for url, data in pages_data.items():
        u_lower = url.lower()
        t_lower = data["title"].lower()
        txt = data["content"]

        if any(k in url or k in t_lower for k in ["قبول", "تسجيل", "انتساب", "بريطاني", "جامع"]):
            categories["قرارات_القبول_والتسجيل_والجامعات"].append(data)
        elif any(k in url or k in t_lower for k in ["فروع", "فرع", "إربد", "الزرقاء", "البلقاء", "العقبة"]):
            categories["فروع_النقابة_بالمحافظات_وارقام_التواصل"].append(data)
        elif any(k in url or k in t_lower for k in ["شعب", "شعبة"]):
            categories["الشعب_الهندسية_والتخصصات"].append(data)
        elif any(k in url or k in t_lower for k in ["ارتباط", "خارج_الاردن"]):
            categories["لجان_الارتباط_خارج_الاردن"].append(data)
        elif any(k in url or k in t_lower for k in ["رعاية", "سرطان"]):
            categories["تأمين_رعاية_لعلاج_السرطان"].append(data)
        elif any(k in url or k in t_lower for k in ["تأمين", "تقاعد", "تكافل"]):
            categories["صناديق_النقابة_والتأمين_والتقاعد"].append(data)
        elif any(k in url or k in t_lower for k in ["اتصل", "هيكل", "مجلس_النقابة", "نبذة"]):
            categories["الهيكل_التنظيمي_ومعلومات_الاتصال"].append(data)
        else:
            categories["معلومات_عامة_ودليل_الخدمات"].append(data)

    # Save each category as an official markdown document in data/texts/
    saved_files = []
    for cat_name, items in categories.items():
        if not items:
            continue
        filename = f"موقع_النقابة_{cat_name}.md"
        out_path = TEXTS_DIR / filename
        body = [f"# دليل موقع نقابة المهندسين الرسمي — {cat_name.replace('_', ' ')}\n"]
        body.append("> المصدر الرسمي: بوابة نقابة المهندسين الأردنيين (jea.org.jo)\n")
        for it in items:
            body.append(f"## {it['title']}\n")
            body.append(f"*الرابط المصدري:* {it['url']}\n")
            body.append(it["content"])
            body.append("\n---\n")

        out_path.write_text("\n".join(body), encoding="utf-8")
        saved_files.append(out_path)
        print(f"[crawl] Saved: {out_path.name} ({len(items)} sections, {out_path.stat().st_size} bytes)")

    print(f"\n[crawl] Successfully generated {len(saved_files)} new knowledge base files in data/texts/.")

if __name__ == "__main__":
    main()
