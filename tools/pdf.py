"""Print docs/_print.html to docs/physics-to-data-science.pdf with headless Chromium."""
from pathlib import Path

from playwright.sync_api import sync_playwright

SITE = "https://amusingfran.github.io/physics-to-data-science/"
DOCS = Path(__file__).resolve().parent.parent / "docs"
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto((DOCS / "_print.html").as_uri(), wait_until="load", timeout=180_000)
    # Relative links would be saved as file:// paths of this computer: send them to the public site instead.
    pg.evaluate("""site => document.querySelectorAll('a[href]').forEach(a => {
        const h = a.getAttribute('href');
        if (!h.startsWith('#') && !/^[a-z]+:/i.test(h)) a.href = new URL(h, site).href;
    })""", SITE)
    pg.pdf(path=str(DOCS / "physics-to-data-science.pdf"), format="A4", print_background=False, outline=True, tagged=True,
           display_header_footer=True, header_template="<span></span>",
           footer_template="<div style='font-size:8px;width:100%;text-align:center;color:#666'><span class='pageNumber'></span></div>",
           margin={"top": "16mm", "bottom": "16mm", "left": "15mm", "right": "15mm"})
    b.close()
if b"file://" in (DOCS / "physics-to-data-science.pdf").read_bytes():
    raise SystemExit("The PDF contains local file paths. Do not publish it.")
print("PDF:", round((DOCS / "physics-to-data-science.pdf").stat().st_size / 1e6, 1), "MB")
