"""Page templates. Called by build.py with the rendered chapters and briefs."""
import html, json, re, shutil, sys
from pathlib import Path

import numpy as np

from build import DOCS, MD, REPO, ROOT, md

SYL = json.loads((ROOT / "tools" / "syllabus.json").read_text())
PARTS = {p["id"]: p for p in SYL["parts"]}
NAV = [("index", "Plan"), ("guide", "How it works"), ("gof", "Goodness of fit"), ("cards", "Daily cards"),
       ("sql-gym", "SQL gym"), ("interviews", "Interviews"), ("career", "Career"), ("data", "Data")]
esc = html.escape


def page(name, title, body, desc=""):
    nav = "".join(f"<a href='{n}.html'{' aria-current=page' if n == name else ''}>{t}</a>" for n, t in NAV)
    (DOCS / f"{name}.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="robots" content="noindex"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title><meta name="description" content="{esc(desc, quote=True)}">
<script>try{{document.documentElement.dataset.theme=JSON.parse(localStorage.getItem("p2ds-theme"))||(matchMedia("(prefers-color-scheme:dark)").matches?"dark":"light")}}catch{{}}</script>
<link rel="icon" href="assets/icon.svg"><link rel="stylesheet" href="assets/site.css"></head>
<body><nav class="nav" aria-label="Main">{nav}<button id="theme" type="button">Dark mode</button></nav>
{body}
<footer class="foot">Real public data; sources and licences are on the <a href="data.html">data page</a>.</footer>
<script src="assets/site.js"></script></body></html>""")


def spectrum():
    sys.path.insert(0, str(ROOT))
    from coursekit import load
    df = load("cern_dimuon")
    m = df["m" if "m" in df else "mass"].to_numpy()
    lo, hi = 2.0, 110.0
    h, e = np.histogram(m, np.geomspace(lo, hi, 221))
    x = np.linspace(0, 1400, 221)
    y = 300 - 235 * np.log10(np.maximum(h, 1)) / np.log10(h.max())
    d = "M0 300" + "".join(f"L{a:.1f} {v:.1f}L{b:.1f} {v:.1f}" for a, b, v in zip(x, x[1:], y)) + "L1400 300Z"
    cols = ["#8f78f0", "#5aa2f0", "#36b06d", "#f0854e", "#ea7aa8"]
    stops = "".join(f"<rect x='{i * 280}' width='281' height='300' fill='{c}'/>" for i, c in enumerate(cols))
    lab = ""
    for mass, t, anchor in [(3.097, "J/ψ", "middle"), (9.46, "Υ", "middle"), (91.2, "Z boson", "end")]:
        px = 1400 * np.log(mass / lo) / np.log(hi / lo)
        k = int(np.clip(px / 1400 * 220, 3, 216))
        bottom = (300 - y[k - 3:k + 4].min()) / 3
        lab += f"<span style='left:{px / 14:.1f}%;bottom:calc({bottom:.1f}% + .2rem);transform:translateX({-100 if anchor == 'end' else -50}%)'>{t}</span>"
    return (f"<div class='spec'><svg viewBox='0 0 1400 300' preserveAspectRatio='none' role='img' aria-label='Histogram of the invariant mass of {len(m):,} muon pairs recorded at CERN, on logarithmic axes. "
            f"Three peaks stand out: the J/psi, the upsilon and the Z boson.'><defs><clipPath id='s'><path d='{d}'/></clipPath></defs><g clip-path='url(#s)'>{stops}</g></svg>{lab}</div>"), len(m)


def band(meta, kind):
    p = "clients" if kind == "briefs" else meta["part"]
    s = meta["slug"]
    facts = f"Week {meta['weeks']}" if "-" not in meta["weeks"] else f"Weeks {meta['weeks']}"
    if kind == "briefs":
        facts = f"Client brief, week {meta['weeks']}. {meta.get('client', '')}. Budget: {meta.get('budget', '')}"
    elif meta.get("hours"):
        facts += f", about {meta['hours']} hours"
    return (f"<div class='band {'part-clients' if p == 'clients' else ''}' style='--p:var(--{p})'><p class='facts'>{esc(facts)}</p><h1>{esc(meta['title'])}</h1><p>{esc(meta['summary'])}</p>"
            f"<div class='row'><a class='btn' href='https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{s}.ipynb'>Open in Colab</a>"
            f"<a class='btn {'' if p == 'clients' else 'alt'}' href='notebooks/{s}.ipynb' download>Download notebook</a>"
            f"<label class='done'><input type='checkbox' data-slug='{s}'> Done</label></div></div>"), p


def item(meta, extra=""):
    w = ("Week " if "-" not in meta["weeks"] else "Weeks ") + meta["weeks"]
    return (f"<div class='item'><input type='checkbox' data-slug='{meta['slug']}' aria-label='Mark {esc(meta['title'], quote=True)} as done'>"
            f"<div><a href='{meta['slug']}.html'>{esc(meta['title'])}</a> <span class='wk'>{w}</span>{extra}<p>{esc(meta['summary'])}</p></div></div>")


def first_last(w):
    a = [int(x) for x in w.split("-")]
    return a[0], a[-1]


def write_site(built):
    assets = DOCS / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "tools" / "assets").iterdir():
        shutil.copy(f, assets / f.name)
    shutil.copytree(ROOT / "notebooks", DOCS / "notebooks", dirs_exist_ok=True)
    (DOCS / ".nojekyll").touch()
    ch = [b for b in built if b[0]["kind"] == "chapters" and b[0]["id"] != "SQL"]
    br = [b for b in built if b[0]["kind"] == "briefs"]
    core = {f"{i}-{s}" for i, s, w, c in SYL["briefs"] if c}

    for group in (ch, br):
        for n, (meta, body, toc) in enumerate(group):
            top, p = band(meta, meta["kind"])
            prev, nxt = group[n - 1][0] if n else None, group[n + 1][0] if n + 1 < len(group) else None
            ends = "<div class='ends'>" + (f"<a href='{prev['slug']}.html'>Previous: {esc(prev['title'])}</a>" if prev else "<span></span>") + (f"<a href='{nxt['slug']}.html'>Next: {esc(nxt['title'])}</a>" if nxt else "") + "</div>"
            side = "<nav class='toc' aria-label='On this page'>" + "".join(f"<a href='#{a}'>{t}</a>" for a, t in toc) + "</nav>"
            page(meta["slug"], meta["title"], f"{top}<div class='wrap' style='--p:var(--{p})'><main>{body}{ends}</main>{side}</div>", meta["summary"])
    for meta, body, toc in built:
        if meta["id"] == "SQL":
            side = "<nav class='toc' aria-label='On this page'>" + "".join(f"<a href='#{a}'>{t}</a>" for a, t in toc) + "</nav>"
            page("sql-gym", meta["title"], f"{band(meta, 'chapters')[0]}<div class='wrap' style='--p:var(--industry)'><main>{body}</main>{side}</div>", meta["summary"])

    svg, n = spectrum()
    plan = ""
    for pt in SYL["parts"]:
        a, b = first_last(pt["weeks"])
        rows = "".join(item(m) for m, *_ in ch if m["part"] == pt["id"])
        if pt["id"] == "quant":
            rows += item({"slug": "interviews", "title": "Interviews", "weeks": "25-26", "summary": "Timed SQL, statistics out loud, case studies, take-homes and your project in three minutes."})
        cl = "".join(item(m, " <span class='core'>Core</span>" if m["slug"] in core else "") for m, *_ in br if a <= int(m["weeks"]) <= b)
        plan += (f"<section class='part' style='--p:var(--{pt['id']})'><header><img src='assets/{pt['id']}.jpg' alt='' width='900' height='600'><div><h2>{esc(pt['title'])}</h2>Weeks {pt['weeks']}<p>{esc(pt['goal'])}</p></div></header>"
                 f"<div class='lane ch'><h3>Course</h3>{rows}</div><div class='lane cl'><h3>Clients</h3>{cl}</div></section>")
    page("index", "From physics to data science", f"""<header class='hero'><h1>From physics to data science</h1>
<p>A 26-week course on real data. Below are {n:,} muon pairs from CERN. In week 5 you find these particles yourself; by week 13 the same skills price loans and forecast a power grid.</p>
<div class='row'><a class='btn' id='next' href='01-python-for-julia-users.html'>Start</a><a class='btn alt' href='physics-to-data-science.pdf'>Download the PDF</a><span id='count'></span></div>{svg}</header><main class='plan'>{plan}</main>""",
         "A 26-week course that takes a physicist to data scientist with real public data.")

    extra = {}
    for f in sorted((ROOT / "pages").glob("*.md")):
        t = f.read_text()
        title, rest = re.match(r"# (.*?)\n(.*)", t, re.S).groups()
        intro, _, rest = rest.strip().partition("\n\n")
        extra[f.stem] = (title, intro, md(rest))
        page(f.stem, title, f"<div class='band'><h1>{esc(title)}</h1><p>{MD.renderInline(intro)}</p></div><div class='wrap one' style='--p:var(--industry)'><main>{extra[f.stem][2]}</main></div>", intro)

    cards = json.loads((ROOT / "tools" / "cards.json").read_text())
    data = [{"id": c["id"], "q": MD.renderInline(c["q"]), "a": MD.renderInline(c["a"])} for c in cards]
    page("cards", "Daily cards", f"""<div class='band'><h1>Daily cards</h1><p>Ten minutes a day so the statistics stays with you. Up to 12 cards; the ones you miss come back sooner. Progress is kept in this browser.</p></div>
<div class='wrap one'><main id='cards'><p id='left' class='wk'></p><div class='card' style='--p:var(--lab)'><div class='q'></div><div class='a' hidden></div><div class='row'><button class='btn' id='flip' type='button'>Show answer</button><span id='rate' class='row' hidden><button class='btn plain' id='no' type='button'>Missed it</button><button class='btn' id='yes' type='button'>Knew it</button></span></div></div></main></div>
<script type='application/json' id='card-data'>{json.dumps(data, ensure_ascii=False).replace('</', '<\\/')}</script>""", "Spaced repetition for statistics and data science.")

    from coursekit.data import info
    rows = "".join(f"<tr><td><code>{r['name']}</code></td><td>{esc(r['about'])}</td><td><a href='{esc(r['source'], quote=True)}'>Source</a></td><td>{esc(r['licence'])}</td><td>{'In the repository' if r['in_repo'] else 'Downloaded on first use'}</td></tr>" for _, r in info().iterrows())
    page("data", "Data", f"<div class='band'><h1>Data</h1><p>Every table in the course, where it comes from and what you may do with it.</p></div><div class='wrap one' style='--p:var(--industry)'><main><p>Load any table with <code>load(\"name\")</code>, or query it with <code>sql(\"SELECT * FROM name LIMIT 5\")</code>. Contains modified Copernicus Sentinel data.</p><div class='scroll'><table><thead><tr><th>Name</th><th>What a row is</th><th>Origin</th><th>Licence</th><th>Where it lives</th></tr></thead><tbody>{rows}</tbody></table></div></main></div>", "Data sources and licences.")

    # One long page for the PDF: solutions and answers go open, checks are hidden by the print style.
    def pr(meta, body, kind):
        b = re.sub(r"<details(?! open)", "<details open", body).replace(" loading='lazy'", "")
        b = re.sub(r"id='[^']*'", "", b)
        return band(meta, kind)[0] + f"<div class='wrap' style='--p:var(--{'clients' if kind == 'briefs' else meta['part']})'><main>{b}</main></div>"
    cont = "".join(f"<li>{esc(m['title'])}</li>" for m, *_ in ch) + "<li>Twelve client briefs</li>" + "".join(f"<li>{esc(t)}</li>" for t, *_ in extra.values())
    out = f"<div class='hero' style='padding-bottom:1rem;border-radius:8px'><h1>From physics to data science</h1><p>A 26-week course on real data.</p>{svg}</div><div class='wrap'><h2>Contents</h2><ol>{cont}</ol></div>"
    out += "".join(pr(m, b, "chapters") for m, b, _ in ch + [x for x in built if x[0]["id"] == "SQL"]) + "".join(pr(m, b, "briefs") for m, b, _ in br)
    out += "".join(f"<div class='band'><h1>{esc(t)}</h1><p>{MD.renderInline(i)}</p></div><div class='wrap'><main>{re.sub('<details', '<details open', b)}</main></div>" for t, i, b in extra.values())
    (ROOT / "tools" / ".cache").mkdir(exist_ok=True)
    (DOCS / "_print.html").write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>From physics to data science</title><link rel='stylesheet' href='assets/site.css'></head><body>{out}</body></html>")
    print(f"Site: {len(ch)} chapters, {len(br)} briefs, {len(extra)} pages")
