"""Build the site (docs/) from chapters/*.md and briefs/*.md.

build.py                     run what changed, write pages, notebooks and print page
build.py FILE ... --check    run only these files and print their outputs
"""
from __future__ import annotations

import base64, hashlib, html, json, re, sys
from pathlib import Path

import nbformat
from markdown_it import MarkdownIt
from mdit_py_plugins.container import container_plugin
from mdit_py_plugins.dollarmath import dollarmath_plugin
from nbclient import NotebookClient
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

ROOT = Path(__file__).resolve().parent.parent
WRITTEN = set()
DOCS, CACHE, IMG = ROOT / "docs", ROOT / "tools" / ".cache", ROOT / "docs" / "img"
REPO = "amusingfran/physics-to-data-science"
FENCE = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```[ ]*$", re.M | re.S)


def parse(p: Path):
    raw = p.read_text()
    _, fm, body = raw.split("---\n", 2)
    meta = {"slug": p.stem, "kind": p.parent.name}
    for line in fm.strip().splitlines():
        k, v = line.split(":", 1)
        v = re.sub(r"\s+#\s.*$", "", v).strip()
        meta[k.strip()] = [s.strip() for s in v[1:-1].split(",") if s.strip()] if v.startswith("[") else v.strip("\"'")
    parts, pos = [], 0
    for m in FENCE.finditer(body):
        parts.append(("md", body[pos:m.start()]))
        lang, arg = m[1], m[2].strip()
        kv = dict(re.findall(r"(exercise|check|solution)=([\w.]+)", arg))
        kind = next(iter(kv), None)
        parts.append(("code", {"lang": lang, "kind": kind, "ex": kv.get(kind), "hide": "hide" in arg.split(),
                               "run": lang == "python" and "norun" not in arg.split(), "src": m[3].rstrip("\n")}))
        pos = m.end()
    parts.append(("md", body[pos:]))
    return meta, parts


def execute(meta, parts):
    """Return outputs per code part. Cached by content; stubs must fail their check, solutions must pass."""
    kit = "".join(f.read_text() for f in sorted((ROOT / "coursekit").rglob("*.py")))
    codes = [(i, c) for i, (k, c) in enumerate(parts) if k == "code" and c["run"]]
    key = hashlib.sha256((kit + json.dumps([(c["kind"], c["src"]) for _, c in codes])).encode()).hexdigest()[:20]
    cache = CACHE / f"{meta['slug']}-{key}.json"
    if cache.exists():
        return {int(k): v for k, v in json.loads(cache.read_text()).items()}
    stubs = {c["ex"]: c["src"] for _, c in codes if c["kind"] == "exercise"}
    sols = {c["ex"] for _, c in codes if c["kind"] == "solution"}
    checks = {c["ex"]: (i, c["src"]) for i, c in codes if c["kind"] == "check"}
    if not set(stubs) == sols == set(checks):
        raise SystemExit(f"{meta['slug']}: every exercise needs exercise=, check= and solution= ({sorted(stubs)}, {sorted(checks)}, {sorted(sols)})")
    setup = (f"import sys, warnings; sys.path.insert(0, {str(ROOT)!r})\n%matplotlib inline\n"
             "from IPython.display import set_matplotlib_formats\n" if False else
             f"import sys; sys.path.insert(0, {str(ROOT)!r})\n%matplotlib inline")
    cells, where = [nbformat.v4.new_code_cell(setup)], {}
    for i, c in codes:
        if c["kind"] in ("exercise", "check"):
            continue
        if c["kind"] == "solution":
            ex = c["ex"]
            chk = checks[ex][1]
            cells.append(nbformat.v4.new_code_cell(
                f"{stubs[ex]}\n_failed = False\ntry:\n    exec({chk!r}, globals())\nexcept Exception:\n    _failed = True\n"
                f"assert _failed, 'the unsolved stub of {ex} passes its own check'"))
            cells.append(nbformat.v4.new_code_cell(c["src"]))
            cells.append(nbformat.v4.new_code_cell(chk))
            where[checks[ex][0]] = len(cells) - 1
        else:
            cells.append(nbformat.v4.new_code_cell(c["src"]))
            where[i] = len(cells) - 1
    nb = nbformat.v4.new_notebook(cells=cells)
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    out = {}
    for i, n in where.items():
        items = []
        for o in nb.cells[n].outputs:
            if o.output_type == "stream":
                if items and items[-1][0] == "text" and o.name == "stdout":
                    items[-1][1] += o.text
                else:
                    items.append(["text", o.text])
            else:
                d = o.get("data", {})
                if "image/png" in d:
                    items.append(["png", d["image/png"]])
                elif "text/html" in d:
                    items.append(["html", re.sub(r"<style.*?</style>", "", d["text/html"], flags=re.S)])
                elif "text/plain" in d and not re.match(r"<(Figure|Axes|matplotlib)", d["text/plain"]):
                    items.append(["text", d["text/plain"]])
        out[i] = items
    CACHE.mkdir(parents=True, exist_ok=True)
    for old in CACHE.glob(f"{meta['slug']}-*.json"):
        old.unlink()
    cache.write_text(json.dumps(out))
    return out


def _math(content, opts):
    from latex2mathml.converter import convert
    return convert(content, display="block" if opts.get("display_mode") else "inline")


def _box(self, tokens, idx, options, env):
    t = tokens[idx]
    name = t.type.removeprefix("container_").removesuffix("_open").removesuffix("_close")
    if t.nesting == 1:
        title = t.info.strip()[len(name):].strip() or name.capitalize()
        return (f"<details><summary>{html.escape(title)}</summary><div class='fold'>\n" if name == "details"
                else f"<aside class='note'><strong>{html.escape(title)}</strong>\n")
    return "</div></details>\n" if name == "details" else "</aside>\n"


MD = (MarkdownIt("commonmark", {"html": True, "typographer": True}).enable(["table", "strikethrough"])
      .use(dollarmath_plugin, renderer=_math, double_inline=True, allow_digits=False)
      .use(container_plugin, "note", render=_box).use(container_plugin, "details", render=_box))
FMT = HtmlFormatter(nowrap=True)


def md(text):
    return MD.render(text).replace("<table>", "<div class='scroll'><table>").replace("</table>", "</table></div>")


def code_html(src, lang):
    return f"<pre class='code' data-lang='{lang}'><code>{highlight(src, get_lexer_by_name(lang), FMT)}</code></pre>"


def outputs_html(items, stem, alt):
    h = ""
    for n, (k, v) in enumerate(items):
        if k == "png":
            IMG.mkdir(parents=True, exist_ok=True)
            f = IMG / f"{stem}-{n}.png"
            f.write_bytes(base64.b64decode(v))
            WRITTEN.add(f.name)
            h += f"<figure><img loading='lazy' src='img/{f.name}' alt='{html.escape(alt, quote=True)}'></figure>"
        elif k == "html":
            h += f"<div class='scroll out'>{v}</div>"
        else:
            h += f"<pre class='out'>{html.escape(v.rstrip())}</pre>"
    return h


def alt_text(src):
    t = re.findall(r"(?:set_title|suptitle|plt\.title)\(\s*f?[\"'](.+?)[\"']", src)
    return "Chart: " + "; ".join(t) if t else "Chart produced by the code above"


def render(meta, parts, outs):
    """Body HTML. Container blocks may span code blocks, so Markdown is rendered once with placeholders."""
    text, slots = "", {}
    for i, (k, c) in enumerate(parts):
        if k == "md":
            text += c
            continue
        o = outputs_html(outs.get(i, []), f"{meta['slug']}-{i}", alt_text(c["src"]))
        body = code_html(c["src"], c["lang"])
        if c["kind"] == "exercise":
            body = f"<div class='exercise' id='ex-{c['ex']}'><p class='exn'>Exercise {c['ex']}</p>{body}</div>"
        elif c["kind"] == "check":
            body = f"<details class='check'><summary>Check for {c['ex']}</summary><div class='fold'>{body}</div></details>"
            o = ""
        elif c["kind"] == "solution":
            body = f"<details class='solution'><summary>Solution for {c['ex']}</summary><div class='fold'>{body}</div></details>"
        elif c["hide"]:
            body = f"<details class='plotcode'><summary>Code for this output</summary><div class='fold'>{body}</div></details>"
        slots[f"SLOT{i}X"] = f"<div class='cell'>{body}{o}</div>"
        text += f"\n\nSLOT{i}X\n\n"
    h = md(text)
    for s, v in slots.items():
        h = h.replace(f"<p>{s}</p>", v).replace(s, v)
    toc = []

    def anchor(m):
        a = re.sub(r"[^a-z0-9]+", "-", re.sub(r"<.*?>", "", m[1]).lower()).strip("-")
        toc.append((a, re.sub(r"<(?!/?(code|math|mi|mo|mn|msup|msub|mrow)\b).*?>", "", m[1])))
        return f"<h2 id='{a}'>{m[1]}</h2>"
    h = re.sub(r"<h2>(.*?)</h2>", anchor, h)
    if meta["kind"] == "briefs":   # fold the whole reference solution
        h = re.sub(r"(<h2 id='reference-solution'>.*?</h2>)(.*?)(?=<h2 |\Z)",
                   r"\1<details class='solution'><summary>Show the reference solution after you have tried</summary><div class='fold'>\2</div></details>", h, flags=re.S)
    return h, toc


def _pins():
    from importlib.metadata import version
    return {k: version(k) for k in ("numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "statsmodels", "duckdb", "pyarrow", "rasterio", "xlrd", "openpyxl")}


SETUP = f'''# Run this first. On Google Colab it fetches the course and the library versions it was tested with;
# the first time, Colab restarts once: run this cell again. On your own machine it only finds the course folder.
import sys, os, pathlib, subprocess
from importlib.metadata import version, PackageNotFoundError
if "google.colab" in sys.modules:
    if not pathlib.Path("/content/course").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/{REPO}", "/content/course"], check=True)
    def has(p, v):
        try:
            return version(p) == v
        except PackageNotFoundError:
            return False
    need = [f"{{p}}=={{v}}" for p, v in {_pins()!r}.items() if not has(p, v)]
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
        print("Libraries installed. Colab restarts now: run this cell again.")
        os.kill(os.getpid(), 9)
root = next((p for p in [pathlib.Path("/content/course"), pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "coursekit").exists()), None)
assert root, "Open this notebook from inside the course folder"
os.chdir(root)
sys.path.insert(0, str(root))'''


def notebook(meta, parts):
    """Student notebook: no solutions, no outputs."""
    nb = nbformat.v4.new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    cells = [nbformat.v4.new_markdown_cell(f"# {meta['title']}\n\n{meta['summary']}"), nbformat.v4.new_code_cell(SETUP)]
    stop = False
    for k, c in parts:
        if k == "md":
            # A brief may have prose both before and after the worked solution
            # in a single Markdown cell. Never expose the worked memo.
            if meta["kind"] == "briefs":
                visible = []
                for line in c.splitlines(keepends=True):
                    if line.strip() == "## Reference solution":
                        stop = True
                    elif line.startswith("## What to charge"):
                        stop = False
                    if not stop:
                        visible.append(line)
                c = "".join(visible)
            # Notebook Markdown cells render independently. Only fold a
            # complete answer. A note spanning code cells remains readable.
            c = re.sub(r"^::: details ([^\n]+)\n(.*?)^:::[ \t]*$",
                       r"<details><summary>\1</summary>\n\n\2\n</details>", c, flags=re.M | re.S)
            c = re.sub(r"^::: (?:note|details) ?(.*)$", r"**\1**\n", c, flags=re.M)
            c = re.sub(r"^:::[ \t]*$", "", c, flags=re.M)
            if c.strip():
                cells.append(nbformat.v4.new_markdown_cell(c.strip()))
        elif stop or c["kind"] == "solution":
            continue
        elif c["lang"] == "python" and c["run"]:
            cells.append(nbformat.v4.new_code_cell(c["src"]))
        else:
            cells.append(nbformat.v4.new_markdown_cell(f"```{c['lang']}\n{c['src']}\n```"))
    for n, cell in enumerate(cells):
        cell["id"] = f"c{n:03d}"
    nb.cells = cells
    d = ROOT / "notebooks"
    d.mkdir(exist_ok=True)
    nbformat.write(nb, d / f"{meta['slug']}.ipynb")


def sources():
    return sorted((ROOT / "chapters").glob("[0-9]*.md")) + sorted((ROOT / "briefs").glob("B*.md"))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv
    files = [Path(a).resolve() for a in args] or sources()
    built = []
    for f in files:
        if check and f.parent == ROOT / "pages":
            title, body = f.read_text().split("\n", 1)
            assert title.startswith("# ") and md(body).strip(), f
            print(f"== {f.stem}: guide rendered")
            continue
        meta, parts = parse(f)
        outs = execute(meta, parts)
        body, toc = render(meta, parts, outs)
        notebook(meta, parts)
        if check:
            print(f"== {meta['slug']}: runs; exercises verified: {sum(1 for k, c in parts if k == 'code' and c['kind'] == 'check')}")
            for i, items in outs.items():
                for n, (k, v) in enumerate(items):
                    print(f"[block {i}] " + (f"docs/img/{meta['slug']}-{i}-{n}.png" if k == "png" else re.sub(r"<[^>]+>", " ", v)[:1500] if k == "html" else v[:3000]))
        built.append((meta, body, toc))
    if not args:
        from pages import write_site
        write_site(built)
        for f in IMG.glob("*.png"):
            if f.name not in WRITTEN:
                f.unlink()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
