# How a chapter is written

One Markdown file per chapter in `chapters/NN-slug.md` (briefs: `briefs/BNN-slug.md`). `tools/build.py` runs every code block in order in one kernel, on real data, and produces the web page, the student notebook and the PDF from it. A chapter that raises an error does not build.

## Front matter
```
---
id: "04"
title: Goodness of fit I
part: lab            # lab | industry | satellite | production | quant ; briefs use: clients
weeks: "3"
hours: 20
data: [nist_gauss3, nist_certified]
summary: One sentence: what you will be able to do.
---
```
Briefs add `client:` (fictional, clearly generic business name), `sector:` (industry | finance | small business) and `budget:` (hours and a price range in USD labelled as an assumption).

## Sections, in this order (## headings, exact names)
1. `## The problem` - a concrete situation with a decision at stake. 80-150 words.
2. `## The data` - what a row is, where it comes from, its known dirt. Load and look at it.
3. Two to five `##` sections with your own descriptive titles: the worked content, mixing short explanation, maths and code.
4. `## Exercises` - 3 to 5 auto-checked exercises.
5. `## What a company would ask` - 2-3 realistic requests and what a good answer delivers.
6. `## Interview` - 3 questions, each as `**Question?**` then the answer inside `::: details Answer` ... `:::`.
7. `## Take it further` - one optional extension and up to 3 references (real books/pages you are sure exist).

Briefs use instead: `## The message` (the client's vague e-mail, 60-120 words, quoted with >), `## What you have` (data, budget, deadline), `## Before you start` (the questions a professional would ask first, and the traps, each hidden in a details block), `## Deliverable` (exact format and a scoring list of 5 items), `## Reference solution` (executed code and the short memo to the client inside one or more ::: details blocks; the code itself is written as normal code blocks in the section, the builder folds the entire section), `## What to charge and what to say no to`.

## Code blocks
- ```` ```python ```` runs and is shown with its output.
- ```` ```python hide ```` runs, code folded on the page, output shown (long plotting code).
- ```` ```python norun ```` shown, not run. Say in the text that it was not run and why. Also use ```` ```bash ```` / ```` ```julia ```` / ```` ```sql ```` for things only shown.
- Exercises come as three blocks with the same id, right after the prose that states the task:
  ```` ```python exercise=4.1 ```` stub: signature, docstring, `raise NotImplementedError`
  ```` ```python check=4.1 ```` asserts with helpful messages, ending with `print("4.1 correct")`
  ```` ```python solution=4.1 ```` full solution, redefining the same function(s)
  The builder proves that the stub fails the check and the solution passes it. Checks must accept any correct implementation, use tolerances, and never compare with the hidden solution's internals.
- First code block of every chapter:
  ```python
  import numpy as np, pandas as pd
  from coursekit import load, path, sql, C, style
  plt = style()
  ```
- `load("name")`, `path("name")`, `sql("SELECT ... FROM name")` (DuckDB; pass DataFrames as keywords). See coursekit/builders for the exact names and columns.
- Colours: `C.blue, C.orange, C.aqua, C.yellow, C.magenta, C.green, C.violet, C.red, C.muted`, in that order. Never dual y axes. Label axes with units. Title states the finding. Legend for 2+ series. 2 to 5 figures per chapter.
- Whole chapter runs in under 90 seconds on a laptop. Seeds fixed with `np.random.default_rng(...)`. No warnings in the output. No prints longer than 25 lines.

## Text
- English, second person, plain verbs, short paragraphs. No hype, no emojis, no "Let's dive in", no em-dash chains.
- Reader: master's in physics (atomic physics), knows Julia and Mathematica, new to Python, rusty in statistics. Use physics as the bridge and say where the analogy breaks. Never explain physics they know.
- Every number in the prose must come from the executed output. Run first, write after. Say what surprised you in the data. State limits honestly.
- Maths: inline `$...$`, display `$$...$$`. Only plain LaTeX (frac, sum, sqrt, hat, bar, mathrm, Greek, sub/superscripts, left/right, int, prod, log, exp); no `align`, `cases` or custom macros.
- `::: note Title` ... `:::` for a physics bridge or a caution; `::: details Title` ... `:::` for folded content.
- 1200-2200 words of prose per chapter, 500-900 per brief.

## Check your work
`unset VIRTUAL_ENV; uv run python tools/build.py chapters/04-goodness-of-fit-1.md --check` runs one file and prints every output so you can compare numbers with your prose; images go to `docs/img/`. Look at your figures with the Read tool.
