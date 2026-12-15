# From physics to data science

A 26-week, hands-on course that takes a physicist to data scientist, on real public data: CERN collisions, credit defaults, electricity demand, satellite images, machine sensors and market returns. Goodness-of-fit testing runs through all of it.

**Read it online:** https://amusingfran.github.io/physics-to-data-science/

- 23 chapters, with exercises that check themselves
- 12 client briefs: a vague message, real data, a budget and a deliverable
- A SQL gym, daily statistics cards and an interview bank
- Every chapter as a notebook, for Colab or your own machine

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
uv run jupyter lab notebooks
```

Datasets whose licence allows it are in `data/prepared`. The rest are downloaded from their source the first time you load them.

## Change it

Chapters live in `chapters/`, briefs in `briefs/`. The format is in [AUTHORING.md](AUTHORING.md). This runs everything that changed and rebuilds the site in `docs/`:

```bash
uv run python tools/build.py
```

```bash
uv run python tools/pdf.py
```

## How it was made

Written with AI assistance: every code block was executed on the real data, and the exercises are tested automatically. Found a mistake? Open an issue.

## Licence

Code: MIT. Each dataset keeps its own licence, listed on the course's data page. Contains modified Copernicus Sentinel data.
