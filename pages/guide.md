# How it works
One chapter at a time, the same shape every week, and a client brief when you can already solve it.

## A normal week

Plan about 24 hours and keep 6 as a buffer. Swap days freely; keep Saturday's review.

| Day | What | Hours |
|---|---|---|
| Monday | Read the chapter and run its code | 5 |
| Tuesday | Exercises, without opening the solutions | 5 |
| Wednesday | The same method on a question of your own, same data | 5 |
| Thursday | Finish. Answer the interview questions out loud | 5 |
| Friday | Client brief, if the week has one. If not, catch up | 3 |
| Saturday | Redo one exercise from two weeks ago from memory. Commit and push | 1 |
| Sunday | Off | |

Add ten minutes of [cards](cards.html) every day from week 2, and one [SQL gym](sql-gym.html) query a day from week 3. SQL is the first filter in most interviews, so it starts early and never stops.

**If you miss days,** start again at the first unchecked chapter. Nothing expires. Weeks 6, 13 and 20 have lighter chapters, so use them to catch up.

## The client briefs

Twelve companies write to you. Their messages are vague, like real ones. You decide what the problem is, what to deliver and what to charge. Four are marked **Core**: do those. The other eight are there when you want more practice or that industry.

The companies are invented. The data are real and public, from other companies and countries, so each brief says what had to be assumed.

## Working on your Mac

You need [uv](https://docs.astral.sh/uv/) and the course folder. Install everything:

```bash
uv sync
```

Open the notebooks:

```bash
uv run jupyter lab notebooks
```

## Working on a tablet or a borrowed computer

Press **Open in Colab** on any chapter. It runs in the browser and fetches the course by itself. Save a copy in your Drive before you start, or your changes are lost.

## Rules that make it work

1. **Thirty minutes before the solution.** The struggle is the part that stays.
2. **If you opened the solution, redo the exercise tomorrow** from an empty cell.
3. **Use AI as a reviewer.** Ask it to attack your code or to interview you. Never publish a line you cannot explain.
4. **Write the conclusion first.** Every notebook starts with one sentence: what should someone do differently?

## Move your progress to another device

Checkmarks and cards live in this browser. Save them to a file here and load it on the other device.

<div class="row"><button class="btn" id="export" type="button">Save progress to a file</button> <label class="btn plain">Load progress <input id="import" type="file" accept="application/json" style="max-width:13rem"></label></div>
<p id="import-msg" role="status"></p>
