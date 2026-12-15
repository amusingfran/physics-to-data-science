# How it works
Start with [Chapter 1](01-python-for-julia-users.html). Keep the lesson open beside a working copy of its notebook, a document that mixes text, code and output. Before you run a cell, predict one thing you expect to see. Run it with Shift+Enter, then compare the result with your prediction.

By the end of this page you can run a lesson, check an exercise yourself and move your place to a second device.

## A normal week

This example assumes you have 30 hours available. Adjust the pace to your week. The six study days below add up to 24 hours, leaving six hours in a 30-hour week. If you have longer days, move on when you can reproduce the result from a blank cell and explain a failure case. Keep the delayed review even if you combine days.

| Day | What | Hours |
|---|---|---|
| Monday | Read the chapter and run its code | 5 |
| Tuesday | Exercises, without opening the solutions | 5 |
| Wednesday | The same method on a question of your own, same data | 5 |
| Thursday | Finish. Answer the interview questions out loud | 5 |
| Friday | Client brief, if the week has one. If not, catch up | 3 |
| Saturday | Redo one exercise from two weeks ago from memory. Save a checkpoint | 1 |
| Sunday | Off | |

Use the buffer for cards, SQL and any brief time beyond Friday. Extend the schedule if these compete for the same hours. Set aside ten minutes of [cards](cards.html) every day from week 2, and one [SQL gym](sql-gym.html) query a day from week 3. Before the SQL lessons, use this time to read the question and identify what one row should represent.

**If you miss days,** start again at the first unchecked chapter. Nothing expires. Before adding catch-up work in weeks 6, 13 or 20, count the time for that week’s brief too.

## The client briefs

Twelve companies write to you. Their messages are vague, like real ones. You decide what the problem is, what to deliver and what to charge. Four are marked **Core**: do those. The other eight are there when you want more practice or that industry.

Friday is a starting session. Compare the hours on the brief with the time you have left this week. For a hypothetical eight-hour brief, three hours on Friday leave five hours for the buffer or a later session. Use the first session to define the decision and a checkable deliverable.

The companies are invented. The data are real and public, from other companies and countries, so each brief says what had to be assumed.

## Working on your Mac

Get the course folder from the repository using **Code → Download ZIP**, then unzip it. Install [uv](https://docs.astral.sh/uv/), the tool that sets up Python and the libraries used here. Open Terminal, type `cd ` with a trailing space, drag the extracted folder into the window and press Return. This sets the directory for the commands below.

Run this command in the directory containing `pyproject.toml`. It prepares a separate Python environment for the course.

```bash
uv sync
```

When the prompt returns without an error, launch JupyterLab, the browser editor for notebooks. Leave the terminal open during the session.

```bash
uv run jupyter lab notebooks
```

Open the notebook whose number matches the chapter. Make a copy before editing. Run the setup cell first. The course package `coursekit` reads prepared data and fetches certain files on first use, so keep an internet connection available. If Python cannot import the package, check that you launched JupyterLab with the command above from the course directory.

At an exercise replace `raise NotImplementedError` with your calculation. Run the function cell and then the check below. A failed assertion means a condition in the check evaluated to false. Read the last line, test a smaller input and run both cells again.

::: details Going deeper
Git keeps a history of your files. Remove private inputs and outputs before staging. An earlier commit retains them even if you later delete them. In a separate repository for your own work, `git status` lists changes, `git add analysis.ipynb` stages a file named `analysis.ipynb`, and `git commit -m "Check forecast dates"` records that selection locally. A ZIP download has no Git history. A push copies commits to a configured remote repository. Inspect the destination and remove private inputs and outputs before sharing.
:::

## Working on a tablet or a borrowed computer

Press **Open in Colab** on any chapter. It runs in the browser and fetches the course by itself. Save a copy in your Drive before you start. Run the setup cell. If it installs libraries and restarts Colab, run that cell again before continuing.

## Rules that make it work

1. **Thirty minutes before the solution.** The struggle is the part that stays.
2. **If you opened the solution, redo the exercise tomorrow** from an empty cell.
3. **Use AI as a reviewer.** Ask it to attack your code or to interview you. Never publish a line you cannot explain.
4. **Write the conclusion first.** Every notebook starts with one sentence: what should someone do differently?

## Move your progress to another device

Mark **Done** on the lesson or the plan. Checkmarks and card history stay in this browser profile for this site. Private browsing, clearing site data or switching devices can leave you with an empty plan. Your notebook files are separate.

Choose **Save progress to a file** below. Transfer the JSON file to your other device and open this page there. Back up any existing progress first. **Load progress** replaces the local list and card history. Reload the plan to check your place.

**Quick check.** You imported the file and your code is missing. What should you open?

::: details Answer
Open your saved notebook copy in JupyterLab or Drive. The progress file contains only completion marks and card history.
:::

<div class="row"><button class="btn" id="export" type="button">Save progress to a file</button> <label class="btn plain">Load progress <input id="import" type="file" accept="application/json" style="max-width:13rem"></label></div>
<p id="import-msg" role="status"></p>
