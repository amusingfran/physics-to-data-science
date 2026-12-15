---
id: "B01"
title: The spreadsheets that disagree
part: clients
weeks: "6"
hours: 14
data: [online_retail]
summary: Three exports of the same shop's sales give three different totals. Find out why, and deliver one monthly table you can defend.
client: Casa Marisol, an online home-goods shop
sector: small business
budget: 12 to 16 hours, USD 600 to 1,000 (an assumption, see the last section)
---

## The message

> **Asunto:** las hojas no cuadran
>
> Hola, te escribo porque ya no sé cuál de mis archivos creerle. Tengo la hoja de ventas 2009-2010, la de 2010-2011 y el reporte que baja la tienda en línea. Para 2010 la tienda dice 8.4 millones de libras y si sumo las dos hojas me salen como 9.5. Mi contadora dice que ella no se equivocó, que el problema son mis archivos. Además diciembre de 2010 se ve rarísimo, como que vendimos el doble.
>
> Necesito UNA tabla por mes que yo pueda enseñarle al banco y a mi contadora. Si puedes, también un papel de una página que diga qué pasó, y qué significa cada columna para que no vuelva a pasar. Lo necesito en dos semanas, el banco ya me está apurando.
>
> Gracias, Marisol

::: details English translation
**Subject:** the sheets do not add up

Hi, I am writing because I no longer know which of my files to believe. I have the 2009-2010 sales sheet, the 2010-2011 one, and the report the web shop downloads. For 2010 the web shop says 8.4 million pounds and if I add the two sheets I get about 9.5. My accountant says she did not make a mistake, that the problem is my files. Also December 2010 looks very strange, as if we sold double.

I need ONE table per month that I can show to the bank and to my accountant. If you can, also a one-page paper saying what happened, and what each column means so it does not happen again. I need it in two weeks, the bank is already pushing me.

Thanks, Marisol
:::

## What you have

Three exports. The sales are real: they are the line items of a UK online gift-ware shop from December 2009 to 9 December 2011 (the UCI "Online Retail II" data set, see the course data page). The company, the owner and the three messy files are invented around it. We split the real table into the three exports below, each with its own habits, the way three programs would. Amounts are in pounds.

- **Sheet A, 2009-2010:** English column names, dates as real dates, customer number as a decimal.
- **Sheet B, 2010-2011:** Spanish column names, dates as text `dd/mm/yyyy hh:mm`, customer number as text ending in `.0`.
- **Web report:** one row per invoice with its total, only for registered customers and only for invoices that were not cancelled.

Budget: 12 to 16 hours. Deadline: two weeks. Marisol will read one page, and her accountant will read the table.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()

def make_exports():
    d = load("online_retail")
    cut = int(np.flatnonzero(d.invoice_date.diff().dt.total_seconds() < -3 * 86400)[0])   # where sheet 2 starts
    a, b = d.iloc[:cut], d.iloc[cut:]
    e1 = a.rename(columns={"invoice": "Invoice", "stock_code": "StockCode", "description": "Description", "quantity": "Quantity",
                           "invoice_date": "InvoiceDate", "price": "Price", "customer_id": "CustomerID", "country": "Country"})
    e1["CustomerID"] = e1["CustomerID"].astype("float64")
    e2 = pd.DataFrame({"factura": b.invoice, "codigo": b.stock_code, "descripcion": b.description, "cantidad": b.quantity,
                       "fecha": b.invoice_date.dt.strftime("%d/%m/%Y %H:%M"), "precio_unit": b.price,
                       "cliente": b.customer_id.astype("string") + ".0", "pais": b.country})
    ok = a[~a.invoice.str.startswith("C") & a.customer_id.notna() & (a.invoice_date < b.invoice_date.min())]
    web = pd.concat([ok, b[~b.invoice.str.startswith("C") & b.customer_id.notna()]])
    e3 = (web.assign(total=web.quantity * web.price).groupby("invoice")
          .agg(fecha=("invoice_date", "min"), cliente=("customer_id", "first"), total=("total", "sum")).reset_index())
    return e1, e2, e3

e1, e2, e3 = make_exports()
print("sheet A", e1.shape, "| sheet B", e2.shape, "| web report", e3.shape)
print(e2.head(2).to_string())
print("web report, 2010:", round(e3[pd.to_datetime(e3.fecha).dt.year == 2010].total.sum()))
add = (e1.Quantity * e1.Price).groupby(e1.InvoiceDate.dt.year).sum().add(
      (e2.cantidad * e2.precio_unit).groupby(pd.to_datetime(e2.fecha, format="%d/%m/%Y %H:%M").dt.year).sum(), fill_value=0)
print("sheet A + sheet B, 2010:", round(add[2010]))
```

## Before you start

Ask these before you open a spreadsheet. Marisol will not know most of the answers, and that is useful to know.

::: details What does "sold" mean to Marisol and to the bank?
Gross sales, sales minus returns, or money collected? Does the shop charge postage, and is it income? The files hold goods, postage lines, bank charges, a marketplace fee and a bad-debt adjustment in the same column. You cannot add them and call it "sales". Decide a definition, write it down, and show the other versions in a bridge table.
:::

::: details Do the sheets cover different periods?
Check the first and last date of each sheet before you add anything. If the years overlap, the overlap is counted twice. Check it with the rows themselves, not only with the dates.
:::

::: details Are the dates day-first or month-first?
Sheet B stores dates as text. `01/12/2010` is 1 December. Parsed month-first, it becomes 12 January and nothing complains. Always pass the format, and check the month counts afterwards.
:::

::: details Which rows are the same sale twice, and which only look like it?
Two identical lines on the same invoice may be a double paste or two units scanned separately. You cannot know from the file. Remove what you can prove (the same row in both sheets) and show the size of what you cannot prove, so the owner can check three invoices on paper.
:::

::: details Which month does a cancellation belong to?
To the month it was booked, or to the month of the sale it cancels? The file only knows the first. Say so, and look at the two largest orders in the file.
:::

::: details Who is missing from the web report?
It has no cancellations and no sales to customers without a number. If you reconcile it to the sheets, the difference should be explained by exactly those two things. If a residual is left, you have not understood it.
:::

## Deliverable

Three files and one chart, delivered as a short e-mail:

1. `monthly_table.csv`: one row per month, with the columns defined below, a flag for the incomplete month, and no row that depends on a hidden choice.
2. `note.pdf` or `note.md`: one page in plain Spanish or English (the client writes Spanish), starting with what to do, with a bridge from the naive total to your total.
3. `data_dictionary.csv`: one row per column of the table, with meaning, unit and the rule used.
4. One chart that Marisol can put in a bank folder.

Scoring (10 points):

- **2** The overlap between the sheets is found with rows, quantified in rows and pounds, and removed once.
- **2** Every difference between sheets and web report is explained and the reconciliation closes to the penny.
- **2** Revenue is defined, with returns, postage and fees separated, and the choice is stated.
- **2** The note starts with the action, has no jargon, and says what is not known.
- **2** The dictionary and the table let a stranger rebuild the numbers, and the half month is flagged.

## Reference solution

First put both sheets in one shape, parse the dates with an explicit format, and add them up the way Marisol did.

```python
def tidy_a(e):
    return pd.DataFrame({"invoice": e.Invoice, "stock_code": e.StockCode, "description": e.Description, "quantity": e.Quantity,
                         "date": pd.to_datetime(e.InvoiceDate), "price": e.Price, "customer": e.CustomerID.astype("Int64"), "country": e.Country})

def tidy_b(e):
    return pd.DataFrame({"invoice": e.factura, "stock_code": e.codigo, "description": e.descripcion, "quantity": e.cantidad,
                         "date": pd.to_datetime(e.fecha, format="%d/%m/%Y %H:%M"), "price": e.precio_unit,
                         "customer": pd.to_numeric(e.cliente).astype("Int64"), "country": e.pais})

raw = pd.concat([tidy_a(e1).assign(source="A"), tidy_b(e2).assign(source="B")], ignore_index=True)
raw["amount"] = raw.quantity * raw.price
raw["month"] = raw.date.dt.to_period("M")
first, second = raw[raw.source == "A"], raw[raw.source == "B"]
print("sheet A ends", first.date.max(), "| sheet B starts", second.date.min())
print("naive total of both sheets:", round(raw.amount.sum()))
```

The sheets overlap by nine days. Prove it with the rows.

```python
key = ["invoice", "stock_code", "quantity", "date", "price", "customer"]
overlap = first[first.date >= second.date.min()]
as_key = lambda x: x[key].assign(customer=x.customer.fillna(0)).drop_duplicates()
found = as_key(overlap).merge(as_key(second), on=key).shape[0]
print(f"{len(overlap)} rows of sheet A fall in the days that sheet B also covers; {found} of {len(as_key(overlap))} distinct ones are in B")
print("value counted twice:", round(overlap.amount.sum()))
rest = raw.drop(overlap.index)
dup = rest.duplicated(key + ["description", "country", "source"])
print(f"{dup.sum()} more rows repeat an earlier row of the same sheet, worth {round(rest[dup].amount.sum())}, on {rest[dup].invoice.nunique()} invoices")
```

Now classify every line. Goods are what Marisol sells. Postage and fees are not goods, and a few lines are bank charges, a marketplace fee, a bad-debt adjustment and test items.

```python
SHIP = {"POST", "DOT", "C2"}
OTHER = {"M", "m", "D", "S", "BANK CHARGES", "ADJUST", "ADJUST2", "AMAZONFEE", "B", "CRUK", "TEST001", "TEST002"}
def kind(code):
    if code in SHIP: return "shipping"
    if code in OTHER or code.startswith("gift_"): return "other"
    return "goods"

rest = rest.assign(kind=rest.stock_code.map(kind), cancel=rest.invoice.str.startswith("C"))
clean = rest[~dup]
print(clean.groupby("kind").amount.agg(lines="size", pounds="sum").round(0))
g = clean[clean.kind == "goods"]
print("cancelled-invoice lines are", round(100 * g.cancel.mean(), 1), "% of goods lines")
print(g.loc[g.amount.abs().nlargest(4).index, ["invoice", "date", "quantity", "price", "amount"]].to_string())
```

Build the monthly table. Cancellations go in the month they were booked.

```python
sales_g = g[~g.cancel]
monthly = pd.DataFrame({
    "sales": sales_g.groupby("month").amount.sum(),
    "returns": g[g.cancel].groupby("month").amount.sum(),
    "shipping": clean[clean.kind == "shipping"].groupby("month").amount.sum(),
    "other": clean[clean.kind == "other"].groupby("month").amount.sum(),
    "invoices": sales_g.groupby("month").invoice.nunique(),
    "customers": sales_g.groupby("month").customer.nunique(),
    "guest_share": sales_g[sales_g.customer.isna()].groupby("month").amount.sum() / sales_g.groupby("month").amount.sum(),
}).fillna(0)
monthly["net_goods"] = monthly.sales + monthly.returns
monthly["complete"] = monthly.index != pd.Period("2011-12")
show = monthly.loc[["2010-11", "2010-12", "2011-01", "2011-11", "2011-12"], ["sales", "returns", "shipping", "other", "net_goods", "invoices", "guest_share", "complete"]]
print(show.round({"sales": 0, "returns": 0, "shipping": 0, "other": 0, "net_goods": 0, "guest_share": 3}).to_string())
print("months:", len(monthly), "| net goods, all months:", round(monthly.net_goods.sum()))
```

Close the books. The web report must equal our own numbers once we ask the same question of our table, and the naive total must bridge to the clean one.

```python
ours = rest[~rest.cancel & rest.customer.notna()].groupby("month").amount.sum()
web = e3.assign(month=pd.to_datetime(e3.fecha).dt.to_period("M")).groupby("month").total.sum()
print("largest monthly gap between web report and our table, same question:", round((ours - web).abs().max(), 6))
print("web report total", round(web.sum()), "| goods sales without customer number:", round(sales_g[sales_g.customer.isna()].amount.sum()),
      "| in-sheet duplicates of registered customers:", round(rest[dup & ~rest.cancel & rest.customer.notna()].amount.sum()))

bridge = pd.Series({
    "naive total of both sheets": raw.amount.sum(),
    "minus days counted twice": -overlap.amount.sum(),
    "minus repeated rows": -rest[dup].amount.sum(),
    "minus postage lines": -clean[clean.kind == "shipping"].amount.sum(),
    "minus fees and adjustments (negative: adds back)": -clean[clean.kind == "other"].amount.sum(),
    "net goods (sales minus returns)": g.amount.sum()})
print(bridge.round(0).to_string())
print("check, should be 0:", abs(round(bridge.iloc[:-1].sum() - g.amount.sum(), 6)))
print(f"guests are {100 * sales_g[sales_g.customer.isna()].amount.sum() / sales_g.amount.sum():.1f}% of goods sales; repeated rows are {100 * rest[dup].amount.sum() / g.amount.sum():.2f}% of net goods")
cal = lambda s, d: round(s.groupby(d.dt.year).sum().loc[2010])
print("calendar 2010: naive", cal(raw.amount, raw.date), "| web", round(web[web.index.year == 2010].sum()), "| net goods", round(g.amount[g.date.dt.year == 2010].sum()))
naive_dec = raw.amount[raw.month == "2010-12"].sum()
print("December 2010: naive", round(naive_dec), "| same lines, no overlap or repeats", round(clean.amount[clean.month == "2010-12"].sum()))
```

```python
naive = raw.groupby("month").amount.sum()
fig, ax = plt.subplots()
x = naive.index.to_timestamp()
ax.plot(x, naive / 1e3, color=C.orange, label="Both sheets added")
ax.plot(x, clean.groupby("month").amount.sum() / 1e3, color=C.blue, label="Without double-counted rows")
ax.set_ylabel("Pounds per month (thousands)"); ax.set_ylim(0)
ax.set_title("Adding the sheets inflates December 2010 by half")
ax.annotate("nine days counted twice", (pd.Timestamp("2010-12-01"), naive.loc["2010-12"] / 1e3), (pd.Timestamp("2010-02-01"), 1250),
            arrowprops=dict(arrowstyle="->", color=C.muted), color=C.muted)
ax.legend(loc="lower left")
plt.show()

fig, ax = plt.subplots()
for yr, col in [(2010, C.blue), (2011, C.orange)]:
    s = monthly.net_goods[monthly.index.year == yr]
    ax.plot(s.index.month, s / 1e3, color=col, marker="o", label=str(yr))
ax.plot([11, 12], monthly.net_goods.loc[["2011-11", "2011-12"]] / 1e3, color=C.orange, ls=":")
ax.plot(12, monthly.net_goods.loc["2011-12"] / 1e3, "o", mfc="white", color=C.orange)
ax.text(11.9, monthly.net_goods.loc["2011-12"] / 1e3 + 40, "only 9 days", ha="right", color=C.muted)
ax.set_xticks(range(1, 13)); ax.set_xlabel("Month"); ax.set_ylabel("Net goods sales (thousand pounds)"); ax.set_ylim(0)
ax.set_title("Both years peak in November")
ax.legend()
plt.show()
```

The data dictionary is part of the deliverable, so write it as a table.

```python
dictionary = pd.DataFrame([
    ("month", "calendar month of the invoice date", "yyyy-mm", "day-first dates parsed with an explicit format"),
    ("sales", "goods on invoices that were not cancelled", "GBP", "stock codes of real products only"),
    ("returns", "goods on cancelled invoices (start with C), negative", "GBP", "booked in the month of the cancellation"),
    ("net_goods", "sales + returns", "GBP", "the figure to show the bank"),
    ("shipping", "postage and carriage lines", "GBP", "codes POST, DOT, C2; not part of net_goods"),
    ("other", "bank charges, marketplace fee, bad debt, vouchers, manual and test lines", "GBP", "usually negative; not part of net_goods"),
    ("invoices", "distinct invoices with goods", "count", "cancelled invoices not counted"),
    ("customers", "distinct registered customers with goods", "count", "buyers without a number are not counted"),
    ("guest_share", "share of sales with no customer number", "0 to 1", "these are missing from the web report"),
    ("complete", "False if the month is not fully in the file", "flag", "December 2011 stops on the 9th")],
    columns=["column", "meaning", "unit", "rule"])
print(dictionary.to_string(index=False))
```

::: details Memo to the client (in Spanish)
**Qué hacer.** Usa la nueva tabla mensual para el banco y para tu contadora. No sumes las dos hojas anuales ni uses el reporte de la tienda como total de ventas. Pídele a tu contadora que confirme si el envío y la comisión del marketplace cuentan como ingreso en sus libros.

**Qué pasó.** Tus archivos no están mal, responden preguntas distintas. Las dos hojas se traslapan: ambas traen del 1 al 9 de diciembre de 2010, así que esos días se contaron dos veces (22,523 líneas, unas 377 mil libras). Por eso diciembre de 2010 parecía el doble: sin el traslape son unas 758 mil libras de ventas netas de mercancía, contra 1.13 millones al sumar las hojas. El reporte de la tienda no incluye cancelaciones ni compradores sin número de cliente (13.1% de las ventas, unos 2.6 millones). Además, 11,812 líneas repiten otra de la misma hoja (unas 54 mil libras); las quitamos, pero revisa dos o tres facturas en papel.

**Cifras de 2010, en libras.** Sumando las hojas: 9.49 millones; reporte de la tienda: 8.41; ventas netas de mercancía: 9.14. En los 24 meses y 9 días: 18.93 millones.

**Lo que no sabemos.** Si los precios incluyen IVA, ni si las cancelaciones se reembolsaron. Diciembre de 2011 solo trae nueve días.
:::

::: details English version
**What to do.** Use the new monthly table for the bank and your accountant. Do not add the two yearly sheets, and do not use the web report as your sales total. Ask your accountant to confirm whether postage and the marketplace fee count as income in her books.

**What happened.** Your files are not wrong, they answer different questions. The two sheets overlap: both contain 1 to 9 December 2010, so those days were counted twice (22,523 lines, about 377 thousand pounds). That is why December 2010 looked double: without the overlap it is about 758 thousand pounds of net goods sales, against 1.13 million when the sheets are added. The web report leaves out cancellations and buyers without a customer number (13.1% of sales, about 2.6 million). Also, 11,812 lines repeat another line on the same sheet (about 54 thousand pounds); we removed them, but check two or three invoices on paper.

**2010 figures, in pounds.** Adding the sheets: 9.49 million; web report: 8.41; net goods sales: 9.14. Over the 24 months and 9 days: 18.93 million.

**What we do not know.** Whether prices include VAT, or whether cancellations were refunded. December 2011 has only nine days.
:::

## What to charge and what to say no to

These figures are assumptions to adapt to your country and experience, not market facts. A first project for a small client could be quoted as 12 to 16 hours, about USD 600 to 1,000 (an assumption: hours x your rate), fixed price, with the dictionary and one round of changes included. Check your hours against the cost: the overlap and the classification are two hours each, the memo and the chart four.

Say no to:

- **Deciding what counts as income.** That belongs to her accountant. You show the bridge and the choices.
- **"Fixing" the files in place.** You deliver a new table and a method. You do not edit the shop's database.
- **A monthly update for free.** Offer a fixed fee per month, or a script she can run herself.
- **A forecast for the bank.** It is a different job with a different question. Put it in a second quote.
