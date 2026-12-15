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

Marisol needs a monthly sales figure her accountant can trace back to an invoice. By the end you can:

- Put exports with different dates and customer identifiers into one table.
- Measure the overlap and distinguish it from repeated lines inside a sheet.
- Reproduce the web report and explain how its total relates to net goods sales.
- Deliver a monthly table, a chart and a data dictionary.

**Grain** means what one row represents. A **mask** is a true-or-false test for each row that lets you select the rows you need. **Overlap** is the shared export period where the same lines may appear in both files. **Signed adjustments** are additions or deductions recorded with their positive or negative sign. The **web report rules** specify which invoices count and how their lines are added. For more practice, see [labelled tables and masks](01-python-for-julia-users.html), [row grain and joins](08-sql-1-chinook.html) and [retail cleaning](09-sql-2-messy-retail.html).

The line items are real UK online gift-ware sales from December 2009 to 9 December 2011, from UCI's Online Retail II data set. See the [course data page](data.html) for the source. The shop, owner and exports are fictional. All amounts are in pounds sterling (GBP).

| Export | One row | What differs |
|---|---|---|
| Sheet A, 2009–2010 | One product or charge on an invoice | English names, date values, customer number stored as a decimal |
| Sheet B, 2010–2011 | One product or charge on an invoice | Spanish names, day-first date text, customer number stored as text ending in `.0` |
| Web report | One invoice | Registered buyers only, with cancelled invoices excluded |

The budget allows 12 to 16 hours and the deadline is two weeks. The owner wants a page she can read and a table her accountant can check.

The setup prepares the three exports. Read `.shape` as rows followed by columns. In the preview, look for two rows with the same invoice number. The two totals at the end reproduce the disagreement before any cleaning.

::: details Going deeper
The export constructor splits where the source dates jump backwards. The second export starts before the first one ends, so the shared days can contain the same transactions. It changes column names and storage types to mimic two exports. The web report keeps the later sheet's copy within the overlap, filters to its eligible invoices and sums their line values by invoice.
:::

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

The preview shows that invoice 536365 includes a holder and a lantern. Comparing an invoice count from the web report with a line count from sheet B would give different answers even if their pound totals agreed.

## Before you start

::: details Which money figure will the bank use?
Ask whether the accountant needs merchandise sales, sales after returns or cash received. The files record invoices and adjustments. Cash received, refunds paid and the treatment of postage or fees need confirmation outside the file.
:::

::: details Where do the exports overlap?
Check their date ranges, then look for the same invoice lines in each sheet. Decide how to count repeated copies of one line before removing anything.
:::

::: details How should you read the dates and customer numbers?
Read 01/12/2010 as 1 December. Parse the full day-first format and inspect month counts. Keep a missing customer number as missing so all guest buyers stay eligible for sales totals without becoming one registered account.
:::

::: details What does a repeat prove?
A copy across exports can be removed when the source and repeated row counts support it. Inside one sheet, identical records may be data-entry repeats or separately scanned items. Quantify the assumption and ask the owner to check a few original invoices.
:::

::: details When should a return count?
Use the month when the cancellation was booked. Moving it to the original sale month would require a reliable link between the invoices. Inspect large sales and cancellations before signing off.
:::

::: details Which sales can appear in the web report?
Match its rules for dates, cancelled invoices and customer numbers. Keep its original line types and within-sheet repeats for this comparison. A residual, the amount still unexplained after matching the rules, needs investigation.
:::

Match row grain before comparing exports. Keep the web report reconciliation separate from the bank's goods calculation. State the repeat policy and mark the partial month.

| If you see this | Use this |
|---|---|
| Overlapping dates | Match line keys and compare their counts in both sheets |
| Different totals for the same month | Match inclusion rules, then build a bridge table of signed adjustments |
| Missing days at the end of the file | Flag the month as incomplete |

## Deliverable

Draft a short e-mail with three files and one chart:

1. `monthly_table.csv` with one row per month and an explicit completeness flag.
2. `note.pdf` or `note.md` with an action first, a bridge from the raw total and the remaining questions. Use plain Spanish or English.
3. `data_dictionary.csv` with each column's meaning, unit and calculation rule.
4. One chart with readable units and a label on any partial month.

Scoring (10 points):

- **2** Find the overlap by matching rows, measure it in rows and pounds, and remove one copy.
- **2** Reproduce the web report to the penny under its rules and explain why the bank table differs.
- **2** Define goods sales and show returns, postage and fees separately.
- **2** Lead the note with the action and state what Marisol or her accountant must confirm.
- **2** Supply enough detail for another person to rebuild the table and identify the incomplete month.

## Reference solution

### Put the exports on the same footing

What would one invoice contribute to a monthly sales total? Use the preview for invoice 536365. The two displayed lines contribute $6\times2.55=15.30$ and $6\times3.39=20.34$ pounds. Together these lines contribute £35.64. Another export containing the same two lines would add the same £35.64 again. Suppose that second export also has a £10 guest invoice outside the overlap, and the two displayed lines are the only lines in the registered invoice in this example. Adding the exports gives £81.28. Match the two registered lines on invoice number, product and the other key fields, keep one copy of each, and subtract £35.64 to get £45.64. The web rules then exclude the £10 guest invoice, leaving £35.64 in the web report. The two lines on invoice 536365 count as one invoice.

In general a line contributes $q p$, where $q$ is the signed quantity and $p$ is the unit price in pounds. The invoice total sums these contributions across its lines. The web report performs that sum only for invoices eligible under its rules.

Run the setup first and then follow the solution cells in order. The two `tidy_` functions produce DataFrames, or labelled tables, with the same column names and types. Read the date format as day, month, four-digit year, hour and minute. Pandas `Int64` stores whole identifiers and allows missing values. `concat` stacks the tables. The new `source` column and the fresh row index let you trace a record back to its sheet.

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

Sheet B starts on 1 December 2010 and sheet A runs through 9 December. This identifies where to look for the overlap. The raw total of £19,287,251 spans the whole file.

### Count lines as well as distinct keys

Would a match on distinct keys establish how many copies to remove? A key is the group of fields you use to identify a line. If A contains keys X, X, Y and B contains X, Y, both distinct keys match, but X occurs twice in A and once in B. The supplementary check counts rows for each full line key, including description and country, in both sheets over the shared timestamps. It keeps missing fields in the count and checks that both the keys and their counts match.

`as_key` makes a key-only table and uses zero as a temporary stand-in for a missing customer during the match. That assumes zero is not a real customer number. `merge` keeps the common keys here. Once the row counts match, `drop` removes the earlier sheet's overlap by row index. `duplicated` marks later occurrences of matching rows inside each remaining sheet.

```python
key = ["invoice", "stock_code", "quantity", "date", "price", "customer"]
overlap = first[first.date >= second.date.min()]
as_key = lambda x: x[key].assign(customer=x.customer.fillna(0)).drop_duplicates()
found = as_key(overlap).merge(as_key(second), on=key).shape[0]
print(f"{len(overlap)} rows of sheet A fall in the days that sheet B also covers; {found} of {len(as_key(overlap))} distinct ones are in B")
print("value counted twice:", round(overlap.amount.sum()))
full_key = key + ["description", "country"]
overlap_b = second[second.date <= first.date.max()]
counts_a = overlap.groupby(full_key, dropna=False).size().sort_index()
counts_b = overlap_b.groupby(full_key, dropna=False).size().sort_index()
pd.testing.assert_series_equal(counts_a, counts_b)
print("full line keys and their row counts match across the overlap")
rest = raw.drop(overlap.index)
dup = rest.duplicated(key + ["description", "country", "source"])
print(f"{dup.sum()} more rows repeat an earlier row of the same sheet, worth {round(rest[dup].amount.sum())}, on {rest[dup].invoice.nunique()} invoices")
```

| Evidence | Count or value |
|---|---:|
| Sheet A rows in the overlap | 22,523 |
| Distinct overlap keys found in B | 22,202 of 22,202 |
| Signed amount removed from A | £377,488 |
| Remaining in-sheet repeats | 11,812 rows on 4,387 invoices |
| Signed amount of those repeats | £54,228 |

Sheet B supplies the overlap copy. The full-key check confirms the same number of occurrences of each line in both sheets. Treat removing in-sheet repeats as a reporting assumption and retain a list for the owner to check.

**Quick check.** If the counts for X differ across sheets, what would you investigate before dropping the overlap?

::: details Answer
Check which export is authoritative and inspect the original invoice or line IDs. Knowing X occurs in both exports leaves the extra occurrence unresolved.
:::

### Decide what goes into net goods sales

Start with what the shop actually sells. Keep postage and the other adjustments in separate categories. A cancellation has an invoice number that starts with C. Its signed line amount usually reduces net goods sales.

For a hand calculation, take £90 of sales, a return of −£15 and £4 of postage. Net goods sales are $90+(-15)=75$ pounds. Adding the already negative return reduces the total once. The £4 goes into shipping.

The next cell uses `.map(kind)` to apply the same classification to each product code. The named sets in the code are the stock-code inventory for postage, fees and adjustments. Inspect the largest absolute line values after classification.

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

| Kind | Lines | Signed total (GBP, rounded) |
|---|---:|---:|
| Goods | 1,027,237 | 18,927,399 |
| Shipping | 3,788 | 433,411 |
| Other | 2,011 | −505,276 |

Cancellations account for 1.7% of goods lines. The two largest positive goods lines have matching opposite amounts nearby in time. Those pairs explain why large invoices can make gross sales look very different from net goods sales. A matching amount alone cannot confirm that cash was refunded.

### Build the bank table

`groupby("month")` partitions rows by calendar month. Each group gets a separate sum or count. `nunique` counts distinct invoice or customer numbers and skips missing values. `guest_share` divides non-cancelled goods sales without a customer number by all non-cancelled goods sales for that month.

The resulting Series, or labelled vectors, line up by month in the DataFrame. The cell fills absent group totals with zero for this table. If a future month has zero total sales, review the share explicitly because its denominator is zero.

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

Read December 2010 across the sales, returns and net columns. The displayed pounds give $775{,}638+(-17{,}548)=758{,}090$. The output shows £758,091 because it adds the underlying amounts before rounding. Keep the underlying precision for the reconciliation.

The table covers 25 calendar months, with December 2011 flagged incomplete. Cancellations stay in the month recorded on their invoice, including when the original sale belongs to a different month.

### Close two reconciliations

First ask what the web report would show if built from the sheets. Apply its filter to `rest`, which has one copy of the overlap and still contains within-sheet repeats. Keep all line types, exclude cancellations and require a customer number. Group the report by the invoice date stored there. Check that both series contain the same months before relying on their difference.

Then ask how to get from the raw sheets to net goods sales. A **bridge table** reconciles totals through signed adjustments. In the small £75 example, an all-lines total of £79 drops to £75 when you take out shipping. If an excluded category had a negative signed total, its removal would instead raise net goods sales.

```python
ours = rest[~rest.cancel & rest.customer.notna()].groupby("month").amount.sum()
web = e3.assign(month=pd.to_datetime(e3.fecha).dt.to_period("M")).groupby("month").total.sum()
pd.testing.assert_index_equal(ours.index, web.index)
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

Both web series have the same month index. The monthly web report gap and the bridge remainder both print as zero to six decimal places. The web report matches at penny precision under the same inclusion rules. The bank table answers a different question.

| Whole-file bridge | GBP, rounded |
|---|---:|
| Both sheets added | 19,287,251 |
| Remove the overlap | −377,488 |
| Remove in-sheet repeats | −54,228 |
| Remove shipping | −433,411 |
| Remove other adjustments | +505,276 |
| Rounding residual from displaying whole pounds | −1 |
| Net goods sales | 18,927,399 |

The rounding residual applies only to the displayed bridge. The code reconciles using the underlying amounts.

The web report totals £17,431,551. It retains £56,747 of repeated non-cancelled lines on registered invoices. The signed £54,228 removed in the bank bridge covers all within-sheet repeats and has a different scope.

Guest sales contribute £2,575,279, or 13.1% of non-cancelled goods sales. The removed in-sheet repeats amount to 0.29% of net goods sales.

**Quick check.** Which figure keeps sales from guests?

::: details Answer
The monthly goods table includes guest sales. Only the registered customer count excludes their missing IDs. The web report excludes those invoices altogether.
:::

### Pick a chart and write the dictionary

The first chart compares the raw and cleaned totals for all line types. `to_timestamp()` places each month at its start on the time axis. Dividing by a thousand gives the axis units. The second chart compares net goods sales by month of year. Find the incomplete December point before interpreting the latest change.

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

December 2010 goes from £1,126,445 to £746,724 on the first chart. The £758,091 figure is December's net goods sales after also taking out shipping and other adjustments. The second chart shows a November peak in both years, with December 2011 represented by only nine days.

A **data dictionary** records each field's meaning, unit and calculation. Read each tuple below as one dictionary row. Check that its rules tell the accountant how to reconstruct the sales, returns and guest share. When exporting, keep the month index in the monthly CSV and use the named columns of `dictionary` in the dictionary CSV.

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

The `complete` flag is specific to this file's cutoff. If you refresh the table, establish the new end of coverage before changing the flag. Use the accountant's definitions for any reporting treatment of tax, fees or shipping.

::: details Memo to the client (in Spanish)
**Qué hacer.** Usa la tabla mensual de ventas netas de mercancía para el banco. Pídele a tu contadora que confirme cómo registrar el envío y las comisiones. Diciembre de 2011 solo tiene datos hasta el día 9.

| Cifras de 2010 | Libras |
|---|---:|
| Suma de las hojas | 9.488.595 |
| Reporte de la tienda | 8.406.185 |
| Ventas netas de mercancía | 9.135.828 |

Las hojas incluyen del 1 al 9 de diciembre de 2010 dos veces. Quitamos una copia de esos días, con un valor de unas 377 mil libras. También quitamos 11.812 líneas repetidas dentro de una misma hoja. Revisa dos o tres facturas originales para confirmar ese criterio.

| Diciembre de 2010 | Libras |
|---|---:|
| Suma de las hojas | 1.126.445 |
| Todas las partidas, tras quitar copias y repeticiones | 746.724 |
| Ventas netas de mercancía | 758.091 |

El reporte de la tienda excluye las cancelaciones y las compras sin número de cliente. Esas compras representan el 13,1% de las ventas de mercancía antes de cancelaciones. Las ventas netas de mercancía de todo el archivo suman 18,93 millones de libras.

Queda por confirmar si los precios incluyen IVA y si se pagaron los reembolsos.
:::

::: details English version
**What to do.** Use the monthly net goods sales table for the bank. Ask your accountant how to handle postage and fees. December 2011 has data through the ninth.

| 2010 figures | Pounds |
|---|---:|
| Both sheets added | 9,488,595 |
| Web shop report | 8,406,185 |
| Net goods sales | 9,135,828 |

Both sheets contain 1 to 9 December 2010. We removed one copy of those days, worth about £377,000. We also removed 11,812 repeated lines within the sheets. Check two or three original invoices to confirm that treatment.

| December 2010 | Pounds |
|---|---:|
| Both sheets added | 1,126,445 |
| All lines after removing copies and repeats | 746,724 |
| Net goods sales | 758,091 |

The web report skips cancellations and buyers without a customer number. Those buyers account for 13.1% of goods sales before returns. Net goods sales across the file total £18.93 million.

Confirm whether prices include VAT and whether cancelled orders were refunded.
:::

## What to charge and what to say no to

A fixed quote of USD 600 to 1,000 for 12 to 16 hours is a planning assumption. Include the dictionary and one revision. For the hours estimate, allow two hours each for overlap and classification, then four for the memo and chart.

- Leave the definition of accounting income to the accountant. Give her the bridge so she can apply her rules.
- Deliver a new table and the method. Keep the shop's source files available for checking.
- Quote monthly updates separately or hand over a script Marisol can run.
- Treat a forecast for the bank as a separate project.
