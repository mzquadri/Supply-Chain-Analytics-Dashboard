# Supply chain analytics, and the column grain that broke three KPIs

<!-- project-story:start -->
<p align="center"><img src="docs/assets/architecture-animated.svg" alt="Animated architecture diagram of this project" width="100%"></p>

| Problem | Why it mattered | Result |
|---|---|---|
| Five score components look like five opinions. | Two of them read the same underlying signal. | **55%** of the supplier score is one signal counted twice |

[See it animated on mzquadri.de](https://mzquadri.de/work/supply-chain)
<!-- project-story:end -->

A Plotly Dash application over an order book: revenue and margin, delivery
performance, sourcing-group comparison, and the classical inventory formulas.

The interesting part of this repository is not the dashboard. It is that the
dashboard was wrong in three ways that a reader could not have seen, because
every chart rendered correctly and every number looked plausible.

![Pipeline](docs/diagrams/pipeline.svg)

## What was wrong

**The filters did nothing.** The application declared a date range, a market
dropdown and a shipping-mode dropdown, gave them ids, and registered no
callbacks at all. Every figure was built once from the whole order book at
construction time and handed in as a static `figure=`. Moving a filter changed
nothing and produced no error. Two of the four tabs, Supplier Analysis and
Inventory, contained an empty div and rendered nothing.

**Order-level columns were summed over order lines.** The order book has one
row per order item. Columns like the shipping days, the order status and the
profit are one fact about the order, copied onto every line of it. Summing
those over rows counts each order once per line it happens to have.

**A risk flag was reported as an outcome.** `Late_delivery_risk` is a
prediction made before the order shipped. The realised outcome is in the two
day columns, which the ingestion module already computed and nothing used.

Two smaller ones. The cancellation rate divided a count of cancelled *item
rows* by a count of distinct *orders*, two different populations; with large
enough baskets that ratio exceeds 1 and the fill rate derived from it goes
negative. The date filter's end bound was `<= Timestamp(day)`, which resolves
to midnight and silently dropped every order placed during the final day.

![How far off each KPI was](docs/figures/01_kpi_corrections.png)

## The data

**No dataset is included, and none of the numbers in this README describe a
real supply chain.**

The application is built for the [DataCo Smart Supply
Chain](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)
dataset, which needs a Kaggle account and carries customer forenames, surnames
and postcodes. Those columns are dropped on load and never written to a
processed file. The dataset itself is not committed and is ignored by Git.

To make the application runnable and the corrections measurable without that
download, `src/sample_data.py` generates a synthetic order book in the same
column layout. It is a test fixture. Every figure and every number below
describes that fixture, and none of it is evidence about anyone's operation.

| | |
| --- | --- |
| Order lines | 24,155 order lines |
| Orders | 12,000 orders |
| Lines per order | 2.01 lines per order |
| Order-level columns | 23 order-level |
| Item-level columns | 17 item-level |
| Period | 2015-01-01 to 2017-12-30 |

What the fixture reproduces on purpose is the structure the bugs turn on: a
genuine spread of basket sizes from one to five lines, order-level facts
repeated across the lines of an order, cancelled orders that never ship, a
`Late_delivery_risk` flag that predicts lateness well but not perfectly, and
order timestamps during the working day so the date-boundary bug is visible.

## Data model

One row per order item. `Order Id` repeats across the lines of an order;
`Order Item Id` is unique.

`src/grain.py` does not carry a hardcoded list of which column is which. It
reads the grain from the data: a column that never varies inside any order
describes the order. That answer is then correct for whichever file was loaded,
which matters because `Order Profit Per Order` is named as an order-level
column and, in the published DataCo file, is widely reported to behave as a
per-line figure. Rather than guess, the KPI layer detects it and sums at
whichever grain it finds. Both cases are covered by tests.

| Grain | Examples | Aggregates by |
| --- | --- | --- |
| Order | shipping days, scheduled days, order status, delivery status, market, region, shipping mode, customer, both dates | one row per order, then count or average |
| Order item | Sales, Order Item Total, quantity, discount, product, category, department | sum over rows |

An order can span several categories, so an order-level outcome split by an
item-level dimension counts that order once in each. The breakdown tables
report the order count alongside the revenue so this is visible rather than
hidden.

## KPI definitions

Every KPI carries its formula, its denominator and the grain it was computed
at, in the object itself rather than only in this file.

| KPI | Definition | Denominator |
| --- | --- | --- |
| `gross_revenue` | sum of Sales over item rows | none |
| `net_revenue` | sum of Order Item Total over item rows | none |
| `discount_rate` | 1 - net / gross, weighted by value | gross revenue |
| `total_profit` | profit summed at its detected grain | none |
| `profit_margin` | total profit / gross revenue | gross revenue |
| `average_order_value` | gross revenue / distinct orders | orders |
| `lines_per_order` | item rows / distinct orders | orders |
| `shipped_order_rate` | orders not cancelled / distinct orders | orders |
| `cancellation_rate` | cancelled or fraud orders / distinct orders | orders |
| `on_time_rate` | shipped orders whose real days did not exceed scheduled / shipped orders | shipped orders |
| `early_rate` | orders beating the promise / shipped orders | shipped orders |
| `average_lead_time_days` | mean real shipping days over shipped orders | shipped orders |
| `late_risk_flag_rate` | mean of Late_delivery_risk over orders | orders |

**One KPI was removed rather than fixed.** Fill rate is the share of demand met
from stock, and computing it needs units ordered against units shipped. The
schema has no units-shipped column, so the number cannot be produced. What the
old code called a fill rate was one minus a cancellation rate, a different
question, now answered under the name `shipped_order_rate`.

Early delivery is counted as on time and also reported separately, so beating
the promise is not silently conflated with meeting it. Cancelled orders are
excluded from every timing measure, because they have no delivery to judge.

## KPI reconciliation

`src/audit.py` computes each KPI three ways: as this repository used to, as
`src/kpi_engine.py` does now, and again from the order book by plain-pandas
functions that share no code with the KPI engine. The third is the check: two
implementations agreeing is weak evidence when one calls the other.

The build fails if the current and independent columns disagree by more than
1e-6 relative.

| KPI | Previously | Now | Independent | Why it moved |
| --- | --- | --- | --- | --- |
| total profit | 2,765,315.21 | 1,037,872.33 | 1,037,872.33 | order-level column summed over lines |
| profit margin | 0.2828 | 0.1061 | 0.1061 | inherits the profit error |
| cancellation rate | 0.1077 | 0.0771 | 0.0771 | item-row numerator over an order denominator |
| on-time rate | 0.5650 | 0.5769 | 0.5769 | risk flag replaced by the realised outcome |
| shipped order rate | 0.8923 | 0.9229 | 0.9229 | inherits the cancellation fix |
| gross revenue | 9,778,529.64 | 9,778,529.64 | 9,778,529.64 | already correct |
| average order value | 814.88 | 814.88 | 814.88 | already correct |

19 of 19 KPIs are independently recomputed. Profit was **2.66 times** its
correct value.

Not everything moved, and the table says so. Revenue was already summed at the
right grain. Average lead time barely moved on this fixture because lead time
happens not to correlate with basket size here; the weighting error is latent
rather than absent, which is why it is fixed anyway.

## Sourcing

There is no supplier column in this schema. The order book records what was
sold and how it shipped, not who supplied it. Departments are used as a
sourcing proxy and the output is named for what it measures.

![Sourcing ranking](docs/figures/02_sourcing_ranking.png)

The previous version produced a weighted five-dimension score with tier labels
from Critical to Excellent. Three things were wrong with it:

`quality_score` was `1 - on_time_rate` normalised with the direction reversed,
which is `on_time_rate` normalised. It was **arithmetically identical** to
`delivery_reliability`, to the last decimal place, so the scorecard had four
dimensions rather than five and delivery carried 0.55 of the weight instead of
the 0.30 the configuration stated. A test asserts this identity still holds of
the retired formula, so the account above cannot quietly stop being true.

`flexibility` was the order count, min-max normalised. Its correlation with
order volume was 1.000000. The largest group scored 100 by being largest.

Min-max normalisation makes the best group 100 and the worst 0 whatever the
spread between them, so a difference of a few points rendered as the distance
between Critical and Good.

The composite score is gone rather than reweighted. A composite needs a
defensible exchange rate between a day of lateness and a point of margin, and
this repository has no basis for one. Each component is reported on its own
scale with a confidence interval on the delivery rate, groups below 30 shipped
orders are reported but not ranked, and the module states outright whether the
leading group is separated from the next by more than two standard errors.

## Inventory

The EOQ, safety-stock and reorder-point formulas were already correct. Every
input to them was wrong, which is the harder failure to catch: the arithmetic
checks out and the answer is the wrong size.

![Demand over the calendar](docs/figures/03_demand_calendar.png)

Average daily demand was the mean over days a category actually sold something.
A groupby over dates returns only the dates present in the data, so the
zero-demand days were never in the mean. Demand standard deviation was computed
over the same truncated series and so missed the low tail, pushing safety stock
in the opposite direction. Lead-time standard deviation was the standard
deviation of daily *mean* lead times, which averages most of the variation away
before measuring it.

Unit cost was `Product Price`, the selling price. There is no cost column in
this schema, so the cost is now an explicit argument with the other three
assumptions, and the output column is named `assumed_unit_cost`.

Ordering cost, holding rate, service level and cost-to-price ratio are
assumptions, not measurements. Every order quantity moves when they do, and
none of them can be checked against this data.

## Dashboard

```bash
python -m src.sample_data --orders 12000 --output data
python -m src.dashboard --data data/sample_order_book.csv
```

Five tabs on `http://127.0.0.1:8050`: Commercial, Fulfilment, Sourcing,
Inventory and Data. Three filters, each wired to every view through six
callbacks. A filter combination matching no orders renders a panel that says
so, rather than empty axes.

The Data tab shows the grain of every column for the current selection and what
summing an order-level column over item rows would cost. The application
displays its own audit rather than asking to be trusted.

To point it at a real DataCo download:

```bash
python -m src.data_ingestion --input data/DataCoSupplyChainDataset.csv --output data
python -m src.dashboard --data data/processed_order_book.csv
```

## Reproducing

```bash
pip install -r requirements.txt

python -m src.sample_data --orders 12000 --output data   # the fixture
python -m src.audit --input data/sample_order_book.csv   # writes results/kpi_audit.json
python -m src.kpi_engine --input data/sample_order_book.csv
python -m src.supplier_scoring --input data/sample_order_book.csv
python -m src.inventory_optimizer --input data/sample_order_book.csv
python -m src.demand_forecasting --input data/sample_order_book.csv --horizon 60

python scripts/generate_figures.py     # the three figures above
python scripts/run_notebooks.py        # executes both notebooks
python -m unittest discover -s tests
python scripts/check_repository.py     # README against results/kpi_audit.json
```

Every number in this README is read from `results/kpi_audit.json`, and
`scripts/check_repository.py` fails if the two stop agreeing. It also rebuilds
the app and fails if any callback stops taking every filter, which is the
regression that would restore the original defect.

## Tests

107 tests. The fixtures are small enough to check by hand: three orders, seven
lines, one cancellation, so every expected value can be worked out on paper
rather than by reimplementing the KPI in the test.

They cover the grain classification, each KPI formula and its denominator,
filter semantics including combination and commutation, the inclusive date
boundary, weighted against unweighted averages, empty and single-order
selections, duplicate prevention, the EOQ minimum, ABC boundary membership,
the interval width against group size, and the audit's ability to fail.

Three of them exist because of specific defects: that the old cancellation
formula could exceed 1, that the retired quality dimension was identical to the
delivery dimension, and that every dashboard callback takes all three filters.

## Limitations

The order book is synthetic. Every number here describes `src/sample_data.py`.
No statement in this repository is evidence about DataCo, about any operator,
or about supply chains in general.

Departments are not suppliers. Nothing here is a supplier assessment, and the
schema contains no defect, quality or cost data that would support one.

The inventory outputs are textbook formulas under stated assumptions. They are
not recommendations and cannot become one until the ordering cost, holding
rate, service level and unit cost come from an operator.

The forecast comparison is one predeclared chronological holdout on one series.
It is a check that a fitted model beats a naive baseline, not a claim about
which method to deploy.

`Order Profit Per Order` is detected rather than known. On a real DataCo
download the detector reads whichever grain the published column has; this
repository has no access to that file and does not claim to know the answer.

The work is small enough to stay on one core. The order book above is about
31 MB once parsed, applying a filter takes single-digit milliseconds, and
recomputing every headline KPI takes a fraction of a second. There is no
GPU-capable library in the dependency list and no reason to add one: pandas,
Plotly and Dash on a frame this size are not waiting on arithmetic. The row
count is quoted once, in the data section, where `scripts/check_repository.py`
checks it.

## Licence

MIT. See [LICENSE](LICENSE).
