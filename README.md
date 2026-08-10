# Supply Chain Analytics Dashboard

A supply chain produces thousands of orders a day, and buried in that noise are the questions a manager actually cares about: what will demand look like next month, which suppliers are dependable, and how much stock should the warehouse really hold. This project answers those questions in one place. It cleans order data, calculates operational KPIs, compares demand-forecasting baselines, and illustrates the classical inventory calculations that keep shelves full without over-ordering, all inside a single Plotly Dash dashboard.

## Scope

This repository versions source code and notebooks only. It does **not** include the DataCo dataset, a processed dataset, dashboard screenshots, trained forecast artifacts, or verified business metrics. The project therefore makes no claims about a particular fill rate, on-time-delivery rate, region, or forecast accuracy.

The DataCo source does not provide actual supplier identifiers or product-defect measurements. Supplier analysis groups departments or categories as an explicit proxy, and its quality-like score is derived from late delivery. It must not be used as a supplier-quality assessment. EOQ, safety-stock, and reorder-point values are illustrative outputs whose assumptions must be validated for a real operation.

## Pipeline

![Supply chain analytics pipeline](docs/diagrams/pipeline.svg)

## Data access

Download the DataCo Smart Supply Chain dataset from [Kaggle](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis), accept its terms, and do not commit data containing personal or commercially sensitive fields. The expected CSV is deliberately ignored by Git.

## Setup and run

```bash
git clone https://github.com/mzquadri/Supply-Chain-Analytics-Dashboard.git
cd Supply-Chain-Analytics-Dashboard
python -m venv .venv
.venv\Scripts\activate  # On macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.data_ingestion --input data/DataCoSupplyChainDataset.csv --output data
python -m src.demand_forecasting --input data/daily_sales.csv --method all --output results
python -m src.dashboard --data data/processed_supply_chain.csv
```

The dashboard listens on `http://127.0.0.1:8050` by default. Prophet is optional in practice: the comparison runner records a warning and continues with the available methods if it cannot be installed or fitted.

## Reproducibility and interpretation

Use a chronological holdout and compare forecasts to the included naive baselines. Record the dataset version, date range, product aggregation, horizon, forecast parameters, and all assumptions before reporting results. Never treat dashboard examples as production recommendations without data governance, validation, monitoring, and domain review.

## Verification

```bash
python scripts/check_repository.py
python -m unittest discover -s tests -v
```

## License

Released under the [MIT License](LICENSE).
