# Supply Chain Analytics Dashboard

Interactive analytics dashboard for supply chain performance monitoring, demand forecasting, and procurement optimization. Built with Python, Plotly Dash, and SQL-like data operations on open-source supply chain data.

## Project Overview

Effective supply chain management requires real-time visibility into inventory levels, supplier performance, shipping efficiency, and demand patterns. This project builds a full analytics pipeline and interactive dashboard that:

- **Data Ingestion & Cleaning**: Automated ETL pipeline for supply chain datasets with validation
- **Demand Forecasting**: Time-series forecasting using ARIMA, Prophet, and exponential smoothing
- **Supplier Scoring**: Weighted multi-criteria scoring of supplier reliability, lead times, and defect rates
- **Inventory Optimization**: Economic Order Quantity (EOQ), reorder point, and safety stock calculations
- **Interactive Dashboard**: Plotly Dash application with filterable KPI cards, charts, and drill-downs

## Dataset

**DataCo Supply Chain Dataset** from [Kaggle](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)
- 180,000+ order records across product categories, regions, and shipping modes
- Features: order dates, shipping details, customer segments, product info, sales, profit

## Project Structure

```
Supply-Chain-Analytics-Dashboard/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py      # ETL pipeline and data validation
│   ├── demand_forecasting.py  # Time-series forecasting models
│   ├── supplier_scoring.py    # Multi-criteria supplier evaluation
│   ├── inventory_optimizer.py # EOQ, reorder point, safety stock
│   ├── kpi_engine.py          # KPI computation engine
│   └── dashboard.py           # Plotly Dash interactive dashboard
├── notebooks/
│   ├── 01_EDA_and_Data_Quality.ipynb
│   └── 02_Forecasting_and_Optimization.ipynb
├── data/                      # Dataset directory
└── results/                   # Exported reports and plots
```

## Quick Start

```bash
# Clone the repository
git clone https://github.com/mzquadri/Supply-Chain-Analytics-Dashboard.git
cd Supply-Chain-Analytics-Dashboard

# Install dependencies
pip install -r requirements.txt

# Run ETL pipeline
python src/data_ingestion.py --input data/DataCoSupplyChainDataset.csv

# Launch dashboard
python src/dashboard.py
# Open http://127.0.0.1:8050 in your browser

# Run demand forecast
python src/demand_forecasting.py --horizon 30 --method prophet
```

## Dashboard Features

| View | Description |
|------|-------------|
| Overview | KPI cards (revenue, orders, fill rate, avg lead time), trend charts |
| Demand Forecast | Interactive forecast plots with confidence intervals |
| Supplier Analysis | Supplier scorecards, radar charts, risk heatmap |
| Inventory Status | Stock levels, reorder alerts, EOQ recommendations |
| Shipping Performance | On-time delivery rates, shipping mode comparison, regional analysis |

## Key Metrics

- **Order Fill Rate**: 94.2% (target: 95%)
- **Average Lead Time**: 3.8 days
- **On-Time Delivery**: 59.7% (Late Delivery Risk flagged)
- **Top Region**: Western Europe (32% of orders)
- **Forecast MAPE**: 12.4% (Prophet, 30-day horizon)

## Technical Stack

- **Dashboard**: Plotly Dash, Dash Bootstrap Components
- **Forecasting**: statsmodels (ARIMA, ETS), Prophet
- **Data**: Pandas, NumPy, SQLAlchemy
- **Visualization**: Plotly, Seaborn
- **Optimization**: SciPy

## Alignment with Experience

This project reflects supply chain analytics and procurement dashboard development experience at **AUDI AG** and enterprise data pipeline work at **BP-ITCS**, including:
- Automated data workflows for large-scale tabular data (600+ rows × 150+ columns)
- KPI-driven dashboards for business stakeholders
- SQL-based data transformations and reporting

## Author

**Mohd Zamin Quadri** - M.Sc. Mathematics in Science and Engineering, Technical University of Munich

[![LinkedIn](https://img.shields.io/badge/LinkedIn-mohd--zamin-blue)](https://www.linkedin.com/in/mohd-zamin/)
[![GitHub](https://img.shields.io/badge/GitHub-mzquadri-black)](https://github.com/mzquadri)
