# Smart Retail Supply Chain Analytics - Streamlit Application

**Author:** Sayan Ghorai

## Project overview

This application extends the completed Smart Retail Supply Chain
Analytics internship project into an interactive educational portfolio
demonstration.

It reuses the original cleaned retail dataset, fitted preprocessing
pipeline, trained Linear Regression model and verified analytical
methodology without retraining the model.

The original completed internship project is preserved in the repository
and its Git history. The main branch now includes the verified interactive
Streamlit application as a post-internship portfolio extension.

## Application features

1. Executive overview
2. Retail and pricing analytics
3. Inventory intelligence
4. ABC-XYZ product segmentation
5. Interactive demand prediction
6. Forecast evaluation and inventory decision comparison

Analysis supports date, store, product, category and region filters.
The prediction page accepts independently configured scenarios.
Analytical summary tables support CSV export.

## Dataset and attribution

- Dataset: Retail Store Inventory Forecasting Dataset
- Publisher: anirudhchauhan on Kaggle
- Type: Synthetic retail data
- License: CC0 1.0 Universal (Public Domain)
- License verified: 23 December 2026
- Source records: 73,100
- Complete historical records: 73,000
- Historical period: January 2022 through December 2023
- Stores: 5
- Products: 20
- Categories: 5

Dataset source:
https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset

CC0 reference:
https://creativecommons.org/publicdomain/zero/1.0/

The dataset license does not automatically apply to unrelated
project code or third-party software.

## Application architecture

    _app/
      app.py
      ui_common.py
      data_service.py
      inventory_service.py
      forecast_service.py
      dashboard_page.py
      retail_page.py
      inventory_page.py
      segmentation_page.py
      prediction_page.py
      evaluation_page.py
      requirements.txt
      test_*.py

    .streamlit/
      config.toml

Original resources used by the application include:

- data/retail_cleaned_data.csv
- model/retail_demand_model_bundle.joblib
- Original verified model and analytical metadata

The application reconstructs its analytical results without
requiring the three large, locally ignored output CSV files.

## Technologies

Python 3.12, Streamlit, Plotly, Pandas, NumPy,
Matplotlib, scikit-learn, Joblib and Jinja2.

Exact dependency versions are defined in _app/requirements.txt.

## Run locally

From the repository root, with Python 3.12 installed:

    python -m venv .venv-streamlit

Activate the environment on Windows:

    .venv-streamlit\Scripts\Activate.ps1

Install the application dependencies:

    python -m pip install -r _app/requirements.txt

Start the application:

    python -m streamlit run _app/app.py

Run the automated regression tests:

    python -m unittest discover -s _app -p "test_*.py" -v

## Streamlit Community Cloud configuration

- Repository: SayanGhorai/smart-retail-supply-chain
- Branch: main
- Main file path: _app/app.py
- Python version: 3.12
- Dependencies: _app/requirements.txt
- Theme: .streamlit/config.toml

No API credentials or external paid services are required.

## Verified historical analytical results

| Metric | Value |
|---|---:|
| Historical records | 73,000 |
| Units sold | 9,962,338 |
| Estimated net sales | 494,343,232.173 |
| Average inventory | 274.48 |
| Shortage risk records | 4 |
| Tight coverage records | 37 |
| Adequate records | 22,287 |
| Excess inventory records | 50,672 |
| Additional recommended units | 8 |
| ABC-XYZ classified products | 20 |

Monetary values use unspecified dataset price units.

## Model and evaluation

The original Linear Regression model predicts Units Sold.

- Raw scenario inputs: 12
- Engineered model inputs: 21
- Processed model features: 57
- Training records: 63,800
- Chronological test records: 9,200
- Test period: October through December 2023

| Forecast source | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Dataset-supplied forecast | 8.3466 | 10.0348 | 0.9914 |
| Original Linear Regression | 68.9461 | 87.9228 | 0.3390 |

The dataset-supplied forecast substantially outperforms the
independently trained model on the recorded retrospective comparison.
Its generation methodology is not fully documented.

## Validation evidence

Final local verification completed on 23 December 2026:

- 59 automated regression tests passed.
- All 35 original project files preserved by SHA-256 comparison.
- All 23 application and configuration files verified before
  creation of this application documentation.
- Isolated deployment snapshot passed using existing dependencies.
- Streamlit server and HTTP health checks passed.
- The default interactive prediction reproduced 118.78 units.
- Manual store filtering reproduced the original S001 results.

The original model was not retrained.

## Live cloud deployment

Deployment completed on 23 December 2026.

**Public application:** [Smart Retail Supply Chain Analytics](https://smart-retail-supply-chain.streamlit.app/)

The application was independently opened in a separate browser
without requiring sign-in. All six application pages loaded
successfully on Streamlit Community Cloud.

Hosted verification included:

- Executive overview: 73,000 complete historical records.
- Units sold: 9.96 million.
- Estimated net sales: 494.34 million dataset price units.
- Average inventory: 274.48.
- Inventory intelligence: 4 shortage risk records,
  50,672 excess inventory records and 8 additional units.
- ABC-XYZ segmentation: 20 products.
- Default interactive model prediction: 118.78 units.
- Forecast evaluation: 9,200 records, ML MAE 68.95
  and ML R2 approximately 0.3390.

The 59 automated regression tests were executed locally
in the isolated deployment snapshot. Cloud verification
was an interactive browser smoke test, not a separate
cloud execution of the complete automated test suite.

Hosting uses Streamlit Community Cloud and the main GitHub
branch. The application is an educational demonstration
using historical synthetic data, not a live retail system.

## Limitations

- The dataset is synthetic and is not a live retail database.
- Units Sold is not necessarily unconstrained customer demand.
- Inventory recommendations are analytical rules, not automated orders.
- Historical safety buffers use retrospective historical data.
- Model performance does not establish future forecasting reliability.
- Predictions outside observed training conditions require caution.
- Observed pricing relationships do not establish causal effects.
- No actual business cost savings or production service-level
  improvements have been demonstrated.

This is an educational portfolio project, not a production
inventory management or procurement system.

## Original project

https://github.com/SayanGhorai/smart-retail-supply-chain
