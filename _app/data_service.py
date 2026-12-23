"""Dataset loading, validation, filtering and business analytics."""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "retail_cleaned_data.csv"

HISTORICAL_START = pd.Timestamp("2022-01-01")
HISTORICAL_END = pd.Timestamp("2023-12-31")

TEST_START = pd.Timestamp("2023-10-01")
TEST_END = pd.Timestamp("2023-12-31")

BUSINESS_KEYS = ["Date", "Store ID", "Product ID"]

REQUIRED_COLUMNS = [
    "Date",
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Inventory Level",
    "Units Sold",
    "Units Ordered",
    "Demand Forecast",
    "Price",
    "Discount",
    "Weather Condition",
    "Holiday/Promotion",
    "Competitor Pricing",
    "Seasonality",
]

NUMERIC_COLUMNS = [
    "Inventory Level",
    "Units Sold",
    "Units Ordered",
    "Demand Forecast",
    "Price",
    "Discount",
    "Holiday/Promotion",
    "Competitor Pricing",
]


def load_source(path=DATA_PATH):
    """Load and validate the original cleaned dataset."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)

    if list(data.columns) != REQUIRED_COLUMNS:
        raise ValueError("Unexpected retail dataset schema.")

    data["Date"] = pd.to_datetime(
        data["Date"], errors="raise"
    )

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(
            data[column], errors="raise"
        )

    if data.empty:
        raise ValueError("The dataset is empty.")

    if data.isna().any().any():
        raise ValueError("Missing dataset values detected.")

    if not np.isfinite(
        data[NUMERIC_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite numerical values detected.")

    if data.duplicated(BUSINESS_KEYS).any():
        raise ValueError("Duplicate business keys detected.")

    nonnegative_columns = [
        "Inventory Level",
        "Units Sold",
        "Units Ordered",
        "Price",
    ]

    if (data[nonnegative_columns] < 0).any().any():
        raise ValueError("Negative operational values detected.")

    if not data["Discount"].between(0, 100).all():
        raise ValueError("Invalid discount percentage.")

    if not data["Holiday/Promotion"].isin([0, 1]).all():
        raise ValueError("Invalid promotion indicator.")

    if (data["Competitor Pricing"] <= 0).any():
        raise ValueError("Invalid competitor pricing.")

    return data


def historical_data(data):
    """Return the complete 2022-2023 analysis period."""

    return data.loc[
        data["Date"].between(
            HISTORICAL_START,
            HISTORICAL_END
        )
    ].copy()


def test_period_data(data):
    """Return the original chronological ML test period."""

    return data.loc[
        data["Date"].between(
            TEST_START,
            TEST_END
        )
    ].copy()


def filter_records(
    data,
    start=None,
    end=None,
    stores=None,
    products=None,
    categories=None,
    regions=None
):
    """Apply record-level filters without modifying the source."""

    mask = pd.Series(True, index=data.index)

    if start is not None and end is not None:
        if pd.Timestamp(start) > pd.Timestamp(end):
            raise ValueError("Start date must not exceed end date.")

    if start is not None:
        mask &= data["Date"] >= pd.Timestamp(start)

    if end is not None:
        mask &= data["Date"] <= pd.Timestamp(end)

    filters = {
        "Store ID": stores,
        "Product ID": products,
        "Category": categories,
        "Region": regions,
    }

    for column, selected in filters.items():
        if selected is not None:
            if isinstance(selected, str):
                selected = [selected]

            mask &= data[column].isin(selected)

    return data.loc[mask].copy()


def business_features(data):
    """Reproduce the original business feature engineering."""

    result = data.copy()

    date = result["Date"]

    result["Demand Forecast Clipped"] = (
        result["Demand Forecast"].clip(lower=0)
    )

    result["Year"] = date.dt.year
    result["Month"] = date.dt.month
    result["Month Name"] = date.dt.month_name()
    result["Quarter"] = date.dt.quarter
    result["Day of Week"] = date.dt.day_name()

    result["Week of Year"] = (
        date.dt.isocalendar().week.astype(int)
    )

    result["Is Weekend"] = (
        date.dt.dayofweek >= 5
    ).astype(int)

    result["Gross Sales"] = (
        result["Units Sold"] * result["Price"]
    )

    result["Effective Price"] = (
        result["Price"] *
        (1 - result["Discount"] / 100)
    )

    result["Estimated Net Sales"] = (
        result["Units Sold"] *
        result["Effective Price"]
    )

    result["Competitor Price Gap"] = (
        result["Price"] - result["Competitor Pricing"]
    )

    denominator = result["Units Sold"].replace(0, np.nan)

    result["Inventory to Sales Ratio"] = (
        result["Inventory Level"] / denominator
    )

    result["Available Inventory"] = (
        result["Inventory Level"] + result["Units Ordered"]
    )

    result["Available Inventory to Sales Ratio"] = (
        result["Available Inventory"] / denominator
    )

    return result


def summarize(data):
    """Calculate KPIs for the supplied analysis scope."""

    result = business_features(data)

    records = len(result)

    return {
        "records": records,
        "total_units_sold": int(result["Units Sold"].sum()),
        "total_units_ordered": int(result["Units Ordered"].sum()),
        "gross_sales": float(result["Gross Sales"].sum()),
        "estimated_net_sales": float(result["Estimated Net Sales"].sum()),

        "average_inventory": (
            float(result["Inventory Level"].mean())
            if records else None
        ),

        "average_daily_units": (
            float(
                result.groupby("Date")["Units Sold"].sum().mean()
            )
            if records else None
        ),

        "average_units_sold": (
            float(result["Units Sold"].mean())
            if records else None
        ),

        "average_price": (
            float(result["Price"].mean())
            if records else None
        ),

        "average_discount": (
            float(result["Discount"].mean())
            if records else None
        ),

        "stores": int(result["Store ID"].nunique()),
        "products": int(result["Product ID"].nunique()),
        "categories": int(result["Category"].nunique()),
        "regions": int(result["Region"].nunique()),

        "start_date": (
            result["Date"].min() if records else None
        ),

        "end_date": (
            result["Date"].max() if records else None
        ),
    }
