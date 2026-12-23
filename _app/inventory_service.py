"""Verified ABC-XYZ and historical inventory decision-support logic."""

import numpy as np
import pandas as pd

from .data_service import (
    historical_data,
    business_features,
)


RISK_ORDER = [
    "Shortage Risk",
    "Tight Coverage",
    "Adequate",
    "Excess Inventory",
]

SEGMENT_ORDER = [
    "AX", "AY", "AZ",
    "BX", "BY", "BZ",
    "CX", "CY", "CZ",
]

VALUE_PROFILES = {
    "A": "High Value",
    "B": "Medium Value",
    "C": "Lower Value",
}

VARIABILITY_PROFILES = {
    "X": "Stable Demand",
    "Y": "Moderate Variability",
    "Z": "High Variability",
}

STRATEGIES = {
    "AX": "Tight control; frequent review; lean safety stock",
    "AY": "Frequent review; moderate safety stock",
    "AZ": "Very close monitoring; higher safety buffer",
    "BX": "Periodic review; efficient replenishment",
    "BY": "Standard review; moderate buffer",
    "BZ": "Monitor variability; maintain additional buffer",
    "CX": "Simple replenishment; low management effort",
    "CY": "Periodic review; flexible replenishment",
    "CZ": "Conservative stocking; avoid excess inventory",
}


def complete_history(data):
    """Protect the original fixed historical analysis baseline."""

    history = historical_data(data)

    if (
        len(history) != 73000
        or history["Date"].nunique() != 730
        or history["Product ID"].nunique() != 20
    ):
        raise ValueError(
            "Full original historical baseline is required. "
            "Apply dashboard filters after computing the analysis."
        )

    return history


def abc_xyz_segmentation(data):
    """Reproduce the original global product segmentation."""

    history = business_features(
        complete_history(data)
    )

    abc = history.groupby(
        "Product ID", as_index=False
    ).agg(
        Total_Units_Sold=("Units Sold", "sum"),
        Estimated_Net_Sales=("Estimated Net Sales", "sum"),
        Average_Inventory=("Inventory Level", "mean"),
    )

    abc = abc.sort_values(
        "Estimated_Net_Sales", ascending=False
    ).reset_index(drop=True)

    total_value = abc["Estimated_Net_Sales"].sum()

    if total_value <= 0:
        raise ValueError("Product value contribution is undefined.")

    abc["Value_Share_%"] = (
        abc["Estimated_Net_Sales"] / total_value * 100
    )

    abc["Cumulative_Value_Share_%"] = (
        abc["Value_Share_%"].cumsum()
    )

    abc["ABC_Class"] = np.select(
        [
            abc["Cumulative_Value_Share_%"] <= 80,
            abc["Cumulative_Value_Share_%"] <= 95,
        ],
        ["A", "B"],
        default="C",
    )

    history["Year_Month"] = (
        history["Date"].dt.to_period("M")
    )

    monthly = history.groupby(
        ["Product ID", "Year_Month"],
        as_index=False
    )["Units Sold"].sum()

    coverage = monthly.groupby(
        "Product ID"
    )["Year_Month"].nunique()

    if not coverage.eq(24).all():
        raise ValueError(
            "XYZ analysis requires 24 complete months per product."
        )

    xyz = monthly.groupby(
        "Product ID", as_index=False
    ).agg(
        Mean_Monthly_Demand=("Units Sold", "mean"),
        Std_Monthly_Demand=("Units Sold", "std"),
    )

    if (xyz["Mean_Monthly_Demand"] <= 0).any():
        raise ValueError("Demand variability is undefined.")

    xyz["CV"] = (
        xyz["Std_Monthly_Demand"] /
        xyz["Mean_Monthly_Demand"]
    )

    xyz["CV_%"] = xyz["CV"] * 100

    x_threshold = xyz["CV"].quantile(1 / 3)
    y_threshold = xyz["CV"].quantile(2 / 3)

    xyz["XYZ_Class"] = np.select(
        [
            xyz["CV"] <= x_threshold,
            xyz["CV"] <= y_threshold,
        ],
        ["X", "Y"],
        default="Z",
    )

    result = abc.merge(
        xyz.drop(columns=["CV"]),
        on="Product ID",
        validate="one_to_one",
    )

    result["ABC_XYZ_Segment"] = (
        result["ABC_Class"] + result["XYZ_Class"]
    )

    result["Management_Profile"] = (
        result["ABC_Class"].map(VALUE_PROFILES)
        + " - "
        + result["XYZ_Class"].map(VARIABILITY_PROFILES)
    )

    result["Suggested_Strategy"] = (
        result["ABC_XYZ_Segment"].map(STRATEGIES)
    )

    return result.sort_values(
        ["ABC_Class", "XYZ_Class", "Estimated_Net_Sales"],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def segment_matrix(segments):
    """Return the complete 3 x 3 classification matrix."""

    return pd.crosstab(
        segments["ABC_Class"],
        segments["XYZ_Class"]
    ).reindex(
        index=["A", "B", "C"],
        columns=["X", "Y", "Z"],
        fill_value=0,
    )


def safety_buffers(data):
    """Calculate retrospective 90th percentile shortfall buffers."""

    history = complete_history(data)

    clipped = history["Demand Forecast"].clip(lower=0)

    history["Underforecast_Units"] = np.maximum(
        history["Units Sold"] - clipped,
        0,
    )

    global_buffer = int(np.ceil(
        history["Underforecast_Units"].quantile(0.90)
    ))

    product_buffers = np.ceil(
        history.groupby("Product ID")[
            "Underforecast_Units"
        ].quantile(0.90)
    ).astype(int)

    return product_buffers, global_buffer


def classify_historical_gap(gap, buffer, required):
    """Original notebook historical inventory-gap classification."""

    return pd.Series(
        np.select(
            [
                gap < 0,
                (gap >= 0) & (gap <= buffer),
                gap > required,
            ],
            [
                "Shortage Risk",
                "Tight Coverage",
                "Excess Inventory",
            ],
            default="Adequate",
        ),
        index=gap.index,
        name="Inventory_Risk_Status",
    )


def classify_coverage_ratio(ratio):
    """Original common rules for comparing forecast sources."""

    return pd.Series(
        np.select(
            [
                ratio.isna(),
                ratio < 1,
                ratio < 1.25,
                ratio <= 2,
            ],
            [
                "Undefined",
                "Shortage Risk",
                "Tight Coverage",
                "Adequate",
            ],
            default="Excess Inventory",
        ),
        index=ratio.index,
    )


def historical_inventory_risk(data):
    """Rebuild historical risk records using only tracked source data."""

    result = business_features(
        complete_history(data)
    )

    buffers, global_buffer = safety_buffers(data)

    result["Clipped_Forecast"] = (
        result["Demand Forecast Clipped"]
    )

    result["Safety_Buffer"] = (
        result["Product ID"]
        .map(buffers)
        .fillna(global_buffer)
        .astype(int)
    )

    result["Inventory_Position"] = (
        result["Inventory Level"] +
        result["Units Ordered"]
    )

    result["Risk_Adjusted_Demand"] = (
        result["Clipped_Forecast"] +
        result["Safety_Buffer"]
    )

    result["Inventory_Gap"] = (
        result["Inventory_Position"] -
        result["Risk_Adjusted_Demand"]
    )

    result["Recommended_Replenishment"] = np.ceil(
        np.maximum(
            -result["Inventory_Gap"],
            0,
        )
    ).astype(int)

    result["Inventory_Risk_Status"] = classify_historical_gap(
        result["Inventory_Gap"],
        result["Safety_Buffer"],
        result["Risk_Adjusted_Demand"],
    )

    return result


def risk_summary(risk):
    """Summarize historical risk for any selected record subset."""

    result = risk.groupby(
        "Inventory_Risk_Status"
    ).agg(
        Records=("Product ID", "size"),
        Average_Inventory=("Inventory Level", "mean"),
        Average_Units_Ordered=("Units Ordered", "mean"),
        Average_Forecast=("Clipped_Forecast", "mean"),
        Average_Inventory_Position=("Inventory_Position", "mean"),
        Total_Recommended_Replenishment=(
            "Recommended_Replenishment", "sum"
        ),
    ).reindex(RISK_ORDER)

    count_columns = [
        "Records",
        "Total_Recommended_Replenishment",
    ]

    for column in count_columns:
        result[column] = result[column].fillna(0).astype(int)

    result["Record_Share_%"] = (
        result["Records"] / len(risk) * 100
        if len(risk) else 0.0
    )

    return result.reset_index()


def product_risk_summary(risk, segments):
    """Product-level risk indicators with fixed ABC-XYZ labels."""

    result = risk.groupby(
        "Product ID", as_index=False
    ).agg(
        Records=("Product ID", "size"),
        Shortage_Risk_Records=(
            "Inventory_Risk_Status",
            lambda x: (x == "Shortage Risk").sum(),
        ),
        Tight_Coverage_Records=(
            "Inventory_Risk_Status",
            lambda x: (x == "Tight Coverage").sum(),
        ),
        Excess_Inventory_Records=(
            "Inventory_Risk_Status",
            lambda x: (x == "Excess Inventory").sum(),
        ),
        Total_Recommended_Replenishment=(
            "Recommended_Replenishment", "sum"
        ),
        Average_Inventory_Gap=("Inventory_Gap", "mean"),
    )

    result["Shortage_Risk_Rate_%"] = (
        result["Shortage_Risk_Records"] /
        result["Records"] * 100
    )

    result["Excess_Rate_%"] = (
        result["Excess_Inventory_Records"] /
        result["Records"] * 100
    )

    return result.merge(
        segments[["Product ID", "ABC_XYZ_Segment"]],
        on="Product ID",
        how="left",
        validate="many_to_one",
    )
