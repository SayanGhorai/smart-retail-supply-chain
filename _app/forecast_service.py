"""Saved-model inference and retrospective forecast evaluation."""

import json

import joblib
import numpy as np
import pandas as pd

from src.test_model import prepare_features

from .data_service import (
    PROJECT_ROOT,
    test_period_data,
)

from .inventory_service import (
    RISK_ORDER,
    historical_inventory_risk,
    classify_coverage_ratio,
)


MODEL_PATH = (
    PROJECT_ROOT / "model" /
    "retail_demand_model_bundle.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT / "model" / "model_metadata.json"
)

TRAIN_START = pd.Timestamp("2022-01-01")
TRAIN_END = pd.Timestamp("2023-09-30")

RAW_INPUT_COLUMNS = [
    "Date",
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Inventory Level",
    "Price",
    "Discount",
    "Competitor Pricing",
    "Weather Condition",
    "Holiday/Promotion",
    "Seasonality",
]

RAW_NUMERIC_COLUMNS = [
    "Inventory Level",
    "Price",
    "Discount",
    "Competitor Pricing",
    "Holiday/Promotion",
]

FORECAST_SOURCES = {
    "Supplied": "Supplied Demand Forecast",
    "ML": "Selected Linear Regression",
}

REPLENISHMENT_COLUMNS = {
    "Supplied": "Supplied_Recommended_Replenishment",
    "ML": "ML_Recommended_Replenishment_Comparison",
}


def load_metadata():
    return json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )


def load_model_bundle():
    """Load the trusted model artifact from the project repository."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    bundle = joblib.load(MODEL_PATH)

    required = {
        "model",
        "preprocessor",
        "feature_columns",
        "numeric_columns",
        "categorical_columns",
        "target_column",
    }

    if not required.issubset(bundle):
        raise ValueError("Invalid saved model bundle.")

    metadata = load_metadata()

    if bundle["target_column"] != metadata["target"]:
        raise ValueError("Model target mismatch.")

    if len(bundle["feature_columns"]) != metadata["original_feature_count"]:
        raise ValueError("Model input feature count mismatch.")

    transformed_names = list(
        bundle["preprocessor"].get_feature_names_out()
    )

    if len(transformed_names) != metadata["processed_feature_count"]:
        raise ValueError("Processed feature count mismatch.")

    expected_names = pd.read_csv(
        PROJECT_ROOT / "model" / "processed_feature_names.csv"
    )["Processed_Feature"].tolist()

    if transformed_names != expected_names:
        raise ValueError("Saved preprocessing feature names mismatch.")

    return bundle


def validate_inputs(rows, bundle):
    """Validate raw inference inputs before feature engineering."""

    missing = [
        column for column in RAW_INPUT_COLUMNS
        if column not in rows.columns
    ]

    if missing:
        raise ValueError(
            "Missing required input columns: " + ", ".join(missing)
        )

    result = rows[RAW_INPUT_COLUMNS].copy()

    result["Date"] = pd.to_datetime(
        result["Date"], errors="raise"
    )

    for column in RAW_NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(
            result[column], errors="raise"
        )

    if result.isna().any().any():
        raise ValueError("Missing model input values.")

    if not np.isfinite(
        result[RAW_NUMERIC_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite model inputs.")

    if (result["Inventory Level"] < 0).any():
        raise ValueError("Inventory cannot be negative.")

    if (result["Price"] < 0).any():
        raise ValueError("Price cannot be negative.")

    if (result["Competitor Pricing"] <= 0).any():
        raise ValueError("Competitor price must be positive.")

    if not result["Discount"].between(0, 100).all():
        raise ValueError("Discount must be between 0 and 100.")

    if not result["Holiday/Promotion"].isin([0, 1]).all():
        raise ValueError("Promotion must be either 0 or 1.")

    fitted_transformer = next(
        (name, pipeline, columns)
        for name, pipeline, columns
        in bundle["preprocessor"].transformers_
        if name == "categorical"
    )

    _, categorical_pipeline, fitted_columns = fitted_transformer

    encoder = categorical_pipeline.named_steps["onehot"]

    for column, known in zip(
        fitted_columns,
        encoder.categories_,
        strict=True,
    ):
        unknown = result.loc[
            ~result[column].isin(known),
            column
        ].unique()

        if len(unknown):
            raise ValueError(
                f"Unknown model category for {column}: "
                f"{unknown.tolist()}"
            )

    return result


def predict_units(rows, bundle):
    """Return raw Linear Regression predictions."""

    validated = validate_inputs(rows, bundle)

    if validated.empty:
        return pd.Series(
            index=validated.index,
            dtype=float,
            name="Predicted_Units_Sold",
        )

    prepared = prepare_features(validated)

    features = list(bundle["feature_columns"])

    X = prepared[features]

    transformed = bundle["preprocessor"].transform(X)

    predictions = np.asarray(
        bundle["model"].predict(transformed)
    )

    if len(predictions) != len(validated):
        raise ValueError("Prediction count mismatch.")

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite model predictions.")

    return pd.Series(
        predictions,
        index=validated.index,
        name="Predicted_Units_Sold",
    )


def scenario_warnings(rows, source):
    """Identify scenario values outside the observed training support."""

    training = source.loc[
        source["Date"].between(
            TRAIN_START, TRAIN_END
        )
    ]

    if training.empty:
        raise ValueError("Training reference data missing.")

    warnings = []

    dates = pd.to_datetime(
        rows["Date"], errors="raise"
    )

    if not dates.between(TRAIN_START, TRAIN_END).all():
        warnings.append(
            "The selected date is outside the original training period."
        )

    for column in RAW_NUMERIC_COLUMNS:
        minimum = training[column].min()
        maximum = training[column].max()

        numbers = pd.to_numeric(
            rows[column], errors="raise"
        )

        if not numbers.between(minimum, maximum).all():
            warnings.append(
                f"{column} is outside the observed training range "
                f"({minimum} to {maximum})."
            )

    if not rows["Discount"].isin(
        training["Discount"].unique()
    ).all():
        warnings.append(
            "Discount includes a value not observed in training."
        )

    return warnings


def predict_scenario(values, bundle, source):
    """Predict a single educational what-if scenario."""

    rows = pd.DataFrame([values])

    raw = float(predict_units(rows, bundle).iloc[0])

    warnings = scenario_warnings(rows, source)

    if raw < 0:
        warnings.append(
            "Negative regression output was clipped to zero."
        )

    return {
        "raw_prediction": raw,
        "estimated_units": max(raw, 0.0),
        "warnings": warnings,
    }


def forecast_comparison(data, bundle):
    """Rebuild the original retrospective test-period comparison."""

    historical = historical_inventory_risk(data)

    result = test_period_data(historical)

    if len(result) != 9200:
        raise ValueError("Unexpected chronological test record count.")

    result["Predicted_Units_Sold"] = predict_units(
        result, bundle
    )

    result["ML_Forecast"] = (
        result["Predicted_Units_Sold"].clip(lower=0)
    )

    result["Supplied_Forecast"] = (
        result["Demand Forecast"].clip(lower=0)
    )

    result["Product_Safety_Buffer"] = result["Safety_Buffer"]

    result["Residual"] = (
        result["Units Sold"] - result["Predicted_Units_Sold"]
    )

    result["Absolute_Error"] = result["Residual"].abs()
    result["Squared_Error"] = result["Residual"] ** 2

    for source in FORECAST_SOURCES:

        result[f"{source}_Buffered_Demand"] = (
            result[f"{source}_Forecast"] +
            result["Product_Safety_Buffer"]
        )

        ratio = (
            result["Inventory_Position"] /
            result[f"{source}_Buffered_Demand"].replace(0, np.nan)
        )

        result[f"{source}_Coverage_Ratio"] = ratio

        result[f"{source}_Risk_Status"] = (
            classify_coverage_ratio(ratio)
        )

        result[REPLENISHMENT_COLUMNS[source]] = np.ceil(
            np.maximum(
                result[f"{source}_Buffered_Demand"] -
                result["Inventory_Position"],
                0,
            )
        ).astype(int)

    result["Risk_Classification_Agreement"] = (
        result["Supplied_Risk_Status"] ==
        result["ML_Risk_Status"]
    )

    return result


def forecast_accuracy_summary(comparison):
    """Calculate MAE, RMSE, R2 and actual-minus-forecast bias."""

    rows = []

    actual = comparison["Units Sold"]

    for source, label in FORECAST_SOURCES.items():

        errors = actual - comparison[f"{source}_Forecast"]

        denominator = ((actual - actual.mean()) ** 2).sum()

        r2 = (
            1 - (errors ** 2).sum() / denominator
            if len(actual) > 1 and denominator > 0
            else np.nan
        )

        rows.append({
            "Forecast_Source": label,
            "MAE": errors.abs().mean(),
            "RMSE": np.sqrt((errors ** 2).mean()),
            "R2": r2,
            "Mean_Bias_Actual_minus_Forecast": errors.mean(),
        })

    return pd.DataFrame(rows)


def forecast_risk_summary(comparison):
    """Compare inventory-risk counts under common coverage rules."""

    order = list(RISK_ORDER)

    if (
        comparison["Supplied_Risk_Status"].eq("Undefined").any()
        or comparison["ML_Risk_Status"].eq("Undefined").any()
    ):
        order.append("Undefined")

    result = pd.DataFrame({"Risk_Status": order})

    for source in FORECAST_SOURCES:

        counts = (
            comparison[f"{source}_Risk_Status"]
            .value_counts()
            .reindex(order, fill_value=0)
        )

        result[f"{source}_Forecast_Records"] = (
            counts.to_numpy()
        )

        result[f"{source}_Share_%"] = (
            counts.to_numpy() / len(comparison) * 100
            if len(comparison)
            else 0.0
        )

    return result


def replenishment_summary(comparison):
    """Compare hypothetical additional replenishment quantities."""

    return pd.DataFrame([
        {
            "Forecast_Source": label,
            "Replenishment_Records": int(
                (comparison[REPLENISHMENT_COLUMNS[source]] > 0).sum()
            ),
            "Total_Recommended_Units": int(
                comparison[REPLENISHMENT_COLUMNS[source]].sum()
            ),
        }
        for source, label in FORECAST_SOURCES.items()
    ])


def high_demand_diagnostics(comparison, threshold=300):
    """Summarize observed high-demand forecasting limitations."""

    selected = comparison.loc[
        comparison["Units Sold"] >= threshold
    ]

    if selected.empty:
        return {
            "records": 0,
            "actual_mean": None,
            "supplied_mean": None,
            "ml_mean": None,
            "supplied_mae": None,
            "ml_mae": None,
        }

    actual = selected["Units Sold"]

    return {
        "records": len(selected),
        "actual_mean": float(actual.mean()),
        "supplied_mean": float(selected["Supplied_Forecast"].mean()),
        "ml_mean": float(selected["ML_Forecast"].mean()),
        "supplied_mae": float(
            (actual - selected["Supplied_Forecast"]).abs().mean()
        ),
        "ml_mae": float(
            (actual - selected["ML_Forecast"]).abs().mean()
        ),
    }
