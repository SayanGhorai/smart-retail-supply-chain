"""Interactive single-record prediction interface."""

from datetime import date

import pandas as pd
import streamlit as st

from _app.forecast_service import (
    TRAIN_START,
    TRAIN_END,
    RAW_INPUT_COLUMNS,
    load_model_bundle,
    predict_scenario,
)


@st.cache_resource(show_spinner=False)
def cached_model_bundle():
    """Reuse the fitted model without retraining."""
    return load_model_bundle()


def training_reference(source):
    training = source.loc[
        source["Date"].between(TRAIN_START, TRAIN_END)
    ].copy()

    if training.empty:
        raise ValueError("Original training reference unavailable.")

    return training


def default_inputs(source):
    training = training_reference(source)

    reference = training.sort_values(
        ["Date", "Store ID", "Product ID"]
    ).iloc[0]

    return {
        column: reference[column]
        for column in RAW_INPUT_COLUMNS
    }


def category_input(
    training,
    reference,
    column,
    label,
    key,
):
    options = sorted(
        training[column].dropna().astype(str).unique().tolist()
    )

    value = str(reference[column])

    return st.selectbox(
        label,
        options=options,
        index=options.index(value),
        key=key,
    )


def render_prediction(source):

    st.title("Demand prediction")

    st.caption(
        "Single-record scenario estimation using "
        "the original trained Linear Regression model."
    )

    st.info(
        "Estimate units sold for a hypothetical store, product "
        "and date. This educational model uses historical "
        "synthetic retail data, not live retail transactions."
    )

    training = training_reference(source)
    reference = default_inputs(source)

    st.subheader("Configure your scenario")

    st.caption(
        "Initial inputs come from an actual training record. "
        "Historical dashboard filters do not apply here."
    )

    with st.form(
        "demand_scenario",
        clear_on_submit=False,
    ):
        st.markdown("**Store and product context**")

        c1, c2, c3 = st.columns(3)

        with c1:
            scenario_date = st.date_input(
                "Scenario date",
                value=pd.Timestamp(reference["Date"]).date(),
                min_value=date(2000, 1, 1),
                max_value=date(2100, 12, 31),
                key="scenario_date",
            )

            store = category_input(
                training,
                reference,
                "Store ID",
                "Store",
                "scenario_store",
            )

        with c2:
            product = category_input(
                training,
                reference,
                "Product ID",
                "Product",
                "scenario_product",
            )

            category = category_input(
                training,
                reference,
                "Category",
                "Category",
                "scenario_category",
            )

        with c3:
            region = category_input(
                training,
                reference,
                "Region",
                "Region",
                "scenario_region",
            )

            inventory = st.number_input(
                "Inventory level",
                min_value=0,
                value=int(reference["Inventory Level"]),
                step=1,
                key="scenario_inventory",
            )

        st.divider()
        st.markdown("**Pricing and promotion**")

        c1, c2, c3 = st.columns(3)

        with c1:
            price = st.number_input(
                "Product price",
                min_value=0.0,
                value=float(reference["Price"]),
                step=0.01,
                format="%.2f",
                key="scenario_price",
            )

        with c2:
            discount = st.number_input(
                "Discount (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(reference["Discount"]),
                step=1.0,
                format="%.2f",
                key="scenario_discount",
            )

        with c3:
            competitor = st.number_input(
                "Competitor price",
                min_value=0.01,
                value=float(reference["Competitor Pricing"]),
                step=0.01,
                format="%.2f",
                key="scenario_competitor",
            )

        st.divider()
        st.markdown("**Demand context**")

        c1, c2, c3 = st.columns(3)

        with c1:
            weather = category_input(
                training,
                reference,
                "Weather Condition",
                "Weather condition",
                "scenario_weather",
            )

        with c2:
            season = category_input(
                training,
                reference,
                "Seasonality",
                "Seasonality",
                "scenario_season",
            )

        with c3:
            promotion = st.selectbox(
                "Holiday / promotion",
                options=[0, 1],
                index=int(reference["Holiday/Promotion"]),
                format_func=lambda value: "Yes" if value else "No",
                key="scenario_promotion",
            )

        submitted = st.form_submit_button(
            "Estimate units sold",
            type="primary",
        )

    if submitted:

        values = {
            "Date": pd.Timestamp(scenario_date),
            "Store ID": store,
            "Product ID": product,
            "Category": category,
            "Region": region,
            "Inventory Level": inventory,
            "Price": price,
            "Discount": discount,
            "Competitor Pricing": competitor,
            "Weather Condition": weather,
            "Holiday/Promotion": promotion,
            "Seasonality": season,
        }

        try:
            with st.spinner("Generating model prediction..."):
                result = predict_scenario(
                    values,
                    cached_model_bundle(),
                    source,
                )

        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")
            return

        st.subheader("Prediction result")

        with st.container(border=True):
            left, right = st.columns([2, 1])

            with left:
                st.metric(
                    "Estimated units sold",
                    f"{result['estimated_units']:,.2f}",
                    help=(
                        "Non-negative estimate from the original "
                        "Linear Regression model."
                    ),
                )

            with right:
                st.caption("Prediction context")
                st.write(f"{store} | {product}")
                st.write(scenario_date.strftime("%d %b %Y"))

            st.caption(
                "Fractional estimates are continuous regression "
                "outputs rather than exact transaction quantities."
            )

            if result["raw_prediction"] < 0:
                st.caption(
                    f"Raw regression output: "
                    f"{result['raw_prediction']:.2f} units."
                )

        if result["warnings"]:
            st.subheader("Scenario reliability warnings")

            for warning in result["warnings"]:
                st.warning(str(warning))

        st.caption(
            "This estimate is not a guaranteed sales quantity, "
            "causal pricing effect or purchase order recommendation."
        )

    else:
        st.caption(
            "Select Estimate units sold to generate a prediction."
        )

    with st.expander("Model details and limitations"):

        st.markdown(
            """
- **Algorithm:** Linear Regression
- **Target:** Units Sold
- **Raw scenario inputs:** 12
- **Engineered model features:** 21
- **Processed features:** 57
- **Training period:** 01 January 2022 to 30 September 2023
- **Training records:** 63,800
- **Test period:** 01 October to 31 December 2023
- **Test records:** 9,200

The application uses the original fitted preprocessing
pipeline and saved model bundle. Actual sales and the
dataset-supplied demand forecast are not required as inputs.

The original chronological evaluation showed that the
dataset-supplied forecast outperformed the selected ML model,
particularly on high-demand records.

Predictions outside the observed training distribution may
be unreliable. No prediction intervals, live retail feed or
prospective operational validation are available.
"""
        )
