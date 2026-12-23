"""Chronological forecast validation and decision comparison."""

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from _app.data_service import filter_records

from _app.forecast_service import (
    forecast_comparison,
    forecast_accuracy_summary,
    forecast_risk_summary,
    replenishment_summary,
    high_demand_diagnostics,
)

from _app.prediction_page import cached_model_bundle

from _app.ui_common import (
    style_figure,
    show_chart,
    csv_download,
)


SUPPLIED_COLOR = "#0F766E"
ML_COLOR = "#D97706"
ACTUAL_COLOR = "#123047"


@st.cache_data(show_spinner=False)
def cached_forecast_evaluation(source):
    """Reproduce the original test predictions without retraining."""
    return forecast_comparison(
        source,
        cached_model_bundle(),
    )


def format_metric(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    number = float(value)

    if not math.isfinite(number):
        return "N/A"

    return f"{number:,.{decimals}f}"


def render_evaluation(source, filters, scope):

    st.title("Forecast evaluation")

    st.caption(
        "Chronological holdout validation | "
        "01 October to 31 December 2023"
    )

    st.info(
        "This page compares the dataset-supplied demand forecast "
        "with the original trained Linear Regression model. "
        "Results are retrospective, not live forecast accuracy."
    )

    try:
        with st.spinner("Loading verified forecast comparison..."):
            baseline = cached_forecast_evaluation(source)

        selected = filter_records(
            baseline,
            **filters,
        )

    except Exception as exc:
        st.error(f"Unable to evaluate forecasts: {exc}")
        return

    st.caption(
        f"Original test period: {len(baseline):,} records. "
        f"Selected evaluation records: {len(selected):,}."
    )

    if selected.empty:
        st.info(
            "No records from the original test period match "
            "the selected filters. Select dates between "
            "01 October and 31 December 2023."
        )
        return

    accuracy = forecast_accuracy_summary(selected)

    supplied = accuracy.loc[
        accuracy["Forecast_Source"] == "Supplied Demand Forecast"
    ].iloc[0]

    ml = accuracy.loc[
        accuracy["Forecast_Source"] == "Selected Linear Regression"
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Evaluation records",
        f"{len(selected):,}",
        border=True,
    )

    c2.metric(
        "Supplied forecast MAE",
        format_metric(supplied["MAE"]),
        border=True,
    )

    c3.metric(
        "ML forecast MAE",
        format_metric(ml["MAE"]),
        border=True,
    )

    c4.metric(
        "ML R²",
        format_metric(ml["R2"], 4),
        border=True,
    )

    if ml["MAE"] > supplied["MAE"]:
        st.warning(
            "The supplied forecast has lower MAE than the "
            "Linear Regression model on these selected records."
        )

    accuracy_tab, decision_tab, demand_tab = st.tabs([
        "Forecast accuracy",
        "Inventory decisions",
        "High-demand behaviour",
    ])

    with accuracy_tab:

        st.subheader("Forecast error comparison")

        left, right = st.columns([3, 2])

        with left:

            fig = go.Figure()

            fig.add_bar(
                name="Supplied forecast",
                x=["MAE", "RMSE"],
                y=[
                    supplied["MAE"],
                    supplied["RMSE"],
                ],
                marker_color=SUPPLIED_COLOR,
            )

            fig.add_bar(
                name="Linear Regression",
                x=["MAE", "RMSE"],
                y=[
                    ml["MAE"],
                    ml["RMSE"],
                ],
                marker_color=ML_COLOR,
            )

            fig.update_layout(
                barmode="group",
                yaxis_title="Error in units",
            )

            style_figure(fig, height=330)

            show_chart(
                fig,
                key="evaluation_accuracy_bar",
            )

        with right:

            st.markdown("**Evaluation metrics**")

            st.dataframe(
                accuracy,
                hide_index=True,
                width="stretch",
            )

            csv_download(
                accuracy,
                "forecast_accuracy_filtered.csv",
                "evaluation_accuracy_csv",
            )

            st.caption(
                "Bias is calculated as actual sales minus forecast. "
                "Positive bias indicates average underforecasting."
            )

        st.subheader("Daily actual and forecast sales")

        daily = (
            selected.groupby("Date")[
                [
                    "Units Sold",
                    "Supplied_Forecast",
                    "ML_Forecast",
                ]
            ]
            .sum()
            .reset_index()
            .sort_values("Date")
        )

        fig = go.Figure()

        for column, label, color in [
            ("Units Sold", "Actual sales", ACTUAL_COLOR),
            (
                "Supplied_Forecast",
                "Supplied forecast",
                SUPPLIED_COLOR,
            ),
            (
                "ML_Forecast",
                "Linear Regression",
                ML_COLOR,
            ),
        ]:
            fig.add_scatter(
                x=daily["Date"],
                y=daily[column],
                name=label,
                mode="lines",
                line={
                    "color": color,
                    "width": 2,
                },
            )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Total daily units",
        )

        style_figure(fig, height=360)

        show_chart(
            fig,
            key="evaluation_daily_comparison",
        )

        st.subheader("Actual versus ML predicted units")

        actual = selected["Units Sold"]
        predicted = selected["Predicted_Units_Sold"]

        lower = min(
            float(actual.min()),
            float(predicted.min()),
        )

        upper = max(
            float(actual.max()),
            float(predicted.max()),
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scattergl(
                x=actual,
                y=predicted,
                mode="markers",
                name="Original test predictions",
                marker={
                    "size": 5,
                    "opacity": 0.35,
                    "color": SUPPLIED_COLOR,
                },
            )
        )

        fig.add_scatter(
            x=[lower, upper],
            y=[lower, upper],
            mode="lines",
            name="Perfect prediction",
            line={
                "color": ACTUAL_COLOR,
                "dash": "dash",
            },
        )

        fig.update_layout(
            xaxis_title="Actual units sold",
            yaxis_title="ML predicted units sold",
        )

        style_figure(fig, height=410)

        show_chart(
            fig,
            key="evaluation_actual_vs_predicted",
        )

        st.caption(
            "Each point represents one selected test record. "
            "The diagonal indicates perfect predictions."
        )

    with decision_tab:

        st.subheader("Inventory risk comparison")

        risk = forecast_risk_summary(selected)

        excess = risk.loc[
            risk["Risk_Status"] == "Excess Inventory"
        ]

        supplied_excess = (
            int(excess["Supplied_Forecast_Records"].sum())
            if not excess.empty else 0
        )

        ml_excess = (
            int(excess["ML_Forecast_Records"].sum())
            if not excess.empty else 0
        )

        left, right = st.columns(2)

        left.metric(
            "Supplied excess inventory records",
            f"{supplied_excess:,}",
            border=True,
        )

        right.metric(
            "ML excess inventory records",
            f"{ml_excess:,}",
            border=True,
        )

        fig = go.Figure()

        fig.add_bar(
            name="Supplied forecast",
            x=risk["Risk_Status"],
            y=risk["Supplied_Forecast_Records"],
            marker_color=SUPPLIED_COLOR,
        )

        fig.add_bar(
            name="Linear Regression",
            x=risk["Risk_Status"],
            y=risk["ML_Forecast_Records"],
            marker_color=ML_COLOR,
        )

        fig.update_layout(
            barmode="group",
            yaxis_title="Records",
        )

        style_figure(fig, height=370)

        show_chart(
            fig,
            key="evaluation_inventory_risk",
        )

        st.dataframe(
            risk,
            hide_index=True,
            width="stretch",
        )

        csv_download(
            risk,
            "forecast_inventory_comparison_filtered.csv",
            "evaluation_inventory_csv",
        )

        st.subheader("Replenishment comparison")

        replenishment = replenishment_summary(selected)

        st.dataframe(
            replenishment,
            hide_index=True,
            width="stretch",
        )

        csv_download(
            replenishment,
            "forecast_replenishment_filtered.csv",
            "evaluation_replenishment_csv",
        )

        st.warning(
            "A low forecast can produce an apparently high "
            "inventory coverage ratio. Excess inventory "
            "classification does not prove improved inventory "
            "management or reduced business costs."
        )

        with st.expander("Decision methodology"):

            st.markdown(
                """
Both forecast sources are evaluated using the same
inventory coverage rules.

**Coverage ratio** = available inventory /
(forecast demand + product safety buffer)

| Coverage | Classification |
|---|---|
| Below 1 | Shortage risk |
| 1 to below 1.25 | Tight coverage |
| 1.25 through 2 | Adequate |
| Above 2 | Excess inventory |

The forecast comparison rules differ from the historical
inventory-gap classification used on the inventory
intelligence page.

Safety buffers were calculated from the complete historical
dataset, which includes the test period. Therefore,
this decision comparison is retrospective rather than
an independent prospective inventory-policy validation.
"""
            )

    with demand_tab:

        st.subheader("High-demand performance")

        st.caption(
            "High-demand records are defined here as actual "
            "units sold greater than or equal to 300."
        )

        diagnostic = high_demand_diagnostics(
            selected,
            threshold=300,
        )

        st.metric(
            "High-demand records",
            f"{diagnostic['records']:,}",
            border=True,
        )

        if diagnostic["records"] == 0:
            st.info(
                "No high-demand records match the selected filters."
            )

        else:

            means = pd.DataFrame({
                "Source": [
                    "Actual sales",
                    "Supplied forecast",
                    "Linear Regression",
                ],
                "Mean units": [
                    diagnostic["actual_mean"],
                    diagnostic["supplied_mean"],
                    diagnostic["ml_mean"],
                ],
            })

            fig = go.Figure()

            fig.add_bar(
                x=means["Source"],
                y=means["Mean units"],
                marker_color=[
                    ACTUAL_COLOR,
                    SUPPLIED_COLOR,
                    ML_COLOR,
                ],
            )

            fig.update_layout(
                yaxis_title="Mean units",
            )

            style_figure(fig, height=350)

            show_chart(
                fig,
                key="evaluation_high_demand_means",
            )

            left, right = st.columns(2)

            left.metric(
                "High-demand supplied MAE",
                format_metric(diagnostic["supplied_mae"]),
                border=True,
            )

            right.metric(
                "High-demand ML MAE",
                format_metric(diagnostic["ml_mae"]),
                border=True,
            )

            if diagnostic["ml_mean"] < diagnostic["actual_mean"]:
                st.warning(
                    "The ML model underestimates mean actual sales "
                    "within this selected high-demand group."
                )

            diagnostic_table = pd.DataFrame(
                [diagnostic]
            )

            csv_download(
                diagnostic_table,
                "high_demand_diagnostics_filtered.csv",
                "evaluation_high_demand_csv",
            )

        st.caption(
            "This analysis is conditioned on actual observed sales "
            "and is a retrospective diagnostic, not a mechanism "
            "for identifying future high-demand events."
        )

    with st.expander("Evaluation scope and limitations"):

        st.markdown(
            """
- Only the original chronological holdout is evaluated.
- Historical filters restrict the displayed test records.
- No model training or parameter changes occur.
- The supplied forecast's generation methodology is undocumented.
- Supplied negative forecasts are clipped as in the original
  analytical comparison.
- Units sold are observed sales, not necessarily unconstrained demand.
- No live business improvements, realized cost savings or
  prospective replenishment outcomes have been measured.
- R² is not a percentage accuracy metric and may be undefined
  for very small selections.
"""
        )
