"""Interactive retail, pricing and contextual demand analytics."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .data_service import business_features

from .ui_common import (
    TEAL,
    NAVY,
    BLUE,
    style_figure,
    show_chart,
    csv_download,
)


def group_summary(data, column):
    """Comparable aggregate and per-record business indicators."""

    return data.groupby(
        column, as_index=False
    ).agg(
        Records=("Units Sold", "size"),
        Average_Units_Sold=("Units Sold", "mean"),
        Total_Units_Sold=("Units Sold", "sum"),
        Average_Price=("Price", "mean"),
        Average_Effective_Price=("Effective Price", "mean"),
        Average_Competitor_Price=("Competitor Pricing", "mean"),
        Estimated_Net_Sales=("Estimated Net Sales", "sum"),
    )


def normalized_monthly(data):
    """Original observed-day normalization with month coverage."""

    result = data.assign(
        Month_Period=(
            data["Date"]
            .dt.to_period("M")
            .dt.to_timestamp()
        )
    ).groupby(
        "Month_Period",
        as_index=False,
    ).agg(
        Total_Units_Sold=("Units Sold", "sum"),
        Days_Observed=("Date", "nunique"),
        Estimated_Net_Sales=("Estimated Net Sales", "sum"),
    )

    result["Calendar_Days"] = (
        result["Month_Period"].dt.days_in_month
    )

    result["Complete_Month"] = (
        result["Days_Observed"] ==
        result["Calendar_Days"]
    )

    result["Average_Daily_Demand"] = (
        result["Total_Units_Sold"] /
        result["Days_Observed"]
    )

    return result


def price_positions(data):
    """Reproduce the original competitor pricing categories."""

    result = data.copy()

    result["Price Position"] = np.select(
        [
            result["Price"] < result["Competitor Pricing"],
            result["Price"] > result["Competitor Pricing"],
        ],
        [
            "Lower than Competitor",
            "Higher than Competitor",
        ],
        default="Equal to Competitor",
    )

    return result


def promotion_difference(data):
    """Descriptive percentage difference, not causal uplift."""

    averages = data.groupby(
        "Holiday/Promotion"
    )["Units Sold"].mean()

    if 0 not in averages.index or 1 not in averages.index:
        return None

    if averages.loc[0] == 0:
        return None

    return float(
        (averages.loc[1] - averages.loc[0]) /
        averages.loc[0] * 100
    )


def demand_bar(summary, column, key, color=TEAL):

    figure = go.Figure(
        go.Bar(
            x=summary[column].astype(str),
            y=summary["Average_Units_Sold"],
            marker_color=color,
            customdata=summary["Records"],
            hovertemplate=(
                "%{x}<br>"
                "Average units: %{y:,.2f}<br>"
                "Records: %{customdata:,.0f}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_yaxes(
        title="Average units sold per record",
        rangemode="tozero",
    )

    show_chart(
        style_figure(figure, height=300),
        key,
    )


def render_retail(data, scope):

    st.title("Retail & pricing")

    st.caption(
        f"{scope} | {len(data):,} selected records"
    )

    if data.empty:
        st.warning(
            "No records match the selected filters."
        )
        return

    enriched = business_features(data)

    demand_tab, pricing_tab, context_tab = st.tabs([
        "Demand & products",
        "Pricing & promotion",
        "Calendar & context",
    ])

    with demand_tab:

        st.subheader("Monthly demand")

        monthly = normalized_monthly(enriched)

        metric = st.radio(
            "Trend measure",
            [
                "Average per observed day",
                "Monthly total",
            ],
            horizontal=True,
            key="retail_trend_measure",
        )

        y_column = (
            "Average_Daily_Demand"
            if metric == "Average per observed day"
            else "Total_Units_Sold"
        )

        complete = monthly.loc[
            monthly["Complete_Month"]
        ]

        incomplete = monthly.loc[
            ~monthly["Complete_Month"]
        ]

        figure = go.Figure()

        figure.add_trace(
            go.Scatter(
                x=complete["Month_Period"],
                y=complete[y_column],
                mode="lines+markers",
                name="Complete observed month",
                line=dict(color=TEAL, width=3),
            )
        )

        if not incomplete.empty:

            figure.add_trace(
                go.Scatter(
                    x=incomplete["Month_Period"],
                    y=incomplete[y_column],
                    mode="markers",
                    name="Partial month",
                    marker=dict(
                        color="#D6A14A",
                        size=10,
                        symbol="diamond",
                    ),
                )
            )

        figure.update_yaxes(title=metric)

        figure.update_layout(
            legend=dict(
                orientation="h",
                y=1.12,
            )
        )

        show_chart(
            style_figure(figure, height=340),
            "retail_monthly_demand",
        )

        st.caption(
            "Daily averages divide total sales by the number "
            "of observed dates. A complete month means all "
            "calendar dates are represented in the selection."
        )

        left, right = st.columns(2)

        with left:
            st.subheader("Top products by sales")

            products = group_summary(
                enriched, "Product ID"
            ).nlargest(
                10, "Estimated_Net_Sales"
            ).sort_values("Estimated_Net_Sales")

            chart = go.Figure(
                go.Bar(
                    x=products["Estimated_Net_Sales"],
                    y=products["Product ID"],
                    orientation="h",
                    marker_color=TEAL,
                    hovertemplate=(
                        "%{y}<br>%{x:,.2f}<extra></extra>"
                    ),
                )
            )

            chart.update_xaxes(
                title="Estimated net sales",
                tickformat=".3s",
            )

            show_chart(
                style_figure(chart, height=360),
                "retail_products",
            )

        with right:
            st.subheader("Regional demand")

            region = group_summary(
                enriched, "Region"
            )

            demand_bar(
                region,
                "Region",
                "retail_regions",
                BLUE,
            )

        st.subheader("Monthly summary")

        st.dataframe(
            monthly,
            hide_index=True,
            width="stretch",
        )

        csv_download(
            monthly,
            "smart_retail_monthly_summary.csv",
            "retail_monthly_download",
        )

    with pricing_tab:

        st.subheader("Discount and promotion performance")

        left, right = st.columns(2)

        with left:

            discount = group_summary(
                enriched, "Discount"
            ).sort_values("Discount")

            discount["Discount_Level"] = (
                discount["Discount"].astype(str) + "%"
            )

            st.subheader("Demand by discount")

            demand_bar(
                discount,
                "Discount_Level",
                "retail_discounts",
            )

        with right:

            promo = group_summary(
                enriched,
                "Holiday/Promotion",
            )

            promo["Promotion"] = (
                promo["Holiday/Promotion"].map({
                    0: "No promotion",
                    1: "Holiday / promotion",
                })
            )

            st.subheader("Promotion comparison")

            demand_bar(
                promo,
                "Promotion",
                "retail_promotions",
                BLUE,
            )

        difference = promotion_difference(enriched)

        if difference is not None:
            st.metric(
                "Observed promotion difference",
                f"{difference:+.2f}%",
                border=True,
                help=(
                    "Difference in mean units sold per record "
                    "relative to non-promotion records."
                ),
            )

        else:
            st.info(
                "Promotion comparison requires both groups "
                "and a nonzero reference average."
            )

        st.caption(
            "Observational comparison only. It does not establish "
            "that discounts or promotions caused sales changes."
        )

        st.subheader("Competitor pricing position")

        positions = group_summary(
            price_positions(enriched),
            "Price Position",
        )

        positions["Record_Share_%"] = (
            positions["Records"] /
            len(enriched) * 100
        )

        figure = go.Figure(
            go.Bar(
                x=positions["Price Position"],
                y=positions["Record_Share_%"],
                marker_color=[BLUE, NAVY, TEAL][
                    :len(positions)
                ],
                customdata=positions["Records"],
                hovertemplate=(
                    "%{x}<br>"
                    "Share: %{y:.2f}%<br>"
                    "Records: %{customdata:,.0f}"
                    "<extra></extra>"
                ),
            )
        )

        figure.update_yaxes(
            title="Share of selected records (%)",
            rangemode="tozero",
        )

        show_chart(
            style_figure(figure),
            "retail_competitor_position",
        )

        st.dataframe(
            positions,
            hide_index=True,
            width="stretch",
        )

        csv_download(
            positions,
            "smart_retail_pricing_summary.csv",
            "retail_pricing_download",
        )

    with context_tab:

        st.subheader("Contextual demand patterns")

        left, right = st.columns(2)

        with left:
            st.subheader("Seasonality")

            demand_bar(
                group_summary(
                    enriched, "Seasonality"
                ),
                "Seasonality",
                "retail_seasonality",
            )

        with right:
            st.subheader("Weather")

            demand_bar(
                group_summary(
                    enriched, "Weather Condition"
                ),
                "Weather Condition",
                "retail_weather",
                BLUE,
            )

        weekdays = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday",
        ]

        daily = group_summary(
            enriched, "Day of Week"
        )

        daily["Day of Week"] = pd.Categorical(
            daily["Day of Week"],
            categories=weekdays,
            ordered=True,
        )

        daily = daily.sort_values("Day of Week")

        st.subheader("Day-of-week demand")

        demand_bar(
            daily,
            "Day of Week",
            "retail_weekday",
        )

        st.caption(
            "Group averages are descriptive and depend on "
            "the selected records. Seasonality and weather "
            "labels are supplied by the synthetic dataset."
        )
