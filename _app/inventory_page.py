"""Historical inventory intelligence and risk monitoring."""

import plotly.graph_objects as go
import streamlit as st

from .data_service import filter_records

from .inventory_service import (
    risk_summary,
    product_risk_summary,
)

from .ui_common import (
    cached_inventory,
    cached_segmentation,
    style_figure,
    show_chart,
    csv_download,
)


RISK_COLORS = {
    "Shortage Risk": "#C84A54",
    "Tight Coverage": "#D6A14A",
    "Adequate": "#527B9B",
    "Excess Inventory": "#0F766E",
}


def render_inventory(source, filters, scope):

    st.title("Inventory intelligence")

    st.caption(
        "Retrospective inventory analysis | "
        "01 Jan 2022 to 31 Dec 2023"
    )

    baseline = cached_inventory(source)
    segments = cached_segmentation(source)

    risk = filter_records(
        baseline,
        **filters,
    )

    if risk.empty:
        st.warning(
            "No historical inventory records match your filters. "
            "Inventory risk is available only for 2022-2023."
        )
        return

    first = risk["Date"].min().strftime("%d %b %Y")
    last = risk["Date"].max().strftime("%d %b %Y")

    st.caption(
        f"Selected historical records: {first} to {last}"
    )

    counts = risk["Inventory_Risk_Status"].value_counts()

    shortage = int(counts.get("Shortage Risk", 0))
    excess = int(counts.get("Excess Inventory", 0))

    replenishment = int(
        risk["Recommended_Replenishment"].sum()
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Historical records",
        f"{len(risk):,}",
        border=True,
    )

    b.metric(
        "Shortage risk",
        f"{shortage:,}",
        border=True,
    )

    c.metric(
        "Excess inventory",
        f"{excess:,}",
        border=True,
        help=(
            f"{excess / len(risk) * 100:.2f}% "
            "of selected records."
        ),
    )

    d.metric(
        "Additional units",
        f"{replenishment:,}",
        border=True,
        help=(
            "Historical replenishment requirement under "
            "the original analytical rules."
        ),
    )

    summary = risk_summary(risk)

    left, right = st.columns([1.25, 1])

    with left:

        with st.container(border=True):

            st.subheader("Inventory risk distribution")

            figure = go.Figure(
                go.Bar(
                    x=summary["Records"],
                    y=summary["Inventory_Risk_Status"],
                    orientation="h",
                    marker_color=[
                        RISK_COLORS[name]
                        for name in summary["Inventory_Risk_Status"]
                    ],
                    text=[
                        f"{int(value):,}"
                        for value in summary["Records"]
                    ],
                    textposition="outside",
                    customdata=summary["Record_Share_%"],
                    hovertemplate=(
                        "%{y}<br>"
                        "Records: %{x:,.0f}<br>"
                        "Share: %{customdata:.4f}%"
                        "<extra></extra>"
                    ),
                )
            )

            figure.update_yaxes(
                autorange="reversed",
                showgrid=False,
            )

            figure.update_xaxes(
                title="Number of records",
                range=[
                    0,
                    max(summary["Records"].max(), 1) * 1.25,
                ],
            )

            show_chart(
                style_figure(figure, height=330),
                "inventory_risk_distribution",
            )

    with right:

        with st.container(border=True):

            st.subheader("Risk breakdown")

            display = summary[[
                "Inventory_Risk_Status",
                "Records",
                "Record_Share_%",
                "Total_Recommended_Replenishment",
            ]].rename(columns={
                "Inventory_Risk_Status": "Risk status",
                "Record_Share_%": "Share (%)",
                "Total_Recommended_Replenishment": "Extra units",
            })

            st.dataframe(
                display,
                width="stretch",
                hide_index=True,
                column_config={
                    "Share (%)": st.column_config.NumberColumn(
                        format="%.4f",
                    ),
                },
            )

            st.caption(
                "Rare shortage and tight-coverage classes "
                "remain visible in the exact counts."
            )

            csv_download(
                display,
                "smart_retail_inventory_risk_summary.csv",
                "inventory_summary_download",
            )

    st.subheader("Priority shortage records")

    shortages = risk.loc[
        risk["Inventory_Risk_Status"] == "Shortage Risk"
    ].sort_values(
        "Recommended_Replenishment",
        ascending=False,
    )

    if shortages.empty:

        st.success(
            "No shortage-risk records were identified "
            "within the selected historical records."
        )

    else:

        st.dataframe(
            shortages[[
                "Date",
                "Store ID",
                "Product ID",
                "Inventory_Position",
                "Clipped_Forecast",
                "Safety_Buffer",
                "Inventory_Gap",
                "Recommended_Replenishment",
            ]],
            width="stretch",
            hide_index=True,
            column_config={
                "Date": st.column_config.DateColumn(
                    format="DD MMM YYYY"
                ),
                "Inventory_Position": "Inventory position",
                "Clipped_Forecast": st.column_config.NumberColumn(
                    "Supplied forecast",
                    format="%.2f",
                ),
                "Safety_Buffer": "Safety buffer",
                "Inventory_Gap": st.column_config.NumberColumn(
                    "Inventory gap",
                    format="%.2f",
                ),
                "Recommended_Replenishment": "Additional units",
            },
        )

    st.subheader("Product-level inventory exposure")

    products = product_risk_summary(
        risk, segments
    ).sort_values(
        [
            "Shortage_Risk_Records",
            "Excess_Rate_%",
        ],
        ascending=False,
    )

    product_chart = products.sort_values(
        "Excess_Rate_%"
    )

    figure = go.Figure(
        go.Bar(
            x=product_chart["Excess_Rate_%"],
            y=product_chart["Product ID"],
            orientation="h",
            marker_color="#0F766E",
            customdata=product_chart["Records"],
            hovertemplate=(
                "%{y}<br>"
                "Excess rate: %{x:.2f}%<br>"
                "Records: %{customdata:,.0f}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_xaxes(
        title="Excess inventory rate (%)",
        range=[0, 105],
    )

    show_chart(
        style_figure(figure, height=420),
        "inventory_product_excess",
    )

    product_display = products[[
        "Product ID",
        "ABC_XYZ_Segment",
        "Records",
        "Shortage_Risk_Records",
        "Tight_Coverage_Records",
        "Excess_Rate_%",
        "Total_Recommended_Replenishment",
    ]]

    st.dataframe(
        product_display,
        width="stretch",
        hide_index=True,
        column_config={
            "ABC_XYZ_Segment": "Segment",
            "Shortage_Risk_Records": "Shortage records",
            "Tight_Coverage_Records": "Tight records",
            "Excess_Rate_%": st.column_config.NumberColumn(
                "Excess (%)",
                format="%.2f",
            ),
            "Total_Recommended_Replenishment": "Additional units",
        },
    )

    csv_download(
        products,
        "smart_retail_product_inventory_summary.csv",
        "inventory_product_download",
    )

    with st.expander("Calculation method and limitations"):

        st.markdown(
            """
**Historical inventory position**

Current inventory plus units already ordered.

**Risk-adjusted demand**

Nonnegative supplied forecast plus the product safety buffer.

**Safety buffer**

The rounded-up 90th percentile of historical underforecast
units, calculated on the complete historical period.

**Inventory gap**

Inventory position minus risk-adjusted demand.

**Historical risk rules**

- Shortage: negative inventory gap.
- Tight coverage: nonnegative gap no greater than the buffer.
- Excess inventory: gap greater than risk-adjusted demand.
- Adequate: remaining cases.
            """
        )

        st.warning(
            "Safety buffers were calculated retrospectively "
            "using the complete 2022-2023 history. "
            "These are historical decision-support results, "
            "not validated future inventory recommendations."
        )

    st.caption(
        "Product ABC-XYZ classifications remain fixed to "
        "the original historical baseline."
    )
