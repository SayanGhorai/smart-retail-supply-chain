"""Interactive executive dashboard."""

import plotly.graph_objects as go
import streamlit as st

from .data_service import (
    business_features,
    summarize,
)

from .ui_common import (
    TEAL,
    NAVY,
    compact_number,
    style_figure,
    show_chart,
    csv_download,
)


def render_overview(data, scope):

    st.title("Executive overview")

    st.caption(
        f"{scope} | Synthetic retail dataset | Historical analytics"
    )

    if data.empty:
        st.warning(
            "No records match the selected filters. "
            "Adjust the date range or selections."
        )
        return

    enriched = business_features(data)
    kpis = summarize(data)

    start = kpis["start_date"].strftime("%d %b %Y")
    end = kpis["end_date"].strftime("%d %b %Y")

    st.caption(
        f"{start} to {end} | "
        f"{kpis['stores']} stores | "
        f"{kpis['products']} products | "
        f"{kpis['categories']} categories"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Records",
        f"{kpis['records']:,}",
        border=True,
    )

    c2.metric(
        "Units sold",
        compact_number(kpis["total_units_sold"]),
        border=True,
        help=f"{kpis['total_units_sold']:,} units",
    )

    c3.metric(
        "Est. net sales",
        compact_number(kpis["estimated_net_sales"]),
        border=True,
        help=(
            f"{kpis['estimated_net_sales']:,.2f} price units. "
            "Currency is not specified in the source dataset."
        ),
    )

    c4.metric(
        "Average inventory",
        f"{kpis['average_inventory']:,.2f}",
        border=True,
        help="Mean inventory level per selected record.",
    )

    st.caption(
        "Estimated net sales = units sold x price x "
        "(1 - discount / 100). "
        "Monetary values use the dataset's unspecified price units."
    )

    monthly = enriched.assign(
        Month_Period=(
            enriched["Date"]
            .dt.to_period("M")
            .dt.to_timestamp()
        )
    ).groupby(
        "Month_Period", as_index=False
    ).agg(
        Units_Sold=("Units Sold", "sum"),
        Estimated_Net_Sales=("Estimated Net Sales", "sum"),
        Observed_Days=("Date", "nunique"),
    )

    category = enriched.groupby(
        "Category", as_index=False
    ).agg(
        Units_Sold=("Units Sold", "sum"),
        Estimated_Net_Sales=("Estimated Net Sales", "sum"),
    ).sort_values("Estimated_Net_Sales")

    left, right = st.columns([1.35, 1])

    with left:
        with st.container(border=True):

            st.subheader("Monthly units sold")

            figure = go.Figure(
                go.Scatter(
                    x=monthly["Month_Period"],
                    y=monthly["Units_Sold"],
                    mode="lines+markers",
                    line=dict(color=TEAL, width=3),
                    marker=dict(size=6),
                    fill="tozeroy",
                    fillcolor="rgba(15,118,110,0.10)",
                    customdata=monthly["Observed_Days"],
                    hovertemplate=(
                        "%{x|%b %Y}<br>"
                        "Units sold: %{y:,.0f}<br>"
                        "Observed days: %{customdata}"
                        "<extra></extra>"
                    ),
                )
            )

            figure.update_yaxes(title="Units")

            show_chart(
                style_figure(figure),
                "overview_monthly_sales",
            )

            st.caption(
                "Monthly totals reflect only selected records. "
                "Partial months are not directly comparable "
                "with complete months."
            )

    with right:
        with st.container(border=True):

            st.subheader("Net sales by category")

            figure = go.Figure(
                go.Bar(
                    x=category["Estimated_Net_Sales"],
                    y=category["Category"],
                    orientation="h",
                    marker_color=TEAL,
                    hovertemplate=(
                        "%{y}<br>"
                        "Est. net sales: %{x:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

            figure.update_xaxes(
                title="Estimated sales value",
                tickformat=".3s",
            )

            show_chart(
                style_figure(figure),
                "overview_category_sales",
            )

    st.subheader("Store performance")

    stores = enriched.groupby(
        "Store ID", as_index=False
    ).agg(
        Records=("Store ID", "size"),
        Units_Sold=("Units Sold", "sum"),
        Estimated_Net_Sales=("Estimated Net Sales", "sum"),
        Average_Inventory=("Inventory Level", "mean"),
    ).sort_values(
        "Estimated_Net_Sales",
        ascending=False,
    )

    display = stores.rename(columns={
        "Units_Sold": "Units sold",
        "Estimated_Net_Sales": "Est. net sales",
        "Average_Inventory": "Avg. inventory",
    })

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "Est. net sales": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Avg. inventory": st.column_config.NumberColumn(
                format="%.2f"
            ),
        },
    )

    csv_download(
        display,
        "smart_retail_store_summary.csv",
        "overview_store_download",
    )
