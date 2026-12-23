"""Interactive ABC-XYZ product classification dashboard."""

import plotly.graph_objects as go
import streamlit as st

from .data_service import (
    historical_data,
    filter_records,
)

from .inventory_service import (
    SEGMENT_ORDER,
    segment_matrix,
)

from .ui_common import (
    TEAL,
    NAVY,
    BLUE,
    cached_segmentation,
    style_figure,
    show_chart,
    csv_download,
)


XYZ_COLORS = {
    "X": "#0F766E",
    "Y": "#527B9B",
    "Z": "#D6A14A",
}


def visible_products(source, filters, segments):
    """Select products without recalculating baseline classifications."""

    history = historical_data(source)

    selected = filter_records(
        history,
        **filters,
    )

    products = selected["Product ID"].unique()

    return segments.loc[
        segments["Product ID"].isin(products)
    ].copy()


def render_segmentation(source, filters, scope):

    st.title("ABC-XYZ segmentation")

    st.caption(
        "Fixed product classification baseline | "
        "01 Jan 2022 to 31 Dec 2023"
    )

    baseline = cached_segmentation(source)

    visible = visible_products(
        source, filters, baseline
    )

    focus = st.multiselect(
        "Focus on segments",
        options=SEGMENT_ORDER,
        placeholder="All segments",
        key="segment_focus",
    )

    if focus:
        visible = visible.loc[
            visible["ABC_XYZ_Segment"].isin(focus)
        ].copy()

    if visible.empty:

        st.warning(
            "No historical products match the selected "
            "filters and segments."
        )

        return

    st.caption(
        "Filters select products from the historical records. "
        "Sales values, variability and classifications below "
        "remain based on the original global historical baseline."
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Products shown",
        str(len(visible)),
        border=True,
    )

    b.metric(
        "A-class products",
        str(int(visible["ABC_Class"].eq("A").sum())),
        border=True,
    )

    c.metric(
        "X-class products",
        str(int(visible["XYZ_Class"].eq("X").sum())),
        border=True,
    )

    d.metric(
        "AX products",
        str(int(
            visible["ABC_XYZ_Segment"].eq("AX").sum()
        )),
        border=True,
    )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("ABC-XYZ product matrix")

            matrix = segment_matrix(visible)

            figure = go.Figure(
                go.Heatmap(
                    z=matrix.to_numpy(),
                    x=["X", "Y", "Z"],
                    y=["A", "B", "C"],
                    text=matrix.to_numpy(),
                    texttemplate="%{text}",
                    textfont=dict(size=20),
                    colorscale=[
                        [0, "#F1F6F7"],
                        [0.45, "#85C5BD"],
                        [1, TEAL],
                    ],
                    zmin=0,
                    zmax=max(
                        int(matrix.to_numpy().max()), 1
                    ),
                    colorbar=dict(
                        title="Products",
                    ),
                    xgap=3,
                    ygap=3,
                    hovertemplate=(
                        "Segment: %{y}%{x}<br>"
                        "Products: %{z}"
                        "<extra></extra>"
                    ),
                )
            )

            figure.update_xaxes(
                title="Demand variability class",
                side="bottom",
            )

            figure.update_yaxes(
                title="Value classification",
                autorange="reversed",
                showgrid=False,
            )

            show_chart(
                style_figure(figure, height=330),
                "abc_xyz_matrix",
            )

    with right:

        with st.container(border=True):

            st.subheader("Product distribution")

            counts = (
                visible["ABC_XYZ_Segment"]
                .value_counts()
                .reindex(
                    SEGMENT_ORDER,
                    fill_value=0,
                )
            )

            figure = go.Figure(
                go.Bar(
                    x=counts.index,
                    y=counts.values,
                    marker_color=[
                        XYZ_COLORS[name[-1]]
                        for name in counts.index
                    ],
                    text=counts.values,
                    textposition="outside",
                    hovertemplate=(
                        "%{x}<br>"
                        "Products: %{y}"
                        "<extra></extra>"
                    ),
                )
            )

            figure.update_yaxes(
                title="Products",
                dtick=1,
                range=[
                    0,
                    max(int(counts.max()), 1) * 1.30,
                ],
            )

            show_chart(
                style_figure(figure, height=330),
                "abc_xyz_distribution",
            )

    st.subheader("ABC cumulative value contribution")

    ranked = baseline.sort_values(
        "Estimated_Net_Sales",
        ascending=False,
    )

    selected_ids = set(visible["Product ID"])

    figure = go.Figure(
        go.Scatter(
            x=ranked["Product ID"],
            y=ranked["Cumulative_Value_Share_%"],
            mode="lines+markers",
            line=dict(
                color=NAVY,
                width=2,
            ),
            marker=dict(
                color=[
                    TEAL if product in selected_ids
                    else "#C9D4DB"
                    for product in ranked["Product ID"]
                ],
                size=9,
            ),
            customdata=ranked["ABC_Class"],
            hovertemplate=(
                "%{x}<br>"
                "Cumulative contribution: %{y:.2f}%<br>"
                "ABC class: %{customdata}"
                "<extra></extra>"
            ),
        )
    )

    for threshold, label in [
        (80, "A threshold: 80%"),
        (95, "B threshold: 95%"),
    ]:
        figure.add_hline(
            y=threshold,
            line_dash="dash",
            line_color=BLUE,
            annotation_text=label,
            annotation_position="bottom left",
        )

    figure.update_yaxes(
        title="Cumulative estimated sales share (%)",
        range=[0, 105],
    )

    show_chart(
        style_figure(figure, height=350),
        "abc_cumulative_contribution",
    )

    st.caption(
        "The cumulative curve always represents all 20 "
        "baseline products. Teal markers identify the "
        "currently displayed products."
    )

    st.subheader("XYZ demand variability")

    x_threshold = baseline["CV_%"].quantile(1 / 3)
    y_threshold = baseline["CV_%"].quantile(2 / 3)

    variability = visible.sort_values("CV_%")

    figure = go.Figure(
        go.Bar(
            x=variability["Product ID"],
            y=variability["CV_%"],
            marker_color=[
                XYZ_COLORS[name]
                for name in variability["XYZ_Class"]
            ],
            customdata=variability["XYZ_Class"],
            hovertemplate=(
                "%{x}<br>"
                "Coefficient of variation: %{y:.4f}%<br>"
                "XYZ class: %{customdata}"
                "<extra></extra>"
            ),
        )
    )

    figure.add_hline(
        y=x_threshold,
        line_dash="dash",
        line_color=TEAL,
        annotation_text=f"X threshold: {x_threshold:.4f}%",
        annotation_position="bottom left",
    )

    figure.add_hline(
        y=y_threshold,
        line_dash="dash",
        line_color=BLUE,
        annotation_text=f"Y threshold: {y_threshold:.4f}%",
        annotation_position="top right",
    )

    figure.update_yaxes(
        title="Coefficient of variation (%)",
        range=[
            0,
            max(
                float(variability["CV_%"].max()),
                float(y_threshold),
            ) * 1.20,
        ],
    )

    show_chart(
        style_figure(figure, height=350),
        "xyz_variability",
    )

    st.caption(
        "XYZ thresholds are data-driven tertiles calculated "
        "from the coefficient of variation of monthly sales "
        "over the 24 complete baseline months."
    )

    st.subheader("Product classifications and management strategies")

    display = visible[[
        "Product ID",
        "ABC_XYZ_Segment",
        "Total_Units_Sold",
        "Estimated_Net_Sales",
        "Value_Share_%",
        "CV_%",
        "Management_Profile",
        "Suggested_Strategy",
    ]]

    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        column_config={
            "ABC_XYZ_Segment": "Segment",
            "Total_Units_Sold": "Units sold",
            "Estimated_Net_Sales": st.column_config.NumberColumn(
                "Est. net sales",
                format="%.2f",
            ),
            "Value_Share_%": st.column_config.NumberColumn(
                "Baseline value share (%)",
                format="%.2f",
            ),
            "CV_%": st.column_config.NumberColumn(
                "CV (%)",
                format="%.4f",
            ),
            "Management_Profile": "Management profile",
            "Suggested_Strategy": st.column_config.TextColumn(
                "Suggested strategy",
                width="large",
            ),
        },
    )

    csv_download(
        visible,
        "smart_retail_abc_xyz_segments.csv",
        "segmentation_download",
    )

    with st.expander("Classification methodology"):

        st.markdown(
            """
**ABC classification**

Products are ranked by estimated net sales.
Cumulative value contribution up to 80% is class A;
up to 95% is class B; the remainder is class C.

**XYZ classification**

Coefficient of variation = monthly sales standard deviation
divided by monthly sales mean.

Products are divided using the 1/3 and 2/3 quantiles
of baseline coefficient of variation.

The resulting ABC-XYZ segment represents a product
management guideline, not an optimized inventory policy.
            """
        )

    st.caption(
        "Estimated net sales is used as a product value proxy "
        "because acquisition cost and profit data are unavailable."
    )
