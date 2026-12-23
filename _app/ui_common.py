"""Shared presentation helpers and interactive filters."""

import streamlit as st

from .data_service import (
    load_source,
    historical_data,
)


from .inventory_service import (
    historical_inventory_risk,
    abc_xyz_segmentation,
)


TEAL = "#0F766E"
NAVY = "#123047"
BLUE = "#527B9B"
GRID = "#E4EDF0"

HISTORICAL_SCOPE = "Complete historical period"
SOURCE_SCOPE = "Full source dataset"

DATASET_URL = (
    "https://www.kaggle.com/datasets/anirudhchauhan/"
    "retail-store-inventory-forecasting-dataset"
)

GITHUB_URL = (
    "https://github.com/SayanGhorai/"
    "smart-retail-supply-chain"
)


@st.cache_data(show_spinner=False)
def cached_source():
    return load_source()


@st.cache_data(show_spinner=False)
def cached_inventory(data):
    return historical_inventory_risk(data)


@st.cache_data(show_spinner=False)
def cached_segmentation(data):
    return abc_xyz_segmentation(data)


def compact_number(value):
    """Format large numbers while preserving their units."""

    value = float(value)

    for divisor, suffix in [
        (1_000_000_000, "B"),
        (1_000_000, "M"),
        (1_000, "K"),
    ]:
        if abs(value) >= divisor:
            return f"{value / divisor:,.2f}{suffix}"

    return f"{value:,.2f}".rstrip("0").rstrip(".")


def sidebar_filters(data):
    """Shared collapsible record-level analytics filters."""

    with st.sidebar.expander("Analysis filters", expanded=True):
        scope = st.selectbox(
            "Dataset scope",
            [HISTORICAL_SCOPE, SOURCE_SCOPE],
            key="analysis_scope",
        )

        if scope == HISTORICAL_SCOPE:
            base = historical_data(data)
            date_key = "dates_historical"
        else:
            base = data
            date_key = "dates_source"

        first = base["Date"].min().date()
        last = base["Date"].max().date()

        selected_dates = st.date_input(
            "Date range",
            value=(first, last),
            min_value=first,
            max_value=last,
            key=date_key,
        )

        if not isinstance(selected_dates, tuple) or len(selected_dates) != 2:
            st.info("Select both the start and end dates.")
            st.stop()

        st.caption("Leave a selection empty to include all values.")

        selections = {}

        widgets = [
            ("Store", "Store ID", "stores"),
            ("Product", "Product ID", "products"),
            ("Category", "Category", "categories"),
            ("Region", "Region", "regions"),
        ]

        for label, column, argument in widgets:
            selected = st.multiselect(
                label,
                options=sorted(base[column].unique().tolist()),
                placeholder="All",
                key=f"filter_{argument}",
            )

            selections[argument] = selected or None

        selections["start"] = selected_dates[0]
        selections["end"] = selected_dates[1]

        return selections, scope


def style_figure(fig, height=320):
    """Consistent chart styling without browser-specific CSS."""

    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(
            family="Arial, sans-serif",
            color=NAVY,
            size=12,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=15, b=35),
        hovermode="closest",
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
    )

    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
    )

    return fig


def show_chart(fig, key):
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={
            "displaylogo": False,
            "responsive": True,
        },
        key=key,
    )


def csv_download(frame, filename, key):
    st.download_button(
        "Download summary CSV",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )
