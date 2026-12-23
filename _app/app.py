"""Streamlit application entrypoint."""

from pathlib import Path
import sys

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


st.set_page_config(
    page_title="Smart Retail Supply Chain Analytics",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)


from _app.data_service import filter_records

from _app.ui_common import (
    cached_source,
    sidebar_filters,
    DATASET_URL,
    GITHUB_URL,
)

from _app.dashboard_page import render_overview
from _app.retail_page import render_retail
from _app.inventory_page import render_inventory
from _app.segmentation_page import render_segmentation
from _app.prediction_page import render_prediction
from _app.evaluation_page import render_evaluation


def main():

    st.sidebar.title("Smart Retail")
    st.sidebar.caption("Supply chain analytics")

    page = st.sidebar.radio(
        "Workspace",
        [
            "Executive overview",
            "Retail & pricing",
            "Inventory intelligence",
            "ABC-XYZ segmentation",
            "Demand prediction",
            "Forecast evaluation",
        ],
        key="navigation",
    )

    try:
        source = cached_source()
    except Exception:
        st.error(
            "Unable to load the project dataset. "
            "Verify the deployment files."
        )
        st.stop()

    if page == "Demand prediction":
        st.sidebar.caption(
            "Configure the prediction scenario on the main page."
        )
    else:
        filters, scope = sidebar_filters(source)

        selected = filter_records(
            source,
            **filters,
        )

    st.sidebar.divider()

    st.sidebar.caption(
        "Educational portfolio project. "
        "Not connected to a live retail system."
    )

    st.sidebar.markdown(
        f"[Dataset source]({DATASET_URL})"
    )

    st.sidebar.markdown(
        f"[GitHub repository]({GITHUB_URL})"
    )

    if page == "Executive overview":
        render_overview(selected, scope)
    elif page == "Retail & pricing":
        render_retail(selected, scope)
    elif page == "Inventory intelligence":
        render_inventory(source, filters, scope)
    elif page == "ABC-XYZ segmentation":
        render_segmentation(source, filters, scope)
    elif page == "Demand prediction":
        render_prediction(source)
    elif page == "Forecast evaluation":
        render_evaluation(source, filters, scope)


if __name__ == "__main__":
    main()
