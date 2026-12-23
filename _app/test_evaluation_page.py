from datetime import date
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from _app.data_service import load_source, filter_records

from _app.forecast_service import (
    load_model_bundle,
    forecast_comparison,
    forecast_accuracy_summary,
)


APP_PATH = Path(__file__).resolve().parent / "app.py"


class TestEvaluationPage(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        source = load_source()
        bundle = load_model_bundle()

        cls.comparison = forecast_comparison(
            source,
            bundle,
        )

    def open_page(self):
        at = AppTest.from_file(
            str(APP_PATH),
            default_timeout=30,
        ).run()

        at.radio(key="navigation").set_value(
            "Forecast evaluation"
        ).run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)

        return at

    def metric_value(self, at, label):
        matches = [
            item.value
            for item in at.metric
            if item.label == label
        ]

        self.assertEqual(len(matches), 1)

        return matches[0]

    def test_original_forecast_metrics(self):
        at = self.open_page()

        self.assertEqual(
            self.metric_value(at, "Evaluation records"),
            "9,200",
        )

        self.assertEqual(
            self.metric_value(at, "Supplied forecast MAE"),
            "8.35",
        )

        self.assertEqual(
            self.metric_value(at, "ML forecast MAE"),
            "68.95",
        )

        self.assertEqual(
            self.metric_value(at, "ML R²"),
            "0.3390",
        )

    def test_store_filtered_metrics(self):
        at = self.open_page()

        at.multiselect(
            key="filter_stores"
        ).select("S001").run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)

        expected = filter_records(
            self.comparison,
            stores=["S001"],
        )

        metrics = forecast_accuracy_summary(expected)

        ml = metrics.loc[
            metrics["Forecast_Source"]
            == "Selected Linear Regression"
        ].iloc[0]

        self.assertEqual(
            self.metric_value(at, "Evaluation records"),
            f"{len(expected):,}",
        )

        self.assertEqual(
            self.metric_value(at, "ML forecast MAE"),
            f"{ml['MAE']:.2f}",
        )

    def test_no_holdout_overlap(self):
        at = self.open_page()

        at.date_input(
            key="dates_historical"
        ).set_value(
            (
                date(2022, 1, 1),
                date(2022, 12, 31),
            )
        ).run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)

        self.assertTrue(
            any(
                "No records from the original test period"
                in str(item.value)
                for item in at.info
            )
        )

        self.assertFalse(
            any(
                item.label == "Evaluation records"
                for item in at.metric
            )
        )

    def test_original_decision_and_high_demand_results(self):
        at = self.open_page()

        self.assertEqual(
            self.metric_value(
                at,
                "Supplied excess inventory records",
            ),
            "6,390",
        )

        self.assertEqual(
            self.metric_value(
                at,
                "ML excess inventory records",
            ),
            "9,200",
        )

        self.assertEqual(
            self.metric_value(at, "High-demand records"),
            "924",
        )

        self.assertEqual(
            self.metric_value(at, "High-demand ML MAE"),
            "149.80",
        )

        self.assertEqual(
            self.metric_value(at, "High-demand supplied MAE"),
            "8.39",
        )

    def test_source_scope_does_not_extend_holdout(self):
        at = self.open_page()

        at.selectbox(
            key="analysis_scope"
        ).select("Full source dataset").run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)

        self.assertEqual(
            self.metric_value(at, "Evaluation records"),
            "9,200",
        )


if __name__ == "__main__":
    unittest.main()
