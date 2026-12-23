"""Automated Streamlit executive dashboard tests."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parent / "app.py"


class TestExecutiveDashboard(unittest.TestCase):

    def launch(self):
        app = AppTest.from_file(
            APP,
            default_timeout=60,
        ).run()

        self.assertFalse(
            app.exception,
            [str(e) for e in app.exception],
        )

        return app

    def metric_values(self, app):
        return {
            metric.label: metric.value
            for metric in app.metric
        }

    def test_default_historical_overview(self):
        app = self.launch()

        metrics = self.metric_values(app)

        self.assertEqual(metrics["Records"], "73,000")
        self.assertEqual(metrics["Units sold"], "9.96M")
        self.assertEqual(metrics["Est. net sales"], "494.34M")
        self.assertEqual(metrics["Average inventory"], "274.48")

    def test_store_filter(self):
        app = self.launch()

        app.multiselect(
            key="filter_stores"
        ).set_value(["S001"]).run()

        self.assertFalse(app.exception)

        self.assertEqual(
            self.metric_values(app)["Records"],
            "14,600",
        )

    def test_full_source_scope(self):
        app = self.launch()

        app.selectbox(
            key="analysis_scope"
        ).select("Full source dataset").run()

        self.assertFalse(app.exception)

        self.assertEqual(
            self.metric_values(app)["Records"],
            "73,100",
        )


if __name__ == "__main__":
    unittest.main()
