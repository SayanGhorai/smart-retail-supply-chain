"""Inventory dashboard integration and filtering tests."""

from datetime import date
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parent / "app.py"


class TestInventoryPage(unittest.TestCase):

    def launch_inventory(self):

        test = AppTest.from_file(
            APP,
            default_timeout=60,
        ).run()

        self.assertFalse(test.exception)

        test.radio(
            key="navigation"
        ).set_value("Inventory intelligence").run()

        self.assertFalse(
            test.exception,
            [str(e) for e in test.exception],
        )

        return test

    def metrics(self, test):
        return {
            metric.label: metric.value
            for metric in test.metric
        }

    def test_historical_inventory_dashboard(self):

        test = self.launch_inventory()

        values = self.metrics(test)

        self.assertEqual(
            values["Historical records"], "73,000"
        )

        self.assertEqual(values["Shortage risk"], "4")

        self.assertEqual(
            values["Excess inventory"], "50,672"
        )

        self.assertEqual(values["Additional units"], "8")

    def test_inventory_store_filter(self):

        test = self.launch_inventory()

        test.multiselect(
            key="filter_stores"
        ).set_value(["S001"]).run()

        self.assertFalse(test.exception)

        self.assertEqual(
            self.metrics(test)["Historical records"],
            "14,600",
        )

    def test_source_scope_excludes_incomplete_period(self):

        test = self.launch_inventory()

        test.selectbox(
            key="analysis_scope"
        ).select("Full source dataset").run()

        self.assertFalse(test.exception)

        self.assertEqual(
            self.metrics(test)["Historical records"],
            "73,000",
        )

    def test_no_historical_records(self):

        test = self.launch_inventory()

        test.selectbox(
            key="analysis_scope"
        ).select("Full source dataset").run()

        test.date_input(
            key="dates_source"
        ).set_value((
            date(2024, 1, 1),
            date(2024, 1, 1),
        )).run()

        self.assertFalse(test.exception)

        self.assertTrue(
            any(
                "No historical inventory records" in item.value
                for item in test.warning
            )
        )


if __name__ == "__main__":
    unittest.main()
