from datetime import date
from pathlib import Path
import unittest

import pandas as pd

from streamlit.testing.v1 import AppTest

from _app.data_service import load_source
from _app.forecast_service import (
    load_model_bundle,
    predict_scenario,
)
from _app.prediction_page import default_inputs


APP_PATH = Path(__file__).resolve().parent / "app.py"


class TestPredictionPage(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.source = load_source()
        cls.bundle = load_model_bundle()
        cls.reference = default_inputs(cls.source)

    def open_page(self):
        at = AppTest.from_file(
            str(APP_PATH),
            default_timeout=30,
        ).run()

        at.radio(key="navigation").set_value(
            "Demand prediction"
        ).run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)

        return at

    def submit(self, at):
        button = next(
            item
            for item in at.button
            if item.label == "Estimate units sold"
        )

        button.click().run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)

        return at

    def prediction_value(self, at):
        matching = [
            item
            for item in at.metric
            if item.label == "Estimated units sold"
        ]

        self.assertEqual(len(matching), 1)

        return matching[0].value

    def test_prediction_page_initial_state(self):
        at = self.open_page()

        self.assertEqual(
            at.selectbox(key="scenario_store").value,
            str(self.reference["Store ID"]),
        )

        self.assertEqual(
            at.selectbox(key="scenario_product").value,
            str(self.reference["Product ID"]),
        )

        self.assertFalse(
            any(
                item.label == "Estimated units sold"
                for item in at.metric
            )
        )

    def test_default_prediction_matches_backend(self):
        expected = predict_scenario(
            self.reference,
            self.bundle,
            self.source,
        )

        at = self.submit(self.open_page())

        self.assertEqual(
            self.prediction_value(at),
            f"{expected['estimated_units']:,.2f}",
        )

    def test_modified_input_matches_backend(self):
        at = self.open_page()

        values = dict(self.reference)

        inventory = int(
            self.reference["Inventory Level"]
        ) + 1

        values["Inventory Level"] = inventory

        at.number_input(
            key="scenario_inventory"
        ).set_value(inventory)

        expected = predict_scenario(
            values,
            self.bundle,
            self.source,
        )

        self.submit(at)

        self.assertEqual(
            self.prediction_value(at),
            f"{expected['estimated_units']:,.2f}",
        )

    def test_extrapolation_warning(self):
        at = self.open_page()

        future_date = date(2025, 1, 1)

        values = dict(self.reference)
        values["Date"] = pd.Timestamp(future_date)

        expected = predict_scenario(
            values,
            self.bundle,
            self.source,
        )

        self.assertTrue(expected["warnings"])

        at.date_input(
            key="scenario_date"
        ).set_value(future_date)

        self.submit(at)

        displayed = [
            str(item.value)
            for item in at.warning
        ]

        for warning in expected["warnings"]:
            self.assertIn(str(warning), displayed)

    def test_prediction_independent_of_dashboard_filters(self):
        at = self.open_page()

        self.assertFalse(
            any(
                item.key == "analysis_scope"
                for item in at.selectbox
            )
        )

        self.assertFalse(
            any(
                item.key == "filter_stores"
                for item in at.multiselect
            )
        )


if __name__ == "__main__":
    unittest.main()
