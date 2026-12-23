"""Model inference and forecast-comparison regression tests."""

import unittest

import numpy as np
import pandas as pd

from _app.data_service import (
    PROJECT_ROOT,
    load_source,
    test_period_data,
)

from _app.forecast_service import (
    RAW_INPUT_COLUMNS,
    load_metadata,
    load_model_bundle,
    predict_units,
    predict_scenario,
    forecast_comparison,
    forecast_accuracy_summary,
    forecast_risk_summary,
    replenishment_summary,
    high_demand_diagnostics,
)


class TestForecastService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = load_source()
        cls.bundle = load_model_bundle()
        cls.test = test_period_data(cls.data)
        cls.comparison = forecast_comparison(
            cls.data, cls.bundle
        )

    def compare_reference(self, actual, filename, key):
        reference = pd.read_csv(
            PROJECT_ROOT / "outputs" / filename
        )

        pd.testing.assert_frame_equal(
            actual[reference.columns]
            .sort_values(key).reset_index(drop=True),
            reference.sort_values(key).reset_index(drop=True),
            check_dtype=False,
            atol=1e-8,
            rtol=1e-10,
        )

    def test_model_dimensions(self):
        self.assertEqual(
            len(self.bundle["feature_columns"]), 21
        )

        self.assertEqual(
            len(self.bundle["preprocessor"].get_feature_names_out()),
            57
        )

    def test_original_test_metrics(self):
        metadata = load_metadata()

        predictions = predict_units(
            self.test, self.bundle
        )

        actual = self.test["Units Sold"].to_numpy()
        errors = actual - predictions.to_numpy()

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))

        r2 = 1 - (
            np.sum(errors ** 2) /
            np.sum((actual - actual.mean()) ** 2)
        )

        self.assertEqual(len(predictions), 9200)

        self.assertAlmostEqual(
            mae, metadata["test_mae"], places=8
        )

        self.assertAlmostEqual(
            rmse, metadata["test_rmse"], places=8
        )

        self.assertAlmostEqual(
            r2, metadata["test_r2"], places=8
        )

    def test_no_target_or_forecast_dependency(self):
        sample = self.test.iloc[:5]

        expected = predict_units(
            sample, self.bundle
        )

        actual = predict_units(
            sample[RAW_INPUT_COLUMNS],
            self.bundle,
        )

        np.testing.assert_allclose(actual, expected)

    def test_valid_scenario(self):
        sample = self.test.iloc[0]

        values = sample[RAW_INPUT_COLUMNS].to_dict()

        result = predict_scenario(
            values, self.bundle, self.data
        )

        expected = predict_units(
            self.test.iloc[:1],
            self.bundle,
        ).iloc[0]

        self.assertAlmostEqual(
            result["raw_prediction"],
            expected,
            places=8,
        )

        self.assertGreaterEqual(
            result["estimated_units"], 0
        )

    def test_invalid_competitor_price(self):
        sample = self.test.iloc[:1].copy()

        sample["Competitor Pricing"] = 0

        with self.assertRaises(ValueError):
            predict_units(sample, self.bundle)

    def test_unknown_category(self):
        sample = self.test.iloc[:1].copy()

        sample["Category"] = "__UNKNOWN__"

        with self.assertRaises(ValueError):
            predict_units(sample, self.bundle)

    def test_scenario_warning(self):
        sample = self.test.iloc[0][
            RAW_INPUT_COLUMNS
        ].to_dict()

        sample["Date"] = "2025-01-01"
        sample["Price"] = 150

        result = predict_scenario(
            sample, self.bundle, self.data
        )

        self.assertTrue(
            any("date" in w.lower() for w in result["warnings"])
        )

        self.assertTrue(
            any("price" in w.lower() for w in result["warnings"])
        )

    def test_forecast_accuracy_reference(self):
        self.compare_reference(
            forecast_accuracy_summary(self.comparison),
            "forecast_accuracy_comparison.csv",
            "Forecast_Source",
        )

    def test_forecast_risk_reference(self):
        self.compare_reference(
            forecast_risk_summary(self.comparison),
            "forecast_inventory_risk_comparison.csv",
            "Risk_Status",
        )

    def test_replenishment_reference(self):
        self.compare_reference(
            replenishment_summary(self.comparison),
            "forecast_replenishment_comparison.csv",
            "Forecast_Source",
        )

    def test_high_demand_diagnostic(self):
        result = high_demand_diagnostics(self.comparison)

        self.assertEqual(result["records"], 924)

        self.assertEqual(
            round(result["actual_mean"], 2), 362.58
        )

        self.assertEqual(
            round(result["supplied_mean"], 2), 367.51
        )

        self.assertEqual(
            round(result["ml_mean"], 2), 212.78
        )

    def test_empty_selection(self):
        empty = self.comparison.iloc[:0]

        self.assertEqual(
            high_demand_diagnostics(empty)["records"], 0
        )

        self.assertEqual(
            forecast_risk_summary(empty)[
                "ML_Forecast_Records"
            ].sum(),
            0,
        )


if __name__ == "__main__":
    unittest.main()
