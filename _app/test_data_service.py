"""Regression tests against the verified original dataset."""

import unittest

import numpy as np
import pandas as pd

from _app.data_service import (
    load_source,
    historical_data,
    test_period_data,
    business_features,
    filter_records,
    summarize,
)


class TestDataService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = load_source()

    def test_source_dataset(self):
        self.assertEqual(self.data.shape, (73100, 15))
        self.assertEqual(self.data["Units Sold"].sum(), 9975582)
        self.assertEqual(self.data["Store ID"].nunique(), 5)
        self.assertEqual(self.data["Product ID"].nunique(), 20)

    def test_historical_scope(self):
        historical = historical_data(self.data)

        self.assertEqual(len(historical), 73000)
        self.assertEqual(
            historical["Units Sold"].sum(), 9962338
        )
        self.assertEqual(
            historical["Date"].nunique(), 730
        )

    def test_model_test_period(self):
        test = test_period_data(self.data)

        self.assertEqual(len(test), 9200)

    def test_business_features(self):
        historical = historical_data(self.data)
        result = business_features(historical)

        self.assertAlmostEqual(
            result["Gross Sales"].sum(),
            549540760.55,
            places=4
        )

        self.assertAlmostEqual(
            result["Estimated Net Sales"].sum(),
            494343232.173,
            places=4
        )

        self.assertFalse(
            np.isinf(result["Inventory to Sales Ratio"]).any()
        )

        self.assertTrue(
            result.loc[
                result["Units Sold"] == 0,
                "Inventory to Sales Ratio"
            ].isna().all()
        )

    def test_record_level_filtering(self):
        row = self.data.iloc[0]

        result = filter_records(
            self.data,
            start=row["Date"],
            end=row["Date"],
            stores=[row["Store ID"]],
            products=[row["Product ID"]],
            categories=[row["Category"]],
            regions=[row["Region"]]
        )

        self.assertEqual(len(result), 1)

    def test_invalid_date_range(self):
        with self.assertRaises(ValueError):
            filter_records(
                self.data,
                start="2023-12-31",
                end="2022-01-01"
            )

    def test_empty_filter_result(self):
        result = filter_records(
            self.data,
            stores=[]
        )

        kpis = summarize(result)

        self.assertEqual(kpis["records"], 0)
        self.assertEqual(kpis["total_units_sold"], 0)
        self.assertIsNone(kpis["average_inventory"])

    def test_executive_kpis(self):
        kpis = summarize(self.data)

        self.assertEqual(kpis["records"], 73100)
        self.assertEqual(kpis["total_units_sold"], 9975582)

        self.assertEqual(
            round(kpis["average_inventory"], 2), 274.47
        )

        self.assertEqual(
            round(kpis["average_units_sold"], 2), 136.46
        )

    def test_source_not_modified(self):
        before = self.data.copy(deep=True)

        business_features(self.data)
        filter_records(self.data, stores=["S001"])

        pd.testing.assert_frame_equal(self.data, before)


if __name__ == "__main__":
    unittest.main()
