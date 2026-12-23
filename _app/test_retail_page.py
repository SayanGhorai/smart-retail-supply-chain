"""Retail analytics and navigation regression tests."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from _app.data_service import (
    load_source,
    business_features,
    historical_data,
)

from _app.retail_page import (
    normalized_monthly,
    group_summary,
    price_positions,
    promotion_difference,
)


APP = Path(__file__).resolve().parent / "app.py"


class TestRetailAnalytics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = business_features(load_source())

    def test_normalized_monthly_coverage(self):
        monthly = normalized_monthly(self.data)

        self.assertEqual(len(monthly), 25)

        self.assertEqual(
            int(monthly["Complete_Month"].sum()),
            24,
        )

        self.assertEqual(
            monthly.iloc[-1]["Days_Observed"],
            1,
        )

    def test_product_aggregation(self):
        result = group_summary(
            historical_data(self.data),
            "Product ID",
        )

        self.assertEqual(len(result), 20)
        self.assertEqual(result["Records"].sum(), 73000)

        self.assertEqual(
            result["Total_Units_Sold"].sum(),
            9962338,
        )

    def test_competitor_price_positions(self):
        result = price_positions(self.data)

        self.assertEqual(len(result), 73100)
        self.assertFalse(result["Price Position"].isna().any())

        self.assertTrue(
            result.loc[
                result["Price"] < result["Competitor Pricing"],
                "Price Position",
            ].eq("Lower than Competitor").all()
        )

    def test_missing_promotion_group(self):
        result = self.data.loc[
            self.data["Holiday/Promotion"] == 1
        ]

        self.assertIsNone(
            promotion_difference(result)
        )

    def test_retail_page_navigation(self):
        test = AppTest.from_file(
            APP,
            default_timeout=60,
        ).run()

        self.assertFalse(test.exception)

        test.radio(
            key="navigation"
        ).set_value("Retail & pricing").run()

        self.assertFalse(
            test.exception,
            [str(e) for e in test.exception],
        )

        self.assertTrue(
            any(
                title.value == "Retail & pricing"
                for title in test.title
            )
        )

        test.multiselect(
            key="filter_stores"
        ).set_value(["S001"]).run()

        self.assertFalse(test.exception)

        test.radio(
            key="retail_trend_measure"
        ).set_value("Monthly total").run()

        self.assertFalse(test.exception)


if __name__ == "__main__":
    unittest.main()
