"""Regression tests using only tracked project reference files."""

import unittest

import numpy as np
import pandas as pd

from _app.data_service import (
    PROJECT_ROOT,
    load_source,
    filter_records,
)

from _app.inventory_service import (
    abc_xyz_segmentation,
    segment_matrix,
    safety_buffers,
    historical_inventory_risk,
    classify_historical_gap,
    classify_coverage_ratio,
    risk_summary,
    product_risk_summary,
)


class TestInventoryService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = load_source()
        cls.segments = abc_xyz_segmentation(cls.data)
        cls.risk = historical_inventory_risk(cls.data)

    def compare_reference(self, actual, filename, keys):
        expected = pd.read_csv(
            PROJECT_ROOT / "outputs" / filename
        )

        if "Date" in expected.columns:
            expected["Date"] = pd.to_datetime(
                expected["Date"]
            )

        actual = actual[expected.columns].copy()

        pd.testing.assert_frame_equal(
            actual.sort_values(keys).reset_index(drop=True),
            expected.sort_values(keys).reset_index(drop=True),
            check_dtype=False,
            atol=1e-8,
            rtol=1e-10,
        )

    def test_original_segmentation(self):
        self.compare_reference(
            self.segments,
            "abc_xyz_product_segmentation.csv",
            ["Product ID"],
        )

    def test_matrix(self):
        matrix = segment_matrix(self.segments)

        np.testing.assert_array_equal(
            matrix.to_numpy(),
            [
                [6, 5, 4],
                [1, 0, 2],
                [0, 1, 1],
            ],
        )

    def test_safety_buffers(self):
        buffers, global_buffer = safety_buffers(self.data)

        self.assertEqual(global_buffer, 7)
        self.assertEqual(len(buffers), 20)

        self.assertEqual(
            set(buffers[buffers == 8].index),
            {"P0010", "P0016", "P0019", "P0020"},
        )

        self.assertEqual(
            int((buffers == 7).sum()),
            16,
        )

    def test_historical_risk_counts(self):
        self.assertEqual(len(self.risk), 73000)

        self.assertEqual(
            self.risk["Inventory_Risk_Status"]
            .value_counts().to_dict(),
            {
                "Excess Inventory": 50672,
                "Adequate": 22287,
                "Tight Coverage": 37,
                "Shortage Risk": 4,
            },
        )

        self.assertEqual(
            self.risk["Recommended_Replenishment"].sum(),
            8,
        )

    def test_original_risk_summary(self):
        self.compare_reference(
            risk_summary(self.risk),
            "historical_inventory_risk_summary.csv",
            ["Inventory_Risk_Status"],
        )

    def test_priority_shortages(self):
        shortage = self.risk.loc[
            self.risk["Inventory_Risk_Status"] == "Shortage Risk"
        ]

        self.compare_reference(
            shortage,
            "priority_shortage_records.csv",
            ["Date", "Store ID", "Product ID"],
        )

    def test_original_product_risk_summary(self):
        self.compare_reference(
            product_risk_summary(self.risk, self.segments),
            "product_inventory_risk_summary.csv",
            ["Product ID"],
        )

    def test_historical_gap_boundaries(self):
        gap = pd.Series([-1, 0, 7, 8, 107, 108])
        buffer = pd.Series([7] * 6)
        required = pd.Series([107] * 6)

        actual = classify_historical_gap(
            gap, buffer, required
        )

        self.assertEqual(
            actual.tolist(),
            [
                "Shortage Risk",
                "Tight Coverage",
                "Tight Coverage",
                "Adequate",
                "Adequate",
                "Excess Inventory",
            ],
        )

    def test_coverage_boundaries(self):
        ratios = pd.Series([
            np.nan, 0.99, 1.0, 1.249, 1.25, 2.0, 2.01
        ])

        self.assertEqual(
            classify_coverage_ratio(ratios).tolist(),
            [
                "Undefined",
                "Shortage Risk",
                "Tight Coverage",
                "Tight Coverage",
                "Adequate",
                "Adequate",
                "Excess Inventory",
            ],
        )

    def test_filtered_risk_summary(self):
        filtered = filter_records(
            self.risk, stores=["S001"]
        )

        summary = risk_summary(filtered)

        self.assertEqual(
            summary["Records"].sum(),
            len(filtered),
        )

        self.assertAlmostEqual(
            summary["Record_Share_%"].sum(),
            100,
        )

    def test_empty_risk_summary(self):
        empty = filter_records(self.risk, stores=[])

        summary = risk_summary(empty)

        self.assertEqual(summary["Records"].sum(), 0)
        self.assertEqual(summary["Record_Share_%"].sum(), 0)

    def test_incomplete_baseline_rejected(self):
        with self.assertRaises(ValueError):
            abc_xyz_segmentation(
                filter_records(self.data, stores=["S001"])
            )


if __name__ == "__main__":
    unittest.main()
