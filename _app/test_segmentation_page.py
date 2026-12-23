"""ABC-XYZ dashboard integration tests."""

from datetime import date
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parent / "app.py"


class TestSegmentationPage(unittest.TestCase):

    def launch_page(self):

        test = AppTest.from_file(
            APP,
            default_timeout=60,
        ).run()

        self.assertFalse(test.exception)

        test.radio(
            key="navigation"
        ).set_value("ABC-XYZ segmentation").run()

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

    def test_original_segmentation_counts(self):

        test = self.launch_page()

        values = self.metrics(test)

        self.assertEqual(values["Products shown"], "20")
        self.assertEqual(values["A-class products"], "15")
        self.assertEqual(values["X-class products"], "7")
        self.assertEqual(values["AX products"], "6")

    def test_segment_filter(self):

        test = self.launch_page()

        test.multiselect(
            key="segment_focus"
        ).set_value(["AX"]).run()

        self.assertFalse(test.exception)

        values = self.metrics(test)

        self.assertEqual(values["Products shown"], "6")
        self.assertEqual(values["AX products"], "6")

    def test_product_filter_preserves_original_class(self):

        test = self.launch_page()

        test.multiselect(
            key="filter_products"
        ).set_value(["P0016"]).run()

        self.assertFalse(test.exception)

        values = self.metrics(test)

        self.assertEqual(values["Products shown"], "1")
        self.assertEqual(values["AX products"], "1")

    def test_incomplete_period_selection(self):

        test = self.launch_page()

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
                "No historical products match" in item.value
                for item in test.warning
            )
        )


if __name__ == "__main__":
    unittest.main()
