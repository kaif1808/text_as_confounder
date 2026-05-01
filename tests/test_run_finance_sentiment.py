import unittest

from scripts.run_finance_sentiment import (
    CBSI_MODEL_NAME,
    clean_text,
    normalize_label,
    split_text_segments,
)


class TestRunFinanceSentiment(unittest.TestCase):
    def test_clean_text_handles_none(self):
        self.assertEqual(clean_text(None), "")

    def test_clean_text_handles_nan(self):
        self.assertEqual(clean_text(float("nan")), "")

    def test_clean_text_strips_string(self):
        self.assertEqual(clean_text("  hola  "), "hola")

    def test_clean_text_handles_numbers(self):
        self.assertEqual(clean_text(123), "123")

    def test_split_text_segments_returns_one_when_single_segment(self):
        self.assertEqual(split_text_segments("abcdef", 1), ["abcdef"])

    def test_split_text_segments_splits_evenly(self):
        self.assertEqual(split_text_segments("abcdefghij", 3), ["abc", "def", "ghij"])

    def test_split_text_segments_handles_empty(self):
        self.assertEqual(split_text_segments("   ", 4), [""])

    def test_normalize_label_maps_cbsi_ids(self):
        self.assertEqual(normalize_label(CBSI_MODEL_NAME, "LABEL_1", 1), "dovish")

    def test_normalize_label_keeps_other_models(self):
        self.assertEqual(normalize_label("ProsusAI/finbert", "neutral", 1), "neutral")


if __name__ == "__main__":
    unittest.main()
