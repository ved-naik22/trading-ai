import unittest
from unittest.mock import patch

import pandas as pd

from app.models import market_context


class MarketContextTests(unittest.TestCase):
    def test_instrument_summary_calculates_returns(self):
        dates = pd.date_range("2026-01-01", periods=6, freq="D")
        frame = pd.DataFrame(
            {"Close": [100, 101, 102, 103, 104, 110]},
            index=dates,
        )
        with patch.object(market_context, "_fetch_history", return_value=frame):
            result = market_context._instrument_summary("TEST")

        self.assertTrue(result["available"])
        self.assertAlmostEqual(result["change_1d_percent"], (110 / 104 - 1) * 100)
        self.assertAlmostEqual(result["change_5d_percent"], 10.0)

    def test_missing_data_is_reported_not_fabricated(self):
        with patch.object(market_context, "_fetch_history", return_value=pd.DataFrame()):
            result = market_context._instrument_summary("TEST")

        self.assertFalse(result["available"])
        self.assertIn("reason", result)

    def test_gift_nifty_and_breadth_are_explicitly_unconfigured(self):
        self.assertIn("GIFT_NIFTY", market_context.UNAVAILABLE_SOURCES)
        self.assertIn("ADVANCES_DECLINES", market_context.UNAVAILABLE_SOURCES)


if __name__ == "__main__":
    unittest.main()
