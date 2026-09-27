import pandas as pd

from app.data.live_data import HistoricalDataProvider
from app.analysis.indicators import add_technical_indicators


def main():
    symbol = "HDFCBANK.NS"

    provider = HistoricalDataProvider()

    print("=" * 60)
    print("TRADING AI - 5-MINUTE INDICATOR TEST")
    print("=" * 60)
    print(f"Symbol: {symbol}")
    print()

    # Get 5-minute candles
    candles = provider.get_candles(
        symbol=symbol,
        interval="5m",
        limit=200,
    )

    print(f"5-minute candles received: {len(candles)}")
    print()

    # Calculate technical indicators
    technical_data = add_technical_indicators(candles)

    print("Indicator calculation successful.")
    print()

    print("Dataset shape:")
    print(technical_data.shape)
    print()

    print("Number of columns:")
    print(len(technical_data.columns))
    print()

    print("Columns:")
    print(list(technical_data.columns))
    print()

    print("Latest 5-minute indicator values:")
    print(technical_data.tail(1).T)

    print()
    print("=" * 60)
    print("5-MINUTE INDICATOR TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()