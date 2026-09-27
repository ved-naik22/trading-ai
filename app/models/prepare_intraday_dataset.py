import pandas as pd

from app.data.live_data import HistoricalDataProvider
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import create_intraday_model_dataset


def main():
    symbol = "HDFCBANK.NS"

    thresholds = [
        0.0005,  # 0.05%
        0.0010,  # 0.10%
        0.0015,  # 0.15%
        0.0020,  # 0.20%
    ]

    provider = HistoricalDataProvider()

    print("=" * 60)
    print("TRADING AI - FULL INTRADAY DATASET ANALYSIS")
    print("=" * 60)
    print(f"Symbol: {symbol}")
    print("Interval: 5 minutes")
    print("History: 1 month")
    print()

    # ---------------------------------------------------------
    # 1. Download approximately one month of 5-minute candles
    # ---------------------------------------------------------
    candles = provider.get_candles(
        symbol=symbol,
        interval="5m",
        limit=5000,
        period="1mo",
    )

    print(f"Raw candles received: {len(candles)}")

    if not candles.empty:
        print(f"Start: {candles.index[0]}")
        print(f"End:   {candles.index[-1]}")

    print()

    # ---------------------------------------------------------
    # 2. Calculate technical indicators
    # ---------------------------------------------------------
    technical_data = add_technical_indicators(candles)

    print(
        f"Rows after indicator calculation: "
        f"{len(technical_data)}"
    )
    print()

    # ---------------------------------------------------------
    # 3. Next 5-minute return distribution
    # ---------------------------------------------------------
    next_returns = (
        technical_data["Close"].shift(-1)
        / technical_data["Close"]
        - 1
    ).dropna()

    print("NEXT 5-MINUTE RETURN DISTRIBUTION")
    print("-" * 40)

    print(f"Minimum : {next_returns.min():.4%}")
    print(f"10%     : {next_returns.quantile(0.10):.4%}")
    print(f"25%     : {next_returns.quantile(0.25):.4%}")
    print(f"Median  : {next_returns.median():.4%}")
    print(f"75%     : {next_returns.quantile(0.75):.4%}")
    print(f"90%     : {next_returns.quantile(0.90):.4%}")
    print(f"Maximum : {next_returns.max():.4%}")
    print()

    # ---------------------------------------------------------
    # 4. Test multiple target thresholds
    # ---------------------------------------------------------
    print("TARGET CLASS DISTRIBUTION")
    print("=" * 60)

    for threshold in thresholds:

        dataset = create_intraday_model_dataset(
            technical_data,
            threshold=threshold,
        )

        total = len(dataset)

        if total == 0:
            print(
                f"{threshold:.2%} -> NO USABLE ROWS"
            )
            continue

        counts = (
            dataset["Target"]
            .value_counts()
            .reindex([-1, 0, 1], fill_value=0)
        )

        sell = int(counts[-1])
        no_trade = int(counts[0])
        buy = int(counts[1])

        print()
        print(f"Threshold: {threshold:.2%}")
        print(f"Usable rows: {total}")

        print(
            f"SELL      : {sell:5} "
            f"({sell / total * 100:6.2f}%)"
        )

        print(
            f"NO TRADE  : {no_trade:5} "
            f"({no_trade / total * 100:6.2f}%)"
        )

        print(
            f"BUY       : {buy:5} "
            f"({buy / total * 100:6.2f}%)"
        )

    print()

    # ---------------------------------------------------------
    # 5. Use 0.05% only for inspection
    # ---------------------------------------------------------
    example_dataset = create_intraday_model_dataset(
        technical_data,
        threshold=0.0005,
    )

    print("EXAMPLE DATASET")
    print("=" * 60)
    print(f"Rows: {len(example_dataset)}")
    print()

    if not example_dataset.empty:
        print(example_dataset.tail(5))

    print()
    print("=" * 60)
    print("FULL INTRADAY DATASET ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()