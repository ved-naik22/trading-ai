import pandas as pd

from app.data.live_data import HistoricalDataProvider
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import create_intraday_model_dataset


def main():
    symbol = "HDFCBANK.NS"
    threshold = 0.0005

    provider = HistoricalDataProvider()

    print("=" * 60)
    print("TRADING AI - INTRADAY CHRONOLOGICAL SPLIT")
    print("=" * 60)
    print(f"Symbol: {symbol}")
    print("Interval: 5 minutes")
    print(f"Target threshold: {threshold:.2%}")
    print()

    # ---------------------------------------------------------
    # Download one month of 5-minute data
    # ---------------------------------------------------------
    candles = provider.get_candles(
        symbol=symbol,
        interval="5m",
        limit=5000,
        period="1mo",
    )

    # ---------------------------------------------------------
    # Technical indicators
    # ---------------------------------------------------------
    technical_data = add_technical_indicators(candles)

    # ---------------------------------------------------------
    # Features + target
    # ---------------------------------------------------------
    dataset = create_intraday_model_dataset(
        technical_data,
        threshold=threshold,
    )

    print(f"Total usable rows: {len(dataset)}")
    print()

    # ---------------------------------------------------------
    # Chronological 70 / 15 / 15 split
    # ---------------------------------------------------------
    total_rows = len(dataset)

    train_end = int(total_rows * 0.70)
    validation_end = int(total_rows * 0.85)

    train = dataset.iloc[:train_end].copy()
    validation = dataset.iloc[
        train_end:validation_end
    ].copy()
    test = dataset.iloc[validation_end:].copy()

    # ---------------------------------------------------------
    # Display split sizes
    # ---------------------------------------------------------
    print("DATASET SPLIT")
    print("-" * 40)

    print(f"Training   : {len(train)} rows")
    print(f"Validation : {len(validation)} rows")
    print(f"Test       : {len(test)} rows")

    print()

    # ---------------------------------------------------------
    # Display time ranges
    # ---------------------------------------------------------
    print("TIME RANGES")
    print("-" * 40)

    print(
        f"Training   : "
        f"{train.index[0]} -> {train.index[-1]}"
    )

    print(
        f"Validation : "
        f"{validation.index[0]} -> {validation.index[-1]}"
    )

    print(
        f"Test       : "
        f"{test.index[0]} -> {test.index[-1]}"
    )

    print()

    # ---------------------------------------------------------
    # Class distributions
    # ---------------------------------------------------------
    class_names = {
        -1: "SELL",
        0: "NO TRADE",
        1: "BUY",
    }

    for name, split in [
        ("TRAINING", train),
        ("VALIDATION", validation),
        ("TEST", test),
    ]:
        print(name)
        print("-" * 40)

        counts = (
            split["Target"]
            .value_counts()
            .reindex([-1, 0, 1], fill_value=0)
        )

        total = len(split)

        for class_value, count in counts.items():
            label = class_names[int(class_value)]

            percentage = (
                count / total * 100
                if total > 0
                else 0
            )

            print(
                f"{label:<10}: "
                f"{count:4} "
                f"({percentage:6.2f}%)"
            )

        print()

    # ---------------------------------------------------------
    # Check for chronological overlap
    # ---------------------------------------------------------
    print("CHRONOLOGY CHECK")
    print("-" * 40)

    print(
        "Training ends before validation: "
        f"{train.index[-1] < validation.index[0]}"
    )

    print(
        "Validation ends before test: "
        f"{validation.index[-1] < test.index[0]}"
    )

    print()
    print("=" * 60)
    print("INTRADAY SPLIT TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()