import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from app.data.live_data import HistoricalDataProvider
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import (
    create_intraday_model_dataset,
)


SYMBOL = "HDFCBANK.NS"
THRESHOLD = 0.0005


def load_data():
    provider = HistoricalDataProvider()

    candles = provider.get_candles(
        symbol=SYMBOL,
        interval="5m",
        limit=5000,
        period="1mo",
    )

    technical_data = add_technical_indicators(candles)

    dataset = create_intraday_model_dataset(
        technical_data,
        threshold=THRESHOLD,
    )

    return technical_data, dataset


def chronological_split(dataset):
    total = len(dataset)

    train_end = int(total * 0.70)
    validation_end = int(total * 0.85)

    train = dataset.iloc[:train_end].copy()
    validation = dataset.iloc[
        train_end:validation_end
    ].copy()
    test = dataset.iloc[
        validation_end:
    ].copy()

    return train, validation, test


def evaluate_predictions(
    y_true,
    predictions,
    name,
):
    accuracy = accuracy_score(
        y_true,
        predictions,
    )

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0,
    )

    print()
    print("=" * 60)
    print(name)
    print("=" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")

    print()
    print(
        classification_report(
            y_true,
            predictions,
            labels=[-1, 0, 1],
            target_names=[
                "SELL",
                "NO TRADE",
                "BUY",
            ],
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(
        pd.DataFrame(
            confusion_matrix(
                y_true,
                predictions,
                labels=[-1, 0, 1],
            ),
            index=[
                "Actual SELL",
                "Actual NO TRADE",
                "Actual BUY",
            ],
            columns=[
                "Pred SELL",
                "Pred NO TRADE",
                "Pred BUY",
            ],
        )
    )


def main():

    print("=" * 60)
    print("TRADING AI - INTRADAY BASELINE COMPARISON")
    print("=" * 60)

    technical_data, dataset = load_data()

    train, validation, test = chronological_split(
        dataset
    )

    print(f"Training   : {len(train)}")
    print(f"Validation : {len(validation)}")
    print(f"Test       : {len(test)}")

    # =========================================================
    # TEST DATA
    # =========================================================

    y_test = test["Target"].astype(int)

    # =========================================================
    # BASELINE 1
    # Always NO TRADE
    # =========================================================

    no_trade_predictions = [
        0
    ] * len(test)

    evaluate_predictions(
        y_test,
        no_trade_predictions,
        "BASELINE 1 - ALWAYS NO TRADE",
    )

    # =========================================================
    # BASELINE 2
    # Training majority class
    # =========================================================

    majority_class = (
        train["Target"]
        .value_counts()
        .idxmax()
    )

    majority_predictions = [
        int(majority_class)
    ] * len(test)

    print()
    print(
        f"Training majority class: "
        f"{int(majority_class)}"
    )

    evaluate_predictions(
        y_test,
        majority_predictions,
        "BASELINE 2 - TRAINING MAJORITY CLASS",
    )

    # =========================================================
    # BASELINE 3
    # Simple 5-minute momentum
    # =========================================================
    #
    # We need the original Close prices.
    #
    # The model dataset contains only:
    #     features + Target
    #
    # Therefore we reconstruct the matching test
    # timestamps from technical_data.
    # =========================================================

    test_timestamps = test.index

    test_market_data = technical_data.loc[
        technical_data.index.intersection(
            test_timestamps
        )
    ].copy()

    test_market_data = test_market_data.loc[
        test_timestamps
    ]

    closes = test_market_data["Close"]

    momentum_predictions = []

    previous_close = None

    for close in closes:

        if previous_close is None:
            momentum_predictions.append(0)

        elif close > previous_close:
            momentum_predictions.append(1)

        elif close < previous_close:
            momentum_predictions.append(-1)

        else:
            momentum_predictions.append(0)

        previous_close = close

    # Make sure lengths match.
    if len(momentum_predictions) != len(y_test):
        raise ValueError(
            "Momentum prediction length does not "
            "match test target length."
        )

    evaluate_predictions(
        y_test,
        momentum_predictions,
        "BASELINE 3 - SIMPLE 5-MINUTE MOMENTUM",
    )

    # =========================================================
    # SUMMARY
    # =========================================================

    print()
    print("=" * 60)
    print("BASELINE COMPARISON COMPLETE")
    print("=" * 60)

    print()
    print(
        "These baselines are reference points. "
        "They are not trading strategies to deploy."
    )


if __name__ == "__main__":
    main()

