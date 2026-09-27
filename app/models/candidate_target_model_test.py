from __future__ import annotations

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from app.data.market_data import get_historical_data
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}


CANDIDATE_TARGETS = {
    "A_30m_020": {
        "horizon": 6,
        "threshold": 0.0020,
    },
    "B_30m_030": {
        "horizon": 6,
        "threshold": 0.0030,
    },
    "C_60m_030": {
        "horizon": 12,
        "threshold": 0.0030,
    },
}


def create_direction_target(
    data: pd.DataFrame,
    horizon: int,
    threshold: float,
) -> pd.Series:
    """
    Entry = next 5-minute candle OPEN.

    Future price = CLOSE after `horizon` candles
    from the entry candle.

    BUY  (+1): future return >= threshold
    SELL (-1): future return <= -threshold
    NO TRADE (0): otherwise
    """

    entry_price = data["Open"].shift(-1)

    future_price = data["Close"].shift(
        -(horizon + 1)
    )

    future_return = (
        future_price / entry_price
    ) - 1.0

    target = pd.Series(
        0,
        index=data.index,
        dtype="int64",
    )

    target[
        future_return >= threshold
    ] = 1

    target[
        future_return <= -threshold
    ] = -1

    target[
        future_return.isna()
    ] = pd.NA

    return target.astype("Int64")


def evaluate_candidate(
    data: pd.DataFrame,
    candidate_name: str,
    horizon: int,
    threshold: float,
) -> dict | None:

    target = create_direction_target(
        data,
        horizon,
        threshold,
    )

    dataset = data[
        INTRADAY_FEATURE_COLUMNS
    ].copy()

    dataset["Target"] = target

    dataset = dataset.dropna()

    if len(dataset) < 500:
        return None

    X = dataset[
        INTRADAY_FEATURE_COLUMNS
    ]

    y = dataset["Target"].astype(int)

    total = len(dataset)

    train_end = int(total * 0.70)

    validation_end = int(total * 0.85)

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_validation = X.iloc[
        train_end:validation_end
    ]

    y_validation = y.iloc[
        train_end:validation_end
    ]

    X_test = X.iloc[
        validation_end:
    ]

    y_test = y.iloc[
        validation_end:
    ]

    # -------------------------------------------------
    # Baseline
    # -------------------------------------------------

    baseline_prediction = [
        0
    ] * len(y_test)

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_prediction,
    )

    baseline_f1 = f1_score(
        y_test,
        baseline_prediction,
        average="macro",
        zero_division=0,
    )

    # -------------------------------------------------
    # Random Forest
    # -------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    validation_prediction = model.predict(
        X_validation
    )

    test_prediction = model.predict(
        X_test
    )

    validation_accuracy = accuracy_score(
        y_validation,
        validation_prediction,
    )

    validation_f1 = f1_score(
        y_validation,
        validation_prediction,
        average="macro",
        zero_division=0,
    )

    test_accuracy = accuracy_score(
        y_test,
        test_prediction,
    )

    test_f1 = f1_score(
        y_test,
        test_prediction,
        average="macro",
        zero_division=0,
    )

    # -------------------------------------------------
    # Class recalls
    # -------------------------------------------------

    recalls = {}

    for label, label_name in [
        (-1, "SELL"),
        (0, "NO TRADE"),
        (1, "BUY"),
    ]:

        actual = (
            y_test == label
        )

        predicted = (
            test_prediction == label
        )

        true_positive = (
            actual & predicted
        ).sum()

        actual_count = actual.sum()

        if actual_count > 0:
            recall = (
                true_positive
                / actual_count
            )
        else:
            recall = 0.0

        recalls[label_name] = recall

    # -------------------------------------------------
    # Test class distribution
    # -------------------------------------------------

    counts = y_test.value_counts()

    sell_count = int(
        counts.get(-1, 0)
    )

    no_trade_count = int(
        counts.get(0, 0)
    )

    buy_count = int(
        counts.get(1, 0)
    )

    # -------------------------------------------------
    # Prediction distribution
    # -------------------------------------------------

    prediction_counts = pd.Series(
        test_prediction
    ).value_counts()

    predicted_sell = int(
        prediction_counts.get(-1, 0)
    )

    predicted_no_trade = int(
        prediction_counts.get(0, 0)
    )

    predicted_buy = int(
        prediction_counts.get(1, 0)
    )

    return {
        "Candidate": candidate_name,
        "Rows": len(dataset),

        "SELL": sell_count,
        "NO_TRADE": no_trade_count,
        "BUY": buy_count,

        "Validation_Accuracy":
            validation_accuracy,

        "Validation_Macro_F1":
            validation_f1,

        "Test_Accuracy":
            test_accuracy,

        "Test_Macro_F1":
            test_f1,

        "SELL_Recall":
            recalls["SELL"],

        "BUY_Recall":
            recalls["BUY"],

        "Baseline_Accuracy":
            baseline_accuracy,

        "Baseline_Macro_F1":
            baseline_f1,

        "Predicted_SELL":
            predicted_sell,

        "Predicted_NO_TRADE":
            predicted_no_trade,

        "Predicted_BUY":
            predicted_buy,
    }


def analyze_stock(
    stock_name: str,
    symbol: str,
) -> list[dict]:

    print()
    print("=" * 70)
    print(
        f"TESTING {stock_name} ({symbol})"
    )
    print("=" * 70)

    data = get_historical_data(
        symbol,
        period="1mo",
        interval="5m",
    )

    if data.empty:
        print("No data returned.")
        return []

    print(
        f"Raw candles: {len(data)}"
    )

    data = add_technical_indicators(
        data
    )

    results = []

    for candidate_name, settings in (
        CANDIDATE_TARGETS.items()
    ):

        result = evaluate_candidate(
            data=data,
            candidate_name=candidate_name,
            horizon=settings["horizon"],
            threshold=settings["threshold"],
        )

        if result is not None:

            result["Stock"] = stock_name

            results.append(result)

            print()
            print(
                f"Candidate: {candidate_name}"
            )

            print(
                f"Validation Macro F1: "
                f"{result['Validation_Macro_F1']:.4f}"
            )

            print(
                f"Test Macro F1: "
                f"{result['Test_Macro_F1']:.4f}"
            )

            print(
                f"Baseline Macro F1: "
                f"{result['Baseline_Macro_F1']:.4f}"
            )

            print(
                f"Test accuracy: "
                f"{result['Test_Accuracy']:.4f}"
            )

            print(
                f"SELL recall: "
                f"{result['SELL_Recall']:.2%}"
            )

            print(
                f"BUY recall: "
                f"{result['BUY_Recall']:.2%}"
            )

            print(
                "Test distribution: "
                f"SELL={result['SELL']}, "
                f"NO TRADE={result['NO_TRADE']}, "
                f"BUY={result['BUY']}"
            )

            print(
                "Predictions: "
                f"SELL={result['Predicted_SELL']}, "
                f"NO TRADE={result['Predicted_NO_TRADE']}, "
                f"BUY={result['Predicted_BUY']}"
            )

    return results


def print_candidate_summary(
    results: pd.DataFrame,
) -> None:

    print()
    print("#" * 70)
    print(
        "CANDIDATE TARGET SUMMARY"
    )
    print("#" * 70)

    summary = (
        results
        .groupby("Candidate")
        .agg(
            Stocks=("Stock", "count"),

            Avg_Validation_F1=(
                "Validation_Macro_F1",
                "mean",
            ),

            Avg_Test_F1=(
                "Test_Macro_F1",
                "mean",
            ),

            Avg_Baseline_F1=(
                "Baseline_Macro_F1",
                "mean",
            ),

            Avg_Test_Accuracy=(
                "Test_Accuracy",
                "mean",
            ),

            Avg_SELL_Recall=(
                "SELL_Recall",
                "mean",
            ),

            Avg_BUY_Recall=(
                "BUY_Recall",
                "mean",
            ),
        )
        .reset_index()
    )

    print()

    print(
        summary.to_string(
            index=False,
            formatters={
                "Avg_Validation_F1":
                    "{:.4f}".format,

                "Avg_Test_F1":
                    "{:.4f}".format,

                "Avg_Baseline_F1":
                    "{:.4f}".format,

                "Avg_Test_Accuracy":
                    "{:.4f}".format,

                "Avg_SELL_Recall":
                    "{:.2%}".format,

                "Avg_BUY_Recall":
                    "{:.2%}".format,
            },
        )
    )


def print_stock_comparison(
    results: pd.DataFrame,
) -> None:

    print()
    print("#" * 70)
    print(
        "STOCK-BY-STOCK COMPARISON"
    )
    print("#" * 70)

    columns = [
        "Stock",
        "Candidate",
        "Test_Macro_F1",
        "Baseline_Macro_F1",
        "Test_Accuracy",
        "SELL_Recall",
        "BUY_Recall",
    ]

    display = results[columns].copy()

    print()

    print(
        display.to_string(
            index=False,
            formatters={
                "Test_Macro_F1":
                    "{:.4f}".format,

                "Baseline_Macro_F1":
                    "{:.4f}".format,

                "Test_Accuracy":
                    "{:.4f}".format,

                "SELL_Recall":
                    "{:.2%}".format,

                "BUY_Recall":
                    "{:.2%}".format,
            },
        )
    )


def main():

    print("#" * 70)
    print(
        "CANDIDATE TARGET MODEL TEST"
    )
    print("#" * 70)

    all_results = []

    for stock_name, symbol in STOCKS.items():

        stock_results = analyze_stock(
            stock_name,
            symbol,
        )

        all_results.extend(
            stock_results
        )

    if not all_results:

        print()
        print(
            "No successful tests."
        )

        return

    results = pd.DataFrame(
        all_results
    )

    print_stock_comparison(
        results
    )

    print_candidate_summary(
        results
    )

    output_file = (
        "candidate_target_model_results.csv"
    )

    results.to_csv(
        output_file,
        index=False,
    )

    print()
    print(
        f"Results saved to: {output_file}"
    )

    print()
    print("#" * 70)
    print(
        "CANDIDATE TARGET MODEL TEST COMPLETE"
    )
    print("#" * 70)


if __name__ == "__main__":
    main()