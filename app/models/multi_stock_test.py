from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from app.data.market_data import get_historical_data
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS
from app.models.intraday_trade_target import create_trade_target


STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}

PERIOD = "1mo"
INTERVAL = "5m"


def evaluate_stock(name: str, symbol: str) -> dict | None:

    print()
    print("=" * 70)
    print(f"TESTING {name} ({symbol})")
    print("=" * 70)

    try:
        data = get_historical_data(
            symbol,
            period=PERIOD,
            interval=INTERVAL,
        )

        if data.empty:
            print("No data returned.")
            return None

        print(f"Raw candles: {len(data)}")

        data = add_technical_indicators(data)

        data = create_trade_target(data)

        required = (
            INTRADAY_FEATURE_COLUMNS
            + ["Trade_Target"]
        )

        dataset = data[required].dropna().copy()

        if len(dataset) < 500:
            print(
                f"Not enough usable rows: "
                f"{len(dataset)}"
            )
            return None

        X = dataset[
            INTRADAY_FEATURE_COLUMNS
        ]

        y = dataset["Trade_Target"]

        # -------------------------------------------------
        # Chronological split
        # -------------------------------------------------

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
        # Class distribution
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

        print()
        print("Test distribution:")
        print(
            f"SELL      : {sell_count}"
        )
        print(
            f"NO TRADE  : {no_trade_count}"
        )
        print(
            f"BUY       : {buy_count}"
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

        # -------------------------------------------------
        # Metrics
        # -------------------------------------------------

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

        # Class-specific recall
        test_predictions = pd.Series(
            test_prediction,
            index=y_test.index,
        )

        recalls = {}

        for label, label_name in [
            (-1, "SELL"),
            (0, "NO TRADE"),
            (1, "BUY"),
        ]:

            actual = y_test == label

            predicted = (
                test_predictions == label
            )

            true_positive = (
                actual & predicted
            ).sum()

            actual_count = actual.sum()

            recall = (
                true_positive / actual_count
                if actual_count > 0
                else 0
            )

            recalls[label_name] = recall

        print()
        print(
            f"Validation accuracy : "
            f"{validation_accuracy:.4f}"
        )

        print(
            f"Validation Macro F1  : "
            f"{validation_f1:.4f}"
        )

        print(
            f"Test accuracy       : "
            f"{test_accuracy:.4f}"
        )

        print(
            f"Test Macro F1       : "
            f"{test_f1:.4f}"
        )

        print()
        print(
            f"SELL recall         : "
            f"{recalls['SELL']:.2%}"
        )

        print(
            f"NO TRADE recall     : "
            f"{recalls['NO TRADE']:.2%}"
        )

        print(
            f"BUY recall          : "
            f"{recalls['BUY']:.2%}"
        )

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

        print()
        print(
            f"NO TRADE baseline accuracy : "
            f"{baseline_accuracy:.4f}"
        )

        print(
            f"NO TRADE baseline Macro F1  : "
            f"{baseline_f1:.4f}"
        )

        return {
            "Stock": name,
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
        }

    except Exception as error:

        print()
        print(
            f"ERROR for {name}:"
        )
        print(error)

        return None


def main():

    print("#" * 70)
    print("MULTI-STOCK INTRADAY MODEL TEST")
    print("#" * 70)

    results = []

    for name, symbol in STOCKS.items():

        result = evaluate_stock(
            name,
            symbol,
        )

        if result is not None:
            results.append(result)

    if not results:
        print()
        print("No successful stock tests.")
        return

    results_df = pd.DataFrame(results)

    print()
    print("#" * 70)
    print("FINAL MULTI-STOCK COMPARISON")
    print("#" * 70)

    display_columns = [
        "Stock",
        "Rows",
        "SELL",
        "NO_TRADE",
        "BUY",
        "Validation_Macro_F1",
        "Test_Macro_F1",
        "Test_Accuracy",
        "SELL_Recall",
        "BUY_Recall",
        "Baseline_Macro_F1",
    ]

    print()

    print(
        results_df[
            display_columns
        ].to_string(
            index=False,
            formatters={
                "Validation_Macro_F1":
                    "{:.4f}".format,
                "Test_Macro_F1":
                    "{:.4f}".format,
                "Test_Accuracy":
                    "{:.4f}".format,
                "SELL_Recall":
                    "{:.2%}".format,
                "BUY_Recall":
                    "{:.2%}".format,
                "Baseline_Macro_F1":
                    "{:.4f}".format,
            },
        )
    )

    print()
    print("#" * 70)
    print("MULTI-STOCK TEST COMPLETE")
    print("#" * 70)


if __name__ == "__main__":
    main()