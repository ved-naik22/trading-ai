from __future__ import annotations

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from app.data.market_data import get_historical_data
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS
from app.models.intraday_trade_target import create_trade_target


SYMBOL = "HDFCBANK.NS"
INTERVAL = "5m"
PERIOD = "1mo"


def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def evaluate_model(
    name: str,
    y_true,
    y_pred,
) -> None:

    print_header(name)

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")

    print()
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[-1, 0, 1],
            target_names=[
                "SELL",
                "NO TRADE",
                "BUY",
            ],
            digits=2,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[-1, 0, 1],
    )

    print("Confusion Matrix:")
    print(
        "                 Pred SELL  "
        "Pred NO TRADE  "
        "Pred BUY"
    )

    print(
        f"Actual SELL       "
        f"{matrix[0, 0]:10d}"
        f"{matrix[0, 1]:15d}"
        f"{matrix[0, 2]:11d}"
    )

    print(
        f"Actual NO TRADE   "
        f"{matrix[1, 0]:10d}"
        f"{matrix[1, 1]:15d}"
        f"{matrix[1, 2]:11d}"
    )

    print(
        f"Actual BUY        "
        f"{matrix[2, 0]:10d}"
        f"{matrix[2, 1]:15d}"
        f"{matrix[2, 2]:11d}"
    )

    print()
    print("Prediction distribution:")

    prediction_counts = pd.Series(y_pred).value_counts()

    for value, label in [
        (-1, "SELL"),
        (0, "NO TRADE"),
        (1, "BUY"),
    ]:

        count = int(
            prediction_counts.get(value, 0)
        )

        print(
            f"{label:10s}: {count}"
        )


def main() -> None:

    print("#" * 70)
    print("INTRADAY TRADE OUTCOME RANDOM FOREST V2")
    print("HDFCBANK - 5 MINUTE DATA")
    print("#" * 70)

    # ---------------------------------------------------------
    # LOAD DATA
    # ---------------------------------------------------------

    print_header("LOADING DATA")

    print(f"Symbol   : {SYMBOL}")
    print(f"Interval : {INTERVAL}")
    print(f"Period   : {PERIOD}")

    data = get_historical_data(
        SYMBOL,
        period=PERIOD,
        interval=INTERVAL,
    )

    print()
    print(f"Raw candles: {len(data)}")
    print(f"Start: {data.index[0]}")
    print(f"End  : {data.index[-1]}")

    # ---------------------------------------------------------
    # INDICATORS
    # ---------------------------------------------------------

    print_header("ADDING TECHNICAL INDICATORS")

    data = add_technical_indicators(data)

    print(
        f"Technical columns: "
        f"{len(data.columns)}"
    )

    # ---------------------------------------------------------
    # TARGET
    # ---------------------------------------------------------

    print_header("CREATING TRADE TARGET")

    data = create_trade_target(data)

    # ---------------------------------------------------------
    # DATASET
    # ---------------------------------------------------------

    print_header("CREATING ML DATASET")

    required_columns = (
        INTRADAY_FEATURE_COLUMNS
        + ["Trade_Target"]
    )

    dataset = data[
        required_columns
    ].dropna().copy()

    print(
        f"Usable ML rows: "
        f"{len(dataset)}"
    )

    X = dataset[
        INTRADAY_FEATURE_COLUMNS
    ]

    y = dataset[
        "Trade_Target"
    ]

    # ---------------------------------------------------------
    # CHRONOLOGICAL SPLIT
    # ---------------------------------------------------------

    print_header("CHRONOLOGICAL SPLIT")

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

    print(f"Total rows      : {total}")
    print(f"Training rows   : {len(X_train)}")
    print(
        f"Validation rows : "
        f"{len(X_validation)}"
    )
    print(
        f"Test rows       : "
        f"{len(X_test)}"
    )

    print()
    print("Training period:")
    print(
        f"{X_train.index[0]} -> "
        f"{X_train.index[-1]}"
    )

    print()
    print("Validation period:")
    print(
        f"{X_validation.index[0]} -> "
        f"{X_validation.index[-1]}"
    )

    print()
    print("Test period:")
    print(
        f"{X_test.index[0]} -> "
        f"{X_test.index[-1]}"
    )

    # ---------------------------------------------------------
    # CLASS DISTRIBUTION
    # ---------------------------------------------------------

    print_header("CLASS DISTRIBUTION")

    for name, labels in [
        ("Training", y_train),
        ("Validation", y_validation),
        ("Test", y_test),
    ]:

        print()
        print(f"{name}:")

        counts = labels.value_counts()

        for value, label in [
            (-1, "SELL"),
            (0, "NO TRADE"),
            (1, "BUY"),
        ]:

            count = int(
                counts.get(value, 0)
            )

            percentage = (
                count / len(labels) * 100
            )

            print(
                f"{label:10s}: "
                f"{count:4d} "
                f"({percentage:6.2f}%)"
            )

    # ---------------------------------------------------------
    # BASELINE
    # ---------------------------------------------------------

    print_header("NO TRADE BASELINE")

    baseline_validation = [0] * len(
        y_validation
    )

    baseline_test = [0] * len(
        y_test
    )

    evaluate_model(
        "VALIDATION BASELINE",
        y_validation,
        baseline_validation,
    )

    evaluate_model(
        "TEST BASELINE",
        y_test,
        baseline_test,
    )

    # ---------------------------------------------------------
    # RANDOM FOREST
    # ---------------------------------------------------------

    print_header("CREATING RANDOM FOREST")

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print(model)

    # ---------------------------------------------------------
    # TRAIN
    # ---------------------------------------------------------

    print_header("TRAINING")

    model.fit(
        X_train,
        y_train,
    )

    print("Training complete.")

    # ---------------------------------------------------------
    # PREDICTIONS
    # ---------------------------------------------------------

    train_prediction = model.predict(
        X_train
    )

    validation_prediction = model.predict(
        X_validation
    )

    test_prediction = model.predict(
        X_test
    )

    # ---------------------------------------------------------
    # EVALUATION
    # ---------------------------------------------------------

    evaluate_model(
        "TRAINING RESULTS",
        y_train,
        train_prediction,
    )

    evaluate_model(
        "VALIDATION RESULTS",
        y_validation,
        validation_prediction,
    )

    evaluate_model(
        "UNSEEN TEST RESULTS",
        y_test,
        test_prediction,
    )

    # ---------------------------------------------------------
    # FEATURE IMPORTANCE
    # ---------------------------------------------------------

    print_header("FEATURE IMPORTANCE")

    importance = pd.DataFrame(
        {
            "Feature":
                INTRADAY_FEATURE_COLUMNS,
            "Importance":
                model.feature_importances_,
        }
    )

    importance = importance.sort_values(
        "Importance",
        ascending=False,
    )

    print(
        importance.to_string(
            index=False,
            formatters={
                "Importance":
                    "{:.6f}".format
            },
        )
    )

    # ---------------------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------------------

    train_accuracy = accuracy_score(
        y_train,
        train_prediction,
    )

    validation_accuracy = accuracy_score(
        y_validation,
        validation_prediction,
    )

    test_accuracy = accuracy_score(
        y_test,
        test_prediction,
    )

    train_f1 = f1_score(
        y_train,
        train_prediction,
        average="macro",
        zero_division=0,
    )

    validation_f1 = f1_score(
        y_validation,
        validation_prediction,
        average="macro",
        zero_division=0,
    )

    test_f1 = f1_score(
        y_test,
        test_prediction,
        average="macro",
        zero_division=0,
    )

    print()
    print("#" * 70)
    print("FINAL SUMMARY")
    print("#" * 70)

    print()
    print(
        f"Train accuracy  : "
        f"{train_accuracy:.4f}"
    )

    print(
        f"Validation acc. : "
        f"{validation_accuracy:.4f}"
    )

    print(
        f"Test accuracy   : "
        f"{test_accuracy:.4f}"
    )

    print()
    print(
        f"Train Macro F1  : "
        f"{train_f1:.4f}"
    )

    print(
        f"Validation F1   : "
        f"{validation_f1:.4f}"
    )

    print(
        f"Test Macro F1   : "
        f"{test_f1:.4f}"
    )

    print()
    print("Classes:")
    print("-1 = SELL")
    print(" 0 = NO TRADE")
    print(" 1 = BUY")

    print()
    print("#" * 70)
    print("MODEL V2 TEST COMPLETE")
    print("#" * 70)


if __name__ == "__main__":
    main()