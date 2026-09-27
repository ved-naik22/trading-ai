"""
Intraday Trade Outcome Model

Uses:
    HDFCBANK 5-minute data

Trade outcome:

    -1 = SELL
     0 = NO TRADE
     1 = BUY

Target definition:

    Entry:
        Next candle OPEN

    Look-ahead:
        6 candles = 30 minutes

    BUY:
        +0.30% reached before -0.20%

    SELL:
        -0.30% reached before +0.20%

    NO TRADE:
        Neither level reached.

IMPORTANT:
This is a research model.
It is NOT a live trading system.
"""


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

from app.models.intraday_trade_target import (
    create_trade_target,
)


# ============================================================
# SETTINGS
# ============================================================

SYMBOL = "HDFCBANK.NS"

INTERVAL = "5m"
PERIOD = "1mo"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_STATE = 42


# ============================================================
# FEATURES
# ============================================================

FEATURE_COLUMNS = [
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "ROC_10",
    "ATR_14",
    "ATR_Percent",
    "BB_Width",
    "BB_Position",
    "Volatility_20D",
    "Volume_Ratio",
    "OBV",
    "Price_vs_SMA20",
    "Price_vs_SMA50",
    "Price_vs_SMA200",
    "Price_vs_EMA20",
    "EMA9_vs_EMA20",
    "EMA20_vs_EMA50",
    "SMA50_vs_SMA200",
]


# ============================================================
# MODEL
# ============================================================

def create_model():

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return model


# ============================================================
# LOAD AND PREPARE DATA
# ============================================================

def load_dataset():

    print("=" * 70)
    print("LOADING DATA")
    print("=" * 70)

    print(f"Symbol   : {SYMBOL}")
    print(f"Interval : {INTERVAL}")
    print(f"Period   : {PERIOD}")

    data = get_historical_data(
        SYMBOL,
        period=PERIOD,
        interval=INTERVAL,
    )

    if data.empty:
        raise ValueError(
            "No market data received."
        )

    print()
    print(
        f"Raw candles: {len(data)}"
    )

    print(
        f"Start: {data.index.min()}"
    )

    print(
        f"End  : {data.index.max()}"
    )

    # --------------------------------------------------------
    # Indicators
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("ADDING TECHNICAL INDICATORS")
    print("=" * 70)

    data = add_technical_indicators(
        data.copy()
    )

    print(
        f"Columns: {len(data.columns)}"
    )

    # --------------------------------------------------------
    # Trade outcome target
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("CREATING TRADE OUTCOME TARGET")
    print("=" * 70)

    data = create_trade_target(
        data
    )

    # --------------------------------------------------------
    # Keep only required columns
    # --------------------------------------------------------

    required_columns = (
        FEATURE_COLUMNS
        + ["Trade_Target"]
    )

    dataset = data[
        required_columns
    ].copy()

    # Remove missing rows
    dataset = dataset.dropna()

    print()
    print(
        f"Usable ML rows: "
        f"{len(dataset)}"
    )

    return dataset


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def split_dataset(dataset):

    print()
    print("=" * 70)
    print("CHRONOLOGICAL SPLIT")
    print("=" * 70)

    total_rows = len(dataset)

    train_end = int(
        total_rows * TRAIN_RATIO
    )

    validation_end = int(
        total_rows *
        (TRAIN_RATIO + VALIDATION_RATIO)
    )

    train_data = dataset.iloc[
        :train_end
    ].copy()

    validation_data = dataset.iloc[
        train_end:validation_end
    ].copy()

    test_data = dataset.iloc[
        validation_end:
    ].copy()

    print(
        f"Total rows      : {total_rows}"
    )

    print(
        f"Training rows   : {len(train_data)}"
    )

    print(
        f"Validation rows : {len(validation_data)}"
    )

    print(
        f"Test rows       : {len(test_data)}"
    )

    print()
    print("Training period:")

    print(
        f"{train_data.index.min()} "
        f"-> "
        f"{train_data.index.max()}"
    )

    print()
    print("Validation period:")

    print(
        f"{validation_data.index.min()} "
        f"-> "
        f"{validation_data.index.max()}"
    )

    print()
    print("Test period:")

    print(
        f"{test_data.index.min()} "
        f"-> "
        f"{test_data.index.max()}"
    )

    return (
        train_data,
        validation_data,
        test_data,
    )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def print_distribution(
    name,
    data,
):

    print()
    print(
        f"{name} class distribution:"
    )

    counts = (
        data["Trade_Target"]
        .value_counts()
        .sort_index()
    )

    labels = {
        -1: "SELL",
        0: "NO TRADE",
        1: "BUY",
    }

    total = len(data)

    for value in [-1, 0, 1]:

        count = counts.get(
            value,
            0,
        )

        percentage = (
            count / total * 100
            if total > 0
            else 0
        )

        print(
            f"{labels[value]:10s} : "
            f"{count:4d} "
            f"({percentage:6.2f}%)"
        )


# ============================================================
# EVALUATE
# ============================================================

def evaluate_model(
    model,
    X,
    y,
    name,
):

    predictions = model.predict(X)

    accuracy = accuracy_score(
        y,
        predictions,
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    print()
    print("=" * 70)
    print(
        f"{name.upper()} RESULTS"
    )
    print("=" * 70)

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Macro F1 : {macro_f1:.4f}"
    )

    print()
    print(
        classification_report(
            y,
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

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[-1, 0, 1],
    )

    matrix_df = pd.DataFrame(
        matrix,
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

    print(matrix_df)

    print()
    print("Prediction distribution:")

    prediction_counts = (
        pd.Series(predictions)
        .value_counts()
        .sort_index()
    )

    labels = {
        -1: "SELL",
        0: "NO TRADE",
        1: "BUY",
    }

    for value in [-1, 0, 1]:

        count = prediction_counts.get(
            value,
            0,
        )

        print(
            f"{labels[value]:10s}: "
            f"{count}"
        )

    return predictions


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def print_feature_importance(model):

    print()
    print("=" * 70)
    print("FEATURE IMPORTANCE")
    print("=" * 70)

    importance = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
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


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("#" * 70)
    print("INTRADAY TRADE OUTCOME RANDOM FOREST")
    print("HDFCBANK - 5 MINUTE DATA")
    print("#" * 70)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    dataset = load_dataset()

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    (
        train_data,
        validation_data,
        test_data,
    ) = split_dataset(
        dataset
    )

    # --------------------------------------------------------
    # Distribution
    # --------------------------------------------------------

    print_distribution(
        "Training",
        train_data,
    )

    print_distribution(
        "Validation",
        validation_data,
    )

    print_distribution(
        "Test",
        test_data,
    )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    X_train = train_data[
        FEATURE_COLUMNS
    ]

    y_train = train_data[
        "Trade_Target"
    ]

    X_validation = validation_data[
        FEATURE_COLUMNS
    ]

    y_validation = validation_data[
        "Trade_Target"
    ]

    X_test = test_data[
        FEATURE_COLUMNS
    ]

    y_test = test_data[
        "Trade_Target"
    ]

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("CREATING RANDOM FOREST")
    print("=" * 70)

    model = create_model()

    print(model)

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TRAINING")
    print("=" * 70)

    model.fit(
        X_train,
        y_train,
    )

    print(
        "Training complete."
    )

    # --------------------------------------------------------
    # Training results
    # --------------------------------------------------------

    train_predictions = evaluate_model(
        model,
        X_train,
        y_train,
        "Training",
    )

    # --------------------------------------------------------
    # Validation results
    # --------------------------------------------------------

    validation_predictions = evaluate_model(
        model,
        X_validation,
        y_validation,
        "Validation",
    )

    # --------------------------------------------------------
    # Test results
    # --------------------------------------------------------

    test_predictions = evaluate_model(
        model,
        X_test,
        y_test,
        "Unseen Test",
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    print_feature_importance(
        model
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    train_accuracy = accuracy_score(
        y_train,
        train_predictions,
    )

    validation_accuracy = accuracy_score(
        y_validation,
        validation_predictions,
    )

    test_accuracy = accuracy_score(
        y_test,
        test_predictions,
    )

    train_f1 = f1_score(
        y_train,
        train_predictions,
        average="macro",
        zero_division=0,
    )

    validation_f1 = f1_score(
        y_validation,
        validation_predictions,
        average="macro",
        zero_division=0,
    )

    test_f1 = f1_score(
        y_test,
        test_predictions,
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
    print("MODEL TEST COMPLETE")
    print("#" * 70)


if __name__ == "__main__":
    main()