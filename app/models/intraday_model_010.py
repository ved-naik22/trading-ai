"""
Intraday Random Forest Model
0.10% Target Threshold

Classes:
    -1 = SELL
     0 = NO TRADE
     1 = BUY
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
from app.models.intraday_features import create_intraday_model_dataset


# ============================================================
# SETTINGS
# ============================================================

SYMBOL = "HDFCBANK.NS"

INTERVAL = "5m"
PERIOD = "1mo"

# 0.10% movement
THRESHOLD = 0.0010

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_STATE = 42


# ============================================================
# RANDOM FOREST MODEL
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
# LOAD DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("LOADING INTRADAY DATA")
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
        raise ValueError("No market data received.")

    print()
    print(f"Raw candles: {len(data)}")

    print()
    print("Data range:")
    print(f"Start: {data.index.min()}")
    print(f"End  : {data.index.max()}")

    return data


# ============================================================
# PREPARE DATASET
# ============================================================

def prepare_dataset(data):

    print()
    print("=" * 70)
    print("PREPARING DATASET")
    print("=" * 70)

    # Add technical indicators
    technical_data = add_technical_indicators(
        data.copy()
    )

    print(
        f"Rows after indicators: "
        f"{len(technical_data)}"
    )

    print(
        f"Columns: "
        f"{len(technical_data.columns)}"
    )

    # Create ML dataset
    dataset = create_intraday_model_dataset(
        technical_data,
        threshold=THRESHOLD,
    )

    print(
        f"Usable ML rows: "
        f"{len(dataset)}"
    )

    if dataset.empty:
        raise ValueError(
            "ML dataset is empty."
        )

    return technical_data, dataset


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def chronological_split(dataset):

    print()
    print("=" * 70)
    print("CHRONOLOGICAL DATA SPLIT")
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

    print(f"Total rows      : {total_rows}")
    print(f"Training rows   : {len(train_data)}")
    print(f"Validation rows : {len(validation_data)}")
    print(f"Test rows       : {len(test_data)}")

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

def print_class_distribution(
    name,
    data,
):

    print()
    print(f"{name} class distribution:")

    counts = (
        data["Target"]
        .value_counts()
        .sort_index()
    )

    labels = {
        -1: "SELL",
        0: "NO TRADE",
        1: "BUY",
    }

    total = len(data)

    for class_value in [-1, 0, 1]:

        count = counts.get(
            class_value,
            0,
        )

        percentage = (
            count / total * 100
            if total > 0
            else 0
        )

        print(
            f"{labels[class_value]:10s} : "
            f"{count:4d} "
            f"({percentage:6.2f}%)"
        )


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(
    train_data,
    validation_data,
    test_data,
):

    feature_columns = [
        column
        for column in train_data.columns
        if column != "Target"
    ]

    X_train = train_data[
        feature_columns
    ]

    y_train = train_data[
        "Target"
    ]

    X_validation = validation_data[
        feature_columns
    ]

    y_validation = validation_data[
        "Target"
    ]

    X_test = test_data[
        feature_columns
    ]

    y_test = test_data[
        "Target"
    ]

    print()
    print("=" * 70)
    print("FEATURE INFORMATION")
    print("=" * 70)

    print(
        f"Number of features: "
        f"{len(feature_columns)}"
    )

    print()
    print("Features:")

    for i, feature in enumerate(
        feature_columns,
        start=1,
    ):
        print(
            f"{i:2d}. {feature}"
        )

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
        feature_columns,
    )


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    model,
    X,
    y,
    dataset_name,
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
        f"{dataset_name.upper()} RESULTS"
    )
    print("=" * 70)

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Macro F1 : {macro_f1:.4f}"
    )

    print()
    print("Classification Report:")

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

    for class_value in [-1, 0, 1]:

        count = prediction_counts.get(
            class_value,
            0,
        )

        print(
            f"{labels[class_value]:10s}: "
            f"{count}"
        )

    return predictions


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def print_feature_importance(
    model,
    feature_columns,
):

    print()
    print("=" * 70)
    print("FEATURE IMPORTANCE")
    print("=" * 70)

    importance = pd.DataFrame(
        {
            "Feature": feature_columns,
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
    print("INTRADAY RANDOM FOREST MODEL")
    print("HDFCBANK - 5 MINUTE DATA")
    print("#" * 70)

    print()
    print(
        f"Target threshold: "
        f"{THRESHOLD * 100:.2f}%"
    )

    # --------------------------------------------------------
    # STEP 1: LOAD DATA
    # --------------------------------------------------------

    raw_data = load_data()

    # --------------------------------------------------------
    # STEP 2: PREPARE DATA
    # --------------------------------------------------------

    technical_data, dataset = (
        prepare_dataset(
            raw_data
        )
    )

    # --------------------------------------------------------
    # STEP 3: SPLIT DATA
    # --------------------------------------------------------

    (
        train_data,
        validation_data,
        test_data,
    ) = chronological_split(
        dataset
    )

    # --------------------------------------------------------
    # STEP 4: CLASS DISTRIBUTION
    # --------------------------------------------------------

    print_class_distribution(
        "Training",
        train_data,
    )

    print_class_distribution(
        "Validation",
        validation_data,
    )

    print_class_distribution(
        "Test",
        test_data,
    )

    # --------------------------------------------------------
    # STEP 5: FEATURES
    # --------------------------------------------------------

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
        feature_columns,
    ) = prepare_features(
        train_data,
        validation_data,
        test_data,
    )

    # --------------------------------------------------------
    # STEP 6: CREATE MODEL
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("CREATING RANDOM FOREST")
    print("=" * 70)

    model = create_model()

    print(model)

    # --------------------------------------------------------
    # STEP 7: TRAIN
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TRAINING MODEL")
    print("=" * 70)

    model.fit(
        X_train,
        y_train,
    )

    print(
        "Training complete."
    )

    # --------------------------------------------------------
    # STEP 8: TRAINING RESULTS
    # --------------------------------------------------------

    train_predictions = (
        evaluate_model(
            model,
            X_train,
            y_train,
            "Training",
        )
    )

    # --------------------------------------------------------
    # STEP 9: VALIDATION RESULTS
    # --------------------------------------------------------

    validation_predictions = (
        evaluate_model(
            model,
            X_validation,
            y_validation,
            "Validation",
        )
    )

    # --------------------------------------------------------
    # STEP 10: TEST RESULTS
    # --------------------------------------------------------

    test_predictions = (
        evaluate_model(
            model,
            X_test,
            y_test,
            "Unseen Test",
        )
    )

    # --------------------------------------------------------
    # STEP 11: FEATURE IMPORTANCE
    # --------------------------------------------------------

    print_feature_importance(
        model,
        feature_columns,
    )

    # --------------------------------------------------------
    # STEP 12: FINAL SUMMARY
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
        f"Threshold       : "
        f"{THRESHOLD * 100:.2f}%"
    )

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
    print("Class meanings:")
    print("-1 = SELL")
    print(" 0 = NO TRADE")
    print(" 1 = BUY")

    print()
    print("#" * 70)
    print("MODEL TEST COMPLETE")
    print("#" * 70)


if __name__ == "__main__":
    main()