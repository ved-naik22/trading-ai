import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from app.data.live_data import HistoricalDataProvider
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import (
    INTRADAY_FEATURE_COLUMNS,
    create_intraday_model_dataset,
)


SYMBOL = "HDFCBANK.NS"

# Experimental target:
# > +0.05% = BUY
# < -0.05% = SELL
# otherwise = NO TRADE
THRESHOLD = 0.0005


def load_dataset():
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

    return dataset


def chronological_split(dataset):
    total_rows = len(dataset)

    train_end = int(total_rows * 0.70)
    validation_end = int(total_rows * 0.85)

    train = dataset.iloc[:train_end].copy()

    validation = dataset.iloc[
        train_end:validation_end
    ].copy()

    test = dataset.iloc[
        validation_end:
    ].copy()

    return train, validation, test


def create_model():
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def evaluate_model(model, data, name):
    X = data[INTRADAY_FEATURE_COLUMNS]
    y = data["Target"].astype(int)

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
    print("=" * 60)
    print(f"{name} RESULTS")
    print("=" * 60)

    print(f"Rows       : {len(data)}")
    print(f"Accuracy   : {accuracy:.4f}")
    print(f"Macro F1   : {macro_f1:.4f}")

    print()
    print("CLASSIFICATION REPORT")
    print("-" * 60)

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

    print("CONFUSION MATRIX")
    print("-" * 60)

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
    print("PREDICTION DISTRIBUTION")
    print("-" * 60)

    prediction_counts = (
        pd.Series(predictions)
        .value_counts()
        .reindex(
            [-1, 0, 1],
            fill_value=0,
        )
    )

    print(
        prediction_counts.rename(
            {
                -1: "SELL",
                0: "NO TRADE",
                1: "BUY",
            }
        )
    )

    return predictions


def main():
    print("=" * 60)
    print("TRADING AI - FIRST INTRADAY RANDOM FOREST")
    print("=" * 60)
    print(f"Symbol: {SYMBOL}")
    print("Interval: 5 minutes")
    print(f"Target threshold: {THRESHOLD:.2%}")
    print()

    # ---------------------------------------------------------
    # Load data
    # ---------------------------------------------------------
    dataset = load_dataset()

    print(f"Total usable rows: {len(dataset)}")

    # ---------------------------------------------------------
    # Chronological split
    # ---------------------------------------------------------
    train, validation, test = chronological_split(
        dataset
    )

    print(f"Training rows   : {len(train)}")
    print(f"Validation rows : {len(validation)}")
    print(f"Test rows       : {len(test)}")

    # ---------------------------------------------------------
    # Training data
    # ---------------------------------------------------------
    X_train = train[INTRADAY_FEATURE_COLUMNS]
    y_train = train["Target"].astype(int)

    # ---------------------------------------------------------
    # Create and train model
    # ---------------------------------------------------------
    model = create_model()

    print()
    print("Training Random Forest...")

    model.fit(
        X_train,
        y_train,
    )

    print("Training complete.")

    # ---------------------------------------------------------
    # Evaluate
    # ---------------------------------------------------------
    evaluate_model(
        model,
        train,
        "TRAINING",
    )

    evaluate_model(
        model,
        validation,
        "VALIDATION",
    )

    evaluate_model(
        model,
        test,
        "UNSEEN TEST",
    )

    # ---------------------------------------------------------
    # Feature importance
    # ---------------------------------------------------------
    print()
    print("=" * 60)
    print("TOP FEATURE IMPORTANCE")
    print("=" * 60)

    importance = pd.Series(
        model.feature_importances_,
        index=INTRADAY_FEATURE_COLUMNS,
    ).sort_values(
        ascending=False
    )

    print(importance)

    print()
    print("=" * 60)
    print("INTRADAY MODEL TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()