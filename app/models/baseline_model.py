import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


FEATURE_COLUMNS = [
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "ATR_14",
    "ATR_Percent",
    "BB_Width",
    "BB_Position",
    "ROC_10",
    "Return_1D",
    "Return_5D",
    "Return_20D",
    "Volatility_20D",
    "Volume_Ratio",
    "Price_vs_SMA20",
    "Price_vs_SMA50",
    "Price_vs_SMA200",
    "Price_vs_EMA20",
    "EMA9_vs_EMA20",
    "EMA20_vs_EMA50",
    "SMA50_vs_SMA200",
]


def prepare_market_data():

    from app.data.market_data import get_historical_data
    from app.analysis.indicators import add_technical_indicators

    market_data = get_historical_data(
        symbol="HDFCBANK.NS",
        period="5y",
        interval="1d",
    )

    return add_technical_indicators(market_data)


def chronological_split(
    data,
    train_ratio=0.70,
    validation_ratio=0.15,
):

    total_rows = len(data)

    train_end = int(
        total_rows * train_ratio
    )

    validation_end = int(
        total_rows *
        (train_ratio + validation_ratio)
    )

    train = data.iloc[:train_end].copy()
    validation = data.iloc[
        train_end:validation_end
    ].copy()
    test = data.iloc[
        validation_end:
    ].copy()

    # Prevent cross-period target leakage.
    train = train.iloc[:-1].copy()
    validation = validation.iloc[:-1].copy()

    return train, validation, test


def calculate_training_threshold(
    training_data,
):

    next_close = training_data["Close"].shift(-1)

    next_return = (
        next_close /
        training_data["Close"]
    ) - 1

    absolute_returns = (
        next_return
        .dropna()
        .abs()
    )

    return float(
        absolute_returns.quantile(0.75)
    )


def create_fixed_target_dataset(
    data,
    threshold,
):

    df = data.copy()

    next_close = df["Close"].shift(-1)

    next_return = (
        next_close /
        df["Close"]
    ) - 1

    target = pd.Series(
        0,
        index=df.index,
        dtype="Int64",
    )

    target[
        next_return > threshold
    ] = 1

    target[
        next_return < -threshold
    ] = -1

    target[
        next_return.isna()
    ] = pd.NA

    dataset = df[
        FEATURE_COLUMNS
    ].copy()

    dataset["Target"] = target

    dataset = dataset.dropna()

    return dataset


def evaluate_model(
    model,
    dataset,
    name,
):

    X = dataset[
        FEATURE_COLUMNS
    ]

    y = dataset[
        "Target"
    ]

    predictions = model.predict(X)

    accuracy = accuracy_score(
        y,
        predictions,
    )

    precision = precision_score(
        y,
        predictions,
        labels=[-1, 0, 1],
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        y,
        predictions,
        labels=[-1, 0, 1],
        average="macro",
        zero_division=0,
    )

    f1 = f1_score(
        y,
        predictions,
        labels=[-1, 0, 1],
        average="macro",
        zero_division=0,
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[-1, 0, 1],
    )

    print(
        f"\n{name}"
    )

    print("-" * 45)

    print(
        f"Rows:       {len(dataset)}"
    )

    print(
        f"Accuracy:   {accuracy:.4f}"
    )

    print(
        f"Precision:  {precision:.4f}"
    )

    print(
        f"Recall:     {recall:.4f}"
    )

    print(
        f"F1 Score:   {f1:.4f}"
    )

    print(
        "\nActual class distribution:"
    )

    print(
        y.value_counts()
        .sort_index()
    )

    print(
        "\nPredicted class distribution:"
    )

    print(
        pd.Series(predictions)
        .value_counts()
        .sort_index()
    )

    print(
        "\nConfusion Matrix"
    )

    print(
        "(rows = actual, columns = predicted)"
    )

    print(
        "Classes: [-1 = DOWN, "
        "0 = NO TRADE, 1 = UP]"
    )

    print(matrix)


def main():

    print(
        "Preparing market data..."
    )

    market_data = (
        prepare_market_data()
    )

    print(
        f"Total market rows: "
        f"{len(market_data)}"
    )

    print(
        "\nChronological split..."
    )

    (
        train_raw,
        validation_raw,
        test_raw,
    ) = chronological_split(
        market_data
    )

    print(
        f"Training:   "
        f"{len(train_raw)} rows"
    )

    print(
        f"Validation: "
        f"{len(validation_raw)} rows"
    )

    print(
        f"Test:       "
        f"{len(test_raw)} rows"
    )

    print(
        "\nCalculating threshold "
        "from training data only..."
    )

    threshold = (
        calculate_training_threshold(
            train_raw
        )
    )

    print(
        f"Training-derived threshold: "
        f"{threshold:.6f}"
    )

    print(
        f"Training-derived threshold: "
        f"{threshold * 100:.3f}%"
    )

    print(
        "\nCreating datasets..."
    )

    train = create_fixed_target_dataset(
        train_raw,
        threshold,
    )

    validation = create_fixed_target_dataset(
        validation_raw,
        threshold,
    )

    test = create_fixed_target_dataset(
        test_raw,
        threshold,
    )

    print(
        "\nClass distribution:"
    )

    print("\nTraining:")

    print(
        train["Target"]
        .value_counts()
        .sort_index()
    )

    print("\nValidation:")

    print(
        validation["Target"]
        .value_counts()
        .sort_index()
    )

    print("\nTest:")

    print(
        test["Target"]
        .value_counts()
        .sort_index()
    )

    print(
        "\nTraining Random Forest..."
    )

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train[FEATURE_COLUMNS],
        train["Target"],
    )

    evaluate_model(
        model,
        train,
        "TRAINING RESULTS",
    )

    evaluate_model(
        model,
        validation,
        "VALIDATION RESULTS",
    )

    evaluate_model(
        model,
        test,
        "UNSEEN TEST RESULTS",
    )

    print(
        "\nTOP FEATURE IMPORTANCE"
    )

    print("-" * 45)

    importance = pd.Series(
        model.feature_importances_,
        index=FEATURE_COLUMNS,
    )

    print(
        importance
        .sort_values(ascending=False)
        .head(15)
        .to_string()
    )


if __name__ == "__main__":
    main()
