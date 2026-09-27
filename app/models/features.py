import pandas as pd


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


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare model features from technical-analysis data.
    """

    df = data.copy()

    missing_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    return df[FEATURE_COLUMNS].copy()


def create_next_day_return(data: pd.DataFrame) -> pd.Series:
    """
    Create the next trading day's return.
    """

    if "Close" not in data.columns:
        raise ValueError("Close column is required.")

    next_close = data["Close"].shift(-1)

    next_day_return = (
        next_close / data["Close"]
    ) - 1

    return next_day_return


def create_trading_target(
    data: pd.DataFrame,
    threshold: float,
) -> pd.Series:
    """
    Create a three-class trading target.

    1  = meaningful upward movement
    0  = no-trade / insignificant movement
    -1 = meaningful downward movement
    """

    if threshold <= 0:
        raise ValueError(
            "Threshold must be greater than zero."
        )

    next_day_return = create_next_day_return(data)

    target = pd.Series(
        0,
        index=data.index,
        dtype="Int64",
    )

    target[next_day_return > threshold] = 1
    target[next_day_return < -threshold] = -1

    target[next_day_return.isna()] = pd.NA

    return target


def create_model_dataset(
    data: pd.DataFrame,
    threshold: float | None = None,
) -> pd.DataFrame:
    """
    Create the model dataset.

    If threshold is supplied:
        1  = UP
        0  = NO TRADE
        -1 = DOWN

    If threshold is None:
        the original binary target is used.
    """

    features = create_features(data)

    dataset = features.copy()

    if threshold is not None:

        dataset["Target"] = create_trading_target(
            data,
            threshold,
        )

    else:

        if "Close" not in data.columns:
            raise ValueError("Close column is required.")

        next_close = data["Close"].shift(-1)

        target = (
            next_close > data["Close"]
        ).astype("Int64")

        target.iloc[-1] = pd.NA

        dataset["Target"] = target

    dataset = dataset.dropna()

    return dataset


if __name__ == "__main__":

    from app.data.market_data import get_historical_data
    from app.analysis.indicators import add_technical_indicators

    symbol = "HDFCBANK.NS"

    market_data = get_historical_data(
        symbol=symbol,
        period="2y",
        interval="1d",
    )

    analysis_data = add_technical_indicators(
        market_data
    )

    test_threshold = 0.01

    model_data = create_model_dataset(
        analysis_data,
        threshold=test_threshold,
    )

    print("\nModel dataset:")
    print(model_data.tail())

    print("\nDataset shape:")
    print(model_data.shape)

    print("\nTarget distribution:")
    print(
        model_data["Target"]
        .value_counts()
        .sort_index()
    )

    print("\nTarget percentages:")
    print(
        model_data["Target"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .sort_index()
    )

    print("\nFeature columns:")
    for column in FEATURE_COLUMNS:
        print(column)
