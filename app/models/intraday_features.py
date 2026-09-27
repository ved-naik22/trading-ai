import pandas as pd


# Features specifically intended for 5-minute/intraday trading.
#
# IMPORTANT:
# These are calculated from 5-minute candles.
# Therefore, Return_1D, Return_5D, etc. from the existing daily
# feature module are deliberately NOT reused here.

INTRADAY_FEATURE_COLUMNS = [
    # Momentum
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "ROC_10",

    # Volatility
    "ATR_14",
    "ATR_Percent",
    "BB_Width",
    "BB_Position",
    "Volatility_20D",

    # Volume
    "Volume_Ratio",
    "OBV",

    # Price relative to moving averages
    "Price_vs_SMA20",
    "Price_vs_SMA50",
    "Price_vs_SMA200",
    "Price_vs_EMA20",

    # EMA relationships
    "EMA9_vs_EMA20",
    "EMA20_vs_EMA50",

    # SMA relationship
    "SMA50_vs_SMA200",
]


def create_intraday_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Extract the feature columns used by the intraday model.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing OHLCV data plus technical indicators.

    Returns
    -------
    pd.DataFrame
        Intraday feature dataset.
    """

    missing_columns = [
        column
        for column in INTRADAY_FEATURE_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing intraday feature columns: {missing_columns}"
        )

    features = data[INTRADAY_FEATURE_COLUMNS].copy()

    return features


def create_next_candle_return(data: pd.DataFrame) -> pd.Series:
    """
    Calculate the return of the next 5-minute candle.

    Example:

        Current Close = 735
        Next Close    = 736

        Return = (736 / 735) - 1

    The final row has no future candle, so its target is NaN.
    """

    if "Close" not in data.columns:
        raise ValueError("Close column is required.")

    next_close = data["Close"].shift(-1)

    next_candle_return = (
        next_close / data["Close"]
    ) - 1

    return next_candle_return


def create_intraday_target(
    data: pd.DataFrame,
    threshold: float,
) -> pd.Series:
    """
    Create a 3-class intraday target.

    Classes:

        -1 = next candle moves down
         0 = next candle movement is small / no trade
         1 = next candle moves up

    Example with threshold = 0.002:

        return > +0.2%  ->  1
        return < -0.2%  -> -1
        otherwise       ->  0
    """

    if threshold <= 0:
        raise ValueError(
            "Threshold must be greater than zero."
        )

    next_candle_return = create_next_candle_return(data)

    target = pd.Series(
        0,
        index=data.index,
        dtype="Int64",
    )

    target[
        next_candle_return > threshold
    ] = 1

    target[
        next_candle_return < -threshold
    ] = -1

    # The final candle has no known future candle.
    target[
        next_candle_return.isna()
    ] = pd.NA

    return target


def create_intraday_model_dataset(
    data: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """
    Create the complete dataset used to train the
    intraday classification model.
    """

    features = create_intraday_features(data)

    target = create_intraday_target(
        data,
        threshold,
    )

    dataset = features.copy()

    dataset["Target"] = target

    # Remove rows where indicators are not yet available
    # and the final row where the future target is unknown.
    dataset = dataset.dropna()

    return dataset


if __name__ == "__main__":
    print("=" * 60)
    print("TRADING AI - INTRADAY FEATURE MODULE")
    print("=" * 60)
    print()

    print("Intraday features:")
    for number, feature in enumerate(
        INTRADAY_FEATURE_COLUMNS,
        start=1,
    ):
        print(f"{number:2}. {feature}")

    print()
    print(
        f"Total features: "
        f"{len(INTRADAY_FEATURE_COLUMNS)}"
    )