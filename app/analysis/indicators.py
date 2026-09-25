import pandas as pd

from ta.momentum import RSIIndicator, ROCIndicator
from ta.trend import (
    EMAIndicator,
    SMAIndicator,
    MACD,
)
from ta.volatility import (
    AverageTrueRange,
    BollingerBands,
)
from ta.volume import (
    OnBalanceVolumeIndicator,
)


def add_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical-analysis features to OHLCV market data.

    Required columns:
        Open, High, Low, Close, Volume

    Returns:
        DataFrame containing the original market data plus
        technical indicators.
    """

    df = data.copy()

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # ---------------------------------------------------------
    # Moving averages
    # ---------------------------------------------------------

    df["SMA_20"] = SMAIndicator(
        close=df["Close"],
        window=20,
    ).sma_indicator()

    df["SMA_50"] = SMAIndicator(
        close=df["Close"],
        window=50,
    ).sma_indicator()

    df["SMA_200"] = SMAIndicator(
        close=df["Close"],
        window=200,
    ).sma_indicator()

    df["EMA_9"] = EMAIndicator(
        close=df["Close"],
        window=9,
    ).ema_indicator()

    df["EMA_20"] = EMAIndicator(
        close=df["Close"],
        window=20,
    ).ema_indicator()

    df["EMA_50"] = EMAIndicator(
        close=df["Close"],
        window=50,
    ).ema_indicator()

    # ---------------------------------------------------------
    # RSI
    # ---------------------------------------------------------

    df["RSI_14"] = RSIIndicator(
        close=df["Close"],
        window=14,
    ).rsi()

    # ---------------------------------------------------------
    # MACD
    # ---------------------------------------------------------

    macd = MACD(
        close=df["Close"],
        window_fast=12,
        window_slow=26,
        window_sign=9,
    )

    df["MACD"] = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Histogram"] = macd.macd_diff()

    # ---------------------------------------------------------
    # ATR
    # ---------------------------------------------------------

    atr = AverageTrueRange(
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        window=14,
    )

    df["ATR_14"] = atr.average_true_range()

    # ATR as percentage of price
    df["ATR_Percent"] = (
        df["ATR_14"] / df["Close"]
    ) * 100

    # ---------------------------------------------------------
    # Bollinger Bands
    # ---------------------------------------------------------

    bollinger = BollingerBands(
        close=df["Close"],
        window=20,
        window_dev=2,
    )

    df["BB_Middle"] = bollinger.bollinger_mavg()
    df["BB_Upper"] = bollinger.bollinger_hband()
    df["BB_Lower"] = bollinger.bollinger_lband()

    df["BB_Width"] = (
        df["BB_Upper"] - df["BB_Lower"]
    ) / df["BB_Middle"]

    # Position of price inside the Bollinger Bands
    df["BB_Position"] = (
        (df["Close"] - df["BB_Lower"])
        / (df["BB_Upper"] - df["BB_Lower"])
    )

    # ---------------------------------------------------------
    # Momentum
    # ---------------------------------------------------------

    roc = ROCIndicator(
        close=df["Close"],
        window=10,
    )

    df["ROC_10"] = roc.roc()

    # ---------------------------------------------------------
    # Daily returns
    # ---------------------------------------------------------

    df["Return_1D"] = df["Close"].pct_change()

    df["Return_5D"] = (
        df["Close"].pct_change(periods=5)
    )

    df["Return_20D"] = (
        df["Close"].pct_change(periods=20)
    )

    # ---------------------------------------------------------
    # Volatility
    # ---------------------------------------------------------

    df["Volatility_20D"] = (
        df["Return_1D"]
        .rolling(window=20)
        .std()
        * (252 ** 0.5)
    )

    # ---------------------------------------------------------
    # Volume indicators
    # ---------------------------------------------------------

    df["Volume_SMA_20"] = (
        df["Volume"]
        .rolling(window=20)
        .mean()
    )

    df["Volume_Ratio"] = (
        df["Volume"] / df["Volume_SMA_20"]
    )

    obv = OnBalanceVolumeIndicator(
        close=df["Close"],
        volume=df["Volume"],
    )

    df["OBV"] = obv.on_balance_volume()

    # ---------------------------------------------------------
    # Price relationships
    # ---------------------------------------------------------

    df["Price_vs_SMA20"] = (
        df["Close"] / df["SMA_20"]
    )

    df["Price_vs_SMA50"] = (
        df["Close"] / df["SMA_50"]
    )

    df["Price_vs_SMA200"] = (
        df["Close"] / df["SMA_200"]
    )

    df["Price_vs_EMA20"] = (
        df["Close"] / df["EMA_20"]
    )

    # ---------------------------------------------------------
    # Trend relationships
    # ---------------------------------------------------------

    df["EMA9_vs_EMA20"] = (
        df["EMA_9"] / df["EMA_20"]
    )

    df["EMA20_vs_EMA50"] = (
        df["EMA_20"] / df["EMA_50"]
    )

    df["SMA50_vs_SMA200"] = (
        df["SMA_50"] / df["SMA_200"]
    )

    return df


if __name__ == "__main__":
    from app.data.market_data import get_historical_data

    symbol = "HDFCBANK.NS"

    market_data = get_historical_data(
        symbol=symbol,
        period="1y",
        interval="1d",
    )

    analysis_data = add_technical_indicators(
        market_data
    )

    print("\nTechnical-analysis dataset:")
    print(analysis_data.tail())

    print("\nColumns:")
    for column in analysis_data.columns:
        print(column)

    print("\nLatest indicator values:")
    print(
        analysis_data[
            [
                "Close",
                "SMA_20",
                "SMA_50",
                "SMA_200",
                "EMA_20",
                "RSI_14",
                "MACD",
                "MACD_Signal",
                "ATR_14",
                "ATR_Percent",
                "BB_Position",
                "Volume_Ratio",
                "Volatility_20D",
            ]
        ].tail(1)
    )