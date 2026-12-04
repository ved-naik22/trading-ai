import pandas as pd
import numpy as np


PATTERN_COLUMNS = [
    "Doji",
    "Hammer",
    "Shooting_Star",
    "Bullish_Engulfing",
    "Bearish_Engulfing",
    "Morning_Star",
    "Evening_Star",
    "Inside_Bar",
    "Bullish_Bar",
    "Bearish_Bar",
    "Higher_High",
    "Higher_Low",
    "Lower_High",
    "Lower_Low",
    "Breakout_20",
    "Breakdown_20",
]


def add_candlestick_patterns(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    required = ["Open", "High", "Low", "Close"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # ---------------------------------------------------------
    # Candle structure
    # ---------------------------------------------------------

    body = (df["Close"] - df["Open"]).abs()

    candle_range = (df["High"] - df["Low"]).replace(0, np.nan)

    upper_wick = df["High"] - df[["Open", "Close"]].max(axis=1)
    lower_wick = df[["Open", "Close"]].min(axis=1) - df["Low"]

    # ---------------------------------------------------------
    # 1. Doji
    # Small body relative to candle range
    # ---------------------------------------------------------

    df["Doji"] = (
        (body <= candle_range * 0.10)
    ).astype(int)

    # ---------------------------------------------------------
    # 2. Hammer
    # Small body + long lower wick
    # ---------------------------------------------------------

    df["Hammer"] = (
        (lower_wick >= body * 2)
        & (upper_wick <= body)
        & (body <= candle_range * 0.40)
    ).astype(int)

    # ---------------------------------------------------------
    # 3. Shooting Star
    # Small body + long upper wick
    # ---------------------------------------------------------

    df["Shooting_Star"] = (
        (upper_wick >= body * 2)
        & (lower_wick <= body)
        & (body <= candle_range * 0.40)
    ).astype(int)

    # ---------------------------------------------------------
    # Previous candle
    # ---------------------------------------------------------

    prev_open = df["Open"].shift(1)
    prev_close = df["Close"].shift(1)

    current_bullish = df["Close"] > df["Open"]
    current_bearish = df["Close"] < df["Open"]

    previous_bullish = prev_close > prev_open
    previous_bearish = prev_close < prev_open

    # ---------------------------------------------------------
    # 4. Bullish Engulfing
    # ---------------------------------------------------------

    df["Bullish_Engulfing"] = (
        previous_bearish
        & current_bullish
        & (df["Open"] <= prev_close)
        & (df["Close"] >= prev_open)
    ).astype(int)

    # ---------------------------------------------------------
    # 5. Bearish Engulfing
    # ---------------------------------------------------------

    df["Bearish_Engulfing"] = (
        previous_bullish
        & current_bearish
        & (df["Open"] >= prev_close)
        & (df["Close"] <= prev_open)
    ).astype(int)

    # ---------------------------------------------------------
    # 6. Morning Star
    # Simplified 3-candle bullish reversal
    # ---------------------------------------------------------

    candle1_bearish = previous_bearish.shift(1)
    candle2_small = (
        body.shift(1) <= candle_range.shift(1) * 0.30
    )
    candle3_bullish = current_bullish

    midpoint_candle1 = (
        df["Open"].shift(2) + df["Close"].shift(2)
    ) / 2

    df["Morning_Star"] = (
        candle1_bearish
        & candle2_small
        & candle3_bullish
        & (df["Close"] > midpoint_candle1)
    ).astype(int)

    # ---------------------------------------------------------
    # 7. Evening Star
    # Simplified 3-candle bearish reversal
    # ---------------------------------------------------------

    candle1_bullish = previous_bullish.shift(1)
    candle3_bearish = current_bearish

    midpoint_candle1_bull = (
        df["Open"].shift(2) + df["Close"].shift(2)
    ) / 2

    df["Evening_Star"] = (
        candle1_bullish
        & candle2_small
        & candle3_bearish
        & (df["Close"] < midpoint_candle1_bull)
    ).astype(int)

    # ---------------------------------------------------------
    # 8. Inside Bar
    # Current candle completely inside previous candle
    # ---------------------------------------------------------

    df["Inside_Bar"] = (
        (df["High"] < df["High"].shift(1))
        & (df["Low"] > df["Low"].shift(1))
    ).astype(int)

    # ---------------------------------------------------------
    # 9. Strong bullish candle
    # ---------------------------------------------------------

    df["Bullish_Bar"] = (
        current_bullish
        & (body / candle_range > 0.60)
    ).astype(int)

    # ---------------------------------------------------------
    # 10. Strong bearish candle
    # ---------------------------------------------------------

    df["Bearish_Bar"] = (
        current_bearish
        & (body / candle_range > 0.60)
    ).astype(int)

    # ---------------------------------------------------------
    # Price-action structure
    # ---------------------------------------------------------

    df["Higher_High"] = (
        df["High"] > df["High"].shift(1)
    ).astype(int)

    df["Higher_Low"] = (
        df["Low"] > df["Low"].shift(1)
    ).astype(int)

    df["Lower_High"] = (
        df["High"] < df["High"].shift(1)
    ).astype(int)

    df["Lower_Low"] = (
        df["Low"] < df["Low"].shift(1)
    ).astype(int)

    # ---------------------------------------------------------
    # 20-candle breakout / breakdown
    # Shift prevents using the current candle in the reference
    # ---------------------------------------------------------

    previous_20_high = df["High"].rolling(20).max().shift(1)
    previous_20_low = df["Low"].rolling(20).min().shift(1)

    df["Breakout_20"] = (
        df["Close"] > previous_20_high
    ).astype(int)

    df["Breakdown_20"] = (
        df["Close"] < previous_20_low
    ).astype(int)

    return df


def get_pattern_summary(row: pd.Series) -> list[str]:
    active = []

    for pattern in PATTERN_COLUMNS:
        value = row.get(pattern, 0)

        if pd.notna(value) and value == 1:
            active.append(pattern)

    return active