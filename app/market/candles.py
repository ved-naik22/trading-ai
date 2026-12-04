"""
Intraday OHLCV candle data for the Trading AI application.

Supported intervals:
    3m: aggregated from 1-minute candles
    5m: retrieved directly from Yahoo Finance
    15m: retrieved directly from Yahoo Finance

This module supplies chart data only. It does not generate trading signals.
"""

from typing import Any

import pandas as pd
import yfinance as yf


SUPPORTED_INTERVALS = {"3m", "5m", "15m"}

# Yahoo Finance generally restricts 1-minute data to a short recent window.
# A conservative period is used to reduce the chance of requesting
# unavailable historical data.
DOWNLOAD_SETTINGS = {
    "3m": {
        "interval": "1m",
        "period": "5d",
    },
    "5m": {
        "interval": "5m",
        "period": "30d",
    },
    "15m": {
        "interval": "15m",
        "period": "30d",
    },
}


def _normalize_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance's possible MultiIndex column format."""

    if data.empty:
        return data

    if isinstance(data.columns, pd.MultiIndex):
        # yfinance may return columns such as:
        # ('Close', 'HDFCBANK.NS')
        # Keep the OHLCV field names.
        data.columns = [
            str(column[0])
            for column in data.columns
        ]

    data.columns = [str(column) for column in data.columns]

    required = ["Open", "High", "Low", "Close", "Volume"]

    missing = [
        column
        for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Market data is missing required columns: {missing}"
        )

    return data[required].copy()


def _aggregate_three_minute(data: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate 1-minute candles into 3-minute candles.

    A candle is retained only when all three expected one-minute
    observations are present. This avoids treating incomplete candles
    as complete 3-minute candles.
    """

    if data.empty:
        return data

    data = data.sort_index()

    aggregated = data.resample(
        "3min",
        origin="start_day",
        label="left",
        closed="left",
    ).agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )

    counts = data["Close"].resample(
        "3min",
        origin="start_day",
        label="left",
        closed="left",
    ).count()

    # Only keep full three-minute groups.
    aggregated = aggregated.loc[counts == 3]

    return aggregated.dropna(
        subset=["Open", "High", "Low", "Close"]
    )


def _number(value: Any) -> float:
    """Convert a market-data value to a JSON-safe Python float."""

    result = float(value)

    if not pd.notna(result):
        raise ValueError("Market data contains an invalid numeric value.")

    return result


def get_candles(
    ticker: str,
    interval: str,
    limit: int = 120,
) -> dict[str, Any]:
    """
    Retrieve recent candles for a ticker.

    Parameters
    ----------
    ticker:
        Yahoo Finance ticker, such as HDFCBANK.NS.
    interval:
        One of 3m, 5m, or 15m.
    limit:
        Maximum number of returned candles.

    Returns
    -------
    Dictionary containing timestamped OHLCV candle records.
    """

    if interval not in SUPPORTED_INTERVALS:
        raise ValueError(
            f"Unsupported interval '{interval}'. "
            f"Choose from {sorted(SUPPORTED_INTERVALS)}."
        )

    if not 1 <= limit <= 300:
        raise ValueError("Limit must be between 1 and 300.")

    settings = DOWNLOAD_SETTINGS[interval]

    data = yf.download(
        ticker,
        period=settings["period"],
        interval=settings["interval"],
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if data is None or data.empty:
        raise RuntimeError(
            f"No {settings['interval']} market data is currently "
            f"available for {ticker}. Try again later or choose "
            "another timeframe."
        )

    data = _normalize_columns(data)

    data = data.dropna(
        subset=["Open", "High", "Low", "Close"]
    ).sort_index()

    if interval == "3m":
        data = _aggregate_three_minute(data)

    if data.empty:
        raise RuntimeError(
            f"No complete {interval} candles are available for {ticker}."
        )

    # Calculate indicators on the available candles.
    data["EMA_9"] = data["Close"].ewm(
        span=9,
        adjust=False,
    ).mean()

    data["EMA_20"] = data["Close"].ewm(
        span=20,
        adjust=False,
    ).mean()

    data = data.tail(limit)

    candles = []

    for timestamp, row in data.iterrows():
        timestamp_value = pd.Timestamp(timestamp)

        if timestamp_value.tzinfo is None:
            # yfinance normally supplies timezone-aware timestamps.
            # If not, do not falsely label the timestamp as UTC.
            timestamp_text = timestamp_value.isoformat()
        else:
            timestamp_text = timestamp_value.isoformat()

        candles.append(
            {
                "time": timestamp_text,
                "open": _number(row["Open"]),
                "high": _number(row["High"]),
                "low": _number(row["Low"]),
                "close": _number(row["Close"]),
                "volume": _number(row["Volume"]),
                "ema9": _number(row["EMA_9"]),
                "ema20": _number(row["EMA_20"]),
            }
        )

    return {
        "success": True,
        "symbol": ticker,
        "interval": interval,
        "count": len(candles),
        "data_source": "Yahoo Finance",
        "data_note": (
            "Intraday data may be delayed, incomplete, or unavailable. "
            "The latest candle may still be forming. Chart data is "
            "separate from the existing hourly AI prediction model."
        ),
        "candles": candles,
    }