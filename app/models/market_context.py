"""
Market-context data collector for Trading AI.

Uses Yahoo Finance as an exploratory source for selected global proxies and
India VIX where available. It does NOT claim to provide exchange-grade live
data. GIFT Nifty and advances/declines are intentionally reported as
unconfigured until a reliable timestamped provider is selected.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

# Yahoo Finance symbols are data-provider identifiers and may change.
MARKET_INSTRUMENTS = {
    "SP500": "^GSPC",
    "NASDAQ": "^IXIC",
    "DOW": "^DJI",
    "NIKKEI": "^N225",
    "HANG_SENG": "^HSI",
    "INDIA_VIX": "^INDIAVIX",
    "USD_INR": "INR=X",
    "BRENT_CRUDE": "BZ=F",
}

UNAVAILABLE_SOURCES = {
    "GIFT_NIFTY": (
        "No provider configured. Add a licensed, timestamped historical "
        "feed before using this as a model feature."
    ),
    "ADVANCES_DECLINES": (
        "No provider configured. Intraday breadth must be timestamped; "
        "do not use final end-of-day counts for earlier predictions."
    ),
}


def _fetch_history(ticker: str, period: str = "3mo") -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is required for market-context downloads.") from exc

    data = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if "Close" not in data.columns:
        return pd.DataFrame()
    return data[["Close"]].dropna().sort_index()


def _instrument_summary(ticker: str) -> dict[str, Any]:
    try:
        history = _fetch_history(ticker)
        if history.empty:
            return {
                "available": False,
                "ticker": ticker,
                "reason": "Provider returned no usable history.",
            }

        close = history["Close"].astype(float)
        latest = float(close.iloc[-1])
        previous = float(close.iloc[-2]) if len(close) >= 2 else None
        return_1d = (
            (latest / previous - 1.0) * 100.0
            if previous not in (None, 0.0)
            else None
        )
        return_5d = (
            (latest / float(close.iloc[-6]) - 1.0) * 100.0
            if len(close) >= 6 and float(close.iloc[-6]) != 0.0
            else None
        )
        return {
            "available": True,
            "ticker": ticker,
            "latest_close": latest,
            "observation_date": history.index[-1].isoformat(),
            "change_1d_percent": return_1d,
            "change_5d_percent": return_5d,
        }
    except Exception as exc:
        return {
            "available": False,
            "ticker": ticker,
            "reason": f"{type(exc).__name__}: {exc}",
        }


def get_market_context() -> dict[str, Any]:
    """Return a diagnostic snapshot; not a trading signal."""
    instruments = {
        name: _instrument_summary(ticker)
        for name, ticker in MARKET_INSTRUMENTS.items()
    }
    available = sum(1 for item in instruments.values() if item["available"])
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Yahoo Finance via yfinance; may be delayed/incomplete",
        "available_instruments": available,
        "total_configured_instruments": len(MARKET_INSTRUMENTS),
        "instruments": instruments,
        "not_configured": UNAVAILABLE_SOURCES,
        "usage_warning": (
            "Diagnostic snapshot only. These values are not yet included in "
            "the live model's training features. Do not infer a BUY/SELL "
            "signal from this endpoint. Historical, point-in-time aligned "
            "data and walk-forward validation are required before integration."
        ),
    }
