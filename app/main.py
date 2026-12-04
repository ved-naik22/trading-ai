"""
Trading AI - FastAPI Backend

Connects the Python trading analysis system to the Flutter application.

Endpoints:
    GET  /                         API information
    GET  /health                   Backend health check
    GET  /api/stocks               Supported stocks
    GET  /api/market-context       Market context
    GET  /api/candles/{symbol}     Intraday candles
    GET  /api/signals/{symbol}     AI trading signal
    GET  /api/fno/option-chain     F&O option-chain data

Important:
    - Option-chain data is loaded from a local CSV.
    - The CSV timestamp is unknown.
    - The API does not claim that the option prices are live.
    - No real-money orders are placed.
"""

from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.models.market_context import get_market_context
from app.market.candles import get_candles
from app.models.live_predictor import SYMBOLS, predict_stock
from app.options.option_chain_parser import load_option_chain


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="Trading AI API",
    description=(
        "Python backend for the Trading AI Flutter application. "
        "Provides AI signals, market context, intraday candles, "
        "and locally available F&O option-chain data."
    ),
    version="1.1.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OPTION_CHAIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "options"
    / "hdfcbank_chain.csv"
)


# ============================================================
# JSON CONVERSION
# ============================================================

def make_json_safe(value: Any) -> Any:
    """
    Convert Python, NumPy, pandas and dataclass values into
    values that can safely be returned as JSON.
    """

    if value is None:
        return None

    if is_dataclass(value) and not isinstance(value, type):
        return make_json_safe(asdict(value))

    if isinstance(value, Enum):
        return make_json_safe(value.value)

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, pd.DataFrame):
        return make_json_safe(
            value.astype(object)
            .where(pd.notna(value), None)
            .to_dict(orient="records")
        )

    if isinstance(value, pd.Series):
        return make_json_safe(
            value.astype(object)
            .where(pd.notna(value), None)
            .to_dict()
        )

    if isinstance(value, float) and not np.isfinite(value):
        return None

    if pd.isna(value) if not isinstance(
        value, (str, bytes, bool, int, float, list, tuple, dict)
    ) else False:
        return None

    return value


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():
    """
    Return basic API information.
    """

    return {
        "success": True,
        "name": "Trading AI API",
        "version": app.version,
        "status": "running",
        "documentation": "/docs",
        "endpoints": {
            "health": "/health",
            "stocks": "/api/stocks",
            "market_context": "/api/market-context",
            "candles": "/api/candles/{symbol}",
            "signals": "/api/signals/{symbol}",
            "fno_option_chain": "/api/fno/option-chain",
        },
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    """
    Check whether the backend is running.
    """

    return {
        "success": True,
        "status": "healthy",
        "service": "Trading AI API",
    }


# ============================================================
# SUPPORTED STOCKS
# ============================================================

@app.get("/api/stocks")
def get_stocks():
    """
    Return symbols supported by the prediction model.
    """

    return {
        "success": True,
        "count": len(SYMBOLS),
        "stocks": make_json_safe(SYMBOLS),
    }


# ============================================================
# MARKET CONTEXT
# ============================================================

@app.get("/api/market-context")
def market_context():
    """
    Return the market context calculated by the existing
    market-context module.
    """

    try:
        result = get_market_context()

        return {
            "success": True,
            "data": make_json_safe(result),
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "error": "Unable to retrieve market context.",
                "reason": str(exc),
            },
        ) from exc


# ============================================================
# INTRADAY CANDLES
# ============================================================

@app.get("/api/candles/{symbol}")
def get_stock_candles(
    symbol: str,
    interval: str = Query(
        default="5m",
        description="Candle interval: 3m, 5m or 15m",
    ),
    limit: int = Query(
        default=120,
        ge=1,
        le=500,
        description="Maximum number of candles",
    ),
):
    """
    Return intraday candles for a supported stock.

    This endpoint supplies chart data. Its existence does not
    mean that the AI prediction model has been validated for
    intraday trading.
    """

    symbol = symbol.strip().upper()
    interval = interval.strip().lower()

    if symbol not in SYMBOLS:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "Unsupported stock symbol.",
                "requested_symbol": symbol,
                "available_symbols": make_json_safe(SYMBOLS),
            },
        )

    if interval not in {"3m", "5m", "15m"}:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Unsupported candle interval.",
                "supported_intervals": ["3m", "5m", "15m"],
            },
        )

    try:
        result = get_candles(
            SYMBOLS[symbol],
            interval=interval,
            limit=limit,
        )

        return make_json_safe(result)

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "error": "Unable to retrieve intraday candles.",
                "symbol": symbol,
                "reason": str(exc),
            },
        ) from exc


# ============================================================
# AI TRADING SIGNAL
# ============================================================

@app.get("/api/signals/{symbol}")
def get_signal(symbol: str):
    """
    Generate a signal using the existing prediction model.

    This endpoint provides analysis only. It does not submit
    orders to a broker.
    """

    symbol = symbol.strip().upper()

    if symbol not in SYMBOLS:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "Unsupported stock symbol.",
                "requested_symbol": symbol,
                "available_symbols": make_json_safe(SYMBOLS),
            },
        )

    try:
        # FIX:
        # predict_stock() requires both name and ticker.
        #
        # Example:
        # name   = "HDFCBANK"
        # ticker = "HDFCBANK.NS"
        result = predict_stock(
            name=symbol,
            ticker=SYMBOLS[symbol],
        )

        return make_json_safe(result)

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "error": "Unable to generate the trading signal.",
                "symbol": symbol,
                "reason": str(exc),
            },
        ) from exc


# ============================================================
# F&O OPTION CHAIN
# ============================================================

@app.get("/api/fno/option-chain")
def get_fno_option_chain(
    symbol: str = Query(
        default="HDFCBANK",
        description="Stock symbol for the option chain",
    ),
):
    """
    Return locally available option-chain data.

    Currently, the supplied CSV supports HDFCBANK only.

    The CSV does not establish when its market prices were
    captured. Therefore, the endpoint explicitly identifies
    the data as undated and does not claim live quotes.

    This endpoint does not calculate unverified Greeks and
    does not place real-money orders.
    """

    symbol = symbol.strip().upper()

    if symbol != "HDFCBANK":
        raise HTTPException(
            status_code=404,
            detail={
                "error": (
                    "Option-chain data is not available "
                    "for this symbol."
                ),
                "requested_symbol": symbol,
                "available_symbols": ["HDFCBANK"],
            },
        )

    if not OPTION_CHAIN_PATH.is_file():
        raise HTTPException(
            status_code=404,
            detail={
                "error": "Option-chain CSV was not found.",
                "symbol": symbol,
                "expected_file": str(OPTION_CHAIN_PATH),
            },
        )

    try:
        dataframe = load_option_chain(OPTION_CHAIN_PATH)

        if dataframe.empty:
            raise HTTPException(
                status_code=502,
                detail=(
                    "The option-chain CSV contains "
                    "no usable strike prices."
                ),
            )

        requested_columns = [
            "STRIKE",
            "CALLS_LTP",
            "CALLS_IV",
            "CALLS_VOLUME",
            "CALLS_OI",
            "CALLS_CHNG_OI",
            "CALLS_BID",
            "CALLS_ASK",
            "PUTS_LTP",
            "PUTS_IV",
            "PUTS_VOLUME",
            "PUTS_OI",
            "PUTS_CHNG_OI",
            "PUTS_BID",
            "PUTS_ASK",
            "TOTAL_OI",
            "PCR_OI",
        ]

        available_columns = [
            column
            for column in requested_columns
            if column in dataframe.columns
        ]

        dataframe = dataframe[available_columns]

        # Convert NaN and pandas missing values to JSON null.
        dataframe = dataframe.astype(object).where(
            pd.notna(dataframe),
            None,
        )

        rows = []

        for record in dataframe.to_dict(orient="records"):
            cleaned_record = {}

            for key, value in record.items():
                if value is None:
                    cleaned_record[key.lower()] = None
                    continue

                if hasattr(value, "item") and callable(value.item):
                    value = value.item()

                if isinstance(value, float) and not np.isfinite(value):
                    value = None

                cleaned_record[key.lower()] = value

            rows.append(cleaned_record)

        return {
            "success": True,
            "symbol": symbol,
            "data_status": "undated_csv",
            "data_source": "Local option-chain CSV",
            "market_timestamp": None,
            "live_data_confirmed": False,
            "source_file": "data/options/hdfcbank_chain.csv",
            "strike_count": len(rows),
            "strikes": rows,
            "message": (
                "Option-chain data was loaded from a local CSV. "
                "Its market timestamp is unknown, so these prices "
                "must not be treated as live quotes."
            ),
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "error": "Unable to parse the option-chain CSV.",
                "symbol": symbol,
                "reason": str(exc),
            },
        ) from exc

from app.paper_trading import router as paper_trading_router
app.include_router(paper_trading_router)

