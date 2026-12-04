import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.models.live_predictor import SYMBOLS


router = APIRouter(tags=["Paper Trading"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRADES_FILE = DATA_DIR / "paper_trades.json"

LOCK = threading.Lock()

VALID_SIDES = {"BUY", "SELL"}


class OpenTradeRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=30)
    side: str
    entry_price: float = Field(gt=0)
    quantity: int = Field(default=1, gt=0)
    target: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    notes: str = ""


class CloseTradeRequest(BaseModel):
    exit_price: float = Field(gt=0)


def current_time():
    return datetime.now(timezone.utc).isoformat()


def read_trades():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not TRADES_FILE.exists():
        return []

    try:
        with TRADES_FILE.open("r", encoding="utf-8") as file:
            trades = json.load(file)

        if not isinstance(trades, list):
            raise ValueError("Paper-trade storage must contain a JSON list.")

        return trades

    except (json.JSONDecodeError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read paper-trade storage: {exc}",
        ) from exc


def write_trades(trades):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temporary_file = TRADES_FILE.with_suffix(".tmp")

    try:
        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(trades, file, indent=2, ensure_ascii=False)

        temporary_file.replace(TRADES_FILE)

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save paper trades: {exc}",
        ) from exc


def calculate_pnl(trade, exit_price):
    entry = float(trade["entry_price"])
    quantity = int(trade["quantity"])

    if trade["side"] == "BUY":
        points = exit_price - entry
    else:
        points = entry - exit_price

    pnl = points * quantity
    pnl_percent = (points / entry) * 100.0

    return round(pnl, 4), round(pnl_percent, 4)


@router.get("/api/paper-trades")
def list_paper_trades():
    """Return saved paper trades and a basic performance summary."""

    with LOCK:
        trades = read_trades()

    closed = [trade for trade in trades if trade["status"] == "CLOSED"]
    open_trades = [trade for trade in trades if trade["status"] == "OPEN"]

    winners = [
        trade for trade in closed
        if float(trade.get("pnl", 0)) > 0
    ]

    total_pnl = round(
        sum(float(trade.get("pnl", 0)) for trade in closed),
        4,
    )

    win_rate = (
        round(len(winners) / len(closed) * 100.0, 2)
        if closed else 0.0
    )

    return {
        "success": True,
        "data_status": "persistent_local_paper_trades",
        "broker_orders_placed": False,
        "storage_file": "data/paper_trades.json",
        "summary": {
            "total_trades": len(trades),
            "open_trades": len(open_trades),
            "closed_trades": len(closed),
            "winning_trades": len(winners),
            "win_rate_percent": win_rate,
            "realized_pnl": total_pnl,
        },
        "trades": sorted(
            trades,
            key=lambda trade: trade.get("created_at", ""),
            reverse=True,
        ),
    }


@router.post("/api/paper-trades", status_code=201)
def open_paper_trade(request: OpenTradeRequest):
    """Open a simulated position. This never submits a broker order."""

    symbol = request.symbol.strip().upper()
    side = request.side.strip().upper()

    if symbol not in SYMBOLS:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Unsupported symbol.",
                "supported_symbols": sorted(SYMBOLS.keys()),
            },
        )

    if side not in VALID_SIDES:
        raise HTTPException(
            status_code=400,
            detail="side must be BUY or SELL.",
        )

    if request.target is not None:
        if side == "BUY" and request.target <= request.entry_price:
            raise HTTPException(
                status_code=400,
                detail="For a BUY trade, target must be above entry price.",
            )
        if side == "SELL" and request.target >= request.entry_price:
            raise HTTPException(
                status_code=400,
                detail="For a SELL trade, target must be below entry price.",
            )

    if request.stop_loss is not None:
        if side == "BUY" and request.stop_loss >= request.entry_price:
            raise HTTPException(
                status_code=400,
                detail="For a BUY trade, stop loss must be below entry price.",
            )
        if side == "SELL" and request.stop_loss <= request.entry_price:
            raise HTTPException(
                status_code=400,
                detail="For a SELL trade, stop loss must be above entry price.",
            )

    trade = {
        "id": str(uuid.uuid4()),
        "symbol": symbol,
        "ticker": SYMBOLS[symbol],
        "side": side,
        "quantity": request.quantity,
        "entry_price": request.entry_price,
        "exit_price": None,
        "target": request.target,
        "stop_loss": request.stop_loss,
        "status": "OPEN",
        "pnl": None,
        "pnl_percent": None,
        "notes": request.notes,
        "created_at": current_time(),
        "closed_at": None,
        "origin": "MANUAL_PAPER_TRADE",
    }

    with LOCK:
        trades = read_trades()
        trades.append(trade)
        write_trades(trades)

    return {
        "success": True,
        "broker_orders_placed": False,
        "message": "Paper trade opened and saved locally.",
        "trade": trade,
    }


@router.post("/api/paper-trades/{trade_id}/close")
def close_paper_trade(trade_id: str, request: CloseTradeRequest):
    """Close an open simulated position at the supplied exit price."""

    with LOCK:
        trades = read_trades()

        trade = next(
            (item for item in trades if item.get("id") == trade_id),
            None,
        )

        if trade is None:
            raise HTTPException(
                status_code=404,
                detail="Paper trade not found.",
            )

        if trade.get("status") != "OPEN":
            raise HTTPException(
                status_code=409,
                detail="This paper trade is already closed.",
            )

        pnl, pnl_percent = calculate_pnl(trade, request.exit_price)

        trade["exit_price"] = request.exit_price
        trade["pnl"] = pnl
        trade["pnl_percent"] = pnl_percent
        trade["status"] = "CLOSED"
        trade["closed_at"] = current_time()

        write_trades(trades)

    return {
        "success": True,
        "broker_orders_placed": False,
        "message": "Paper trade closed and saved locally.",
        "trade": trade,
    }


@router.get("/api/backtest/summary")
def get_backtest_summary():
    """
    Read the existing historical locked-D3 backtest CSVs.
    This endpoint does not run a new backtest or generate fake results.
    """

    summary_path = DATA_DIR / "intraday_locked_d3_summary.csv"
    costs_path = DATA_DIR / "intraday_locked_d3_costs.csv"

    if not summary_path.exists() or not costs_path.exists():
        raise HTTPException(
            status_code=404,
            detail={
                "error": "Historical backtest result files were not found.",
                "expected_files": [
                    "data/intraday_locked_d3_summary.csv",
                    "data/intraday_locked_d3_costs.csv",
                ],
            },
        )

    try:
        summary_df = pd.read_csv(summary_path)
        costs_df = pd.read_csv(costs_path)

        if summary_df.empty or costs_df.empty:
            raise ValueError("One or more backtest CSV files are empty.")

        numeric_columns = [
            "threshold",
            "validation_trades",
            "validation_pnl",
            "validation_pf",
            "holdout_trades",
            "holdout_win_rate",
            "holdout_pnl",
            "holdout_pf",
            "holdout_dd",
            "buy_trades",
            "sell_trades",
        ]

        for column in numeric_columns:
            if column in summary_df.columns:
                summary_df[column] = pd.to_numeric(
                    summary_df[column],
                    errors="coerce",
                )

        cost_columns = [
            "cost_per_trade",
            "trades",
            "gross_pnl",
            "cost",
            "net_pnl",
        ]

        for column in cost_columns:
            if column in costs_df.columns:
                costs_df[column] = pd.to_numeric(
                    costs_df[column],
                    errors="coerce",
                )

        summary_records = summary_df.where(
            pd.notna(summary_df), None
        ).to_dict(orient="records")

        cost_records = costs_df.where(
            pd.notna(costs_df), None
        ).to_dict(orient="records")

        holdout_trades = int(
            summary_df["holdout_trades"].fillna(0).sum()
        ) if "holdout_trades" in summary_df.columns else 0

        holdout_pnl = round(
            float(summary_df["holdout_pnl"].fillna(0).sum()),
            4,
        ) if "holdout_pnl" in summary_df.columns else 0.0

        profitable_stocks = int(
            (summary_df["holdout_pnl"].fillna(0) > 0).sum()
        ) if "holdout_pnl" in summary_df.columns else 0

        cost_free_rows = costs_df[
            costs_df["cost_per_trade"].fillna(-1) == 0
        ]

        cost_free_result = None

        if not cost_free_rows.empty:
            row = cost_free_rows.iloc[0]
            cost_free_result = {
                "trades": int(row["trades"]),
                "gross_pnl_percent": round(float(row["gross_pnl"]), 4),
                "cost_percent": round(float(row["cost"]), 4),
                "net_pnl_percent": round(float(row["net_pnl"]), 4),
                "cost_per_trade_percent": 0.0,
            }

        return {
            "success": True,
            "data_status": "historical_csv_results",
            "strategy": "Locked D3 intraday model",
            "source_files": [
                "data/intraday_locked_d3_summary.csv",
                "data/intraday_locked_d3_costs.csv",
            ],
            "disclaimer": (
                "Historical backtest results, not live performance or "
                "a guarantee of future returns. Transaction costs, "
                "slippage, data quality and execution can materially "
                "change outcomes. No broker orders are placed."
            ),
            "holdout": {
                "trades": holdout_trades,
                "summed_stock_pnl_percent": holdout_pnl,
                "profitable_stocks": profitable_stocks,
                "stocks_evaluated": int(len(summary_df)),
            },
            "cost_free_aggregate": cost_free_result,
            "per_stock": summary_records,
            "cost_sensitivity": cost_records,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read historical backtest results: {exc}",
        ) from exc
