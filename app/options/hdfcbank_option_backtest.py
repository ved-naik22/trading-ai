from pathlib import Path
import sys

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HISTORICAL_DIR = PROJECT_ROOT / "data" / "options" / "historical"

RESULT_FILE = HISTORICAL_DIR / "hdfcbank_multi_strike_backtest_results.csv"


# ============================================================
# CONFIGURATION
# ============================================================

UNDERLYING = "HDFCBANK"

EXPIRY = "27-Oct-2026"

AVAILABLE_STRIKES = [690, 700, 710, 720, 730]

# Option profit/loss rules
TARGET_PCT = 0.30       # +30%
STOP_PCT = 0.20         # -20%

# Maximum holding period
MAX_HOLDING_DAYS = 3


# ============================================================
# IMPORT OPTION LOADER
# ============================================================

sys.path.insert(0, str(PROJECT_ROOT))

from app.options.historical_option_loader import (
    load_all_hdfcbank_contracts,
)


# ============================================================
# LOAD CONTRACT DATA
# ============================================================

def load_contracts():

    contracts = load_all_hdfcbank_contracts()

    if not contracts:
        raise RuntimeError(
            "No HDFCBANK option contracts were discovered."
        )

    return contracts


# ============================================================
# CREATE CONTRACT LOOKUP
# ============================================================

def create_lookup(contracts):

    lookup = {}

    for contract in contracts:

        option_type = contract["option_type"]
        strike = int(contract["strike"])

        key = (option_type, strike)

        lookup[key] = contract["data"].copy()

    return lookup


# ============================================================
# CREATE DAILY UNDERLYING SIGNAL
# ============================================================

def create_underlying_signal(price):

    """
    Simple daily directional baseline.

    This is intentionally NOT the 1-hour AI model.

    BUY:
        Positive daily movement

    SELL:
        Negative daily movement

    NO TRADE:
        No meaningful movement
    """

    price = price.copy()

    price["Return"] = price["Close"].pct_change()

    signals = []

    for i in range(len(price)):

        if i == 0:
            signals.append("NO TRADE")
            continue

        daily_return = price.iloc[i]["Return"]

        if pd.isna(daily_return):
            signals.append("NO TRADE")

        elif daily_return > 0:
            signals.append("BUY")

        elif daily_return < 0:
            signals.append("SELL")

        else:
            signals.append("NO TRADE")

    price["Signal"] = signals

    return price


# ============================================================
# SELECT STRIKE
# ============================================================

def select_strike(
    underlying_price,
    option_type,
    available_strikes,
):
    """
    Select the closest available strike to the underlying price.

    BUY  -> CE
    SELL -> PE

    This gives us a clean ATM baseline.
    """

    if option_type not in ("CE", "PE"):
        return None

    closest_strike = min(
        available_strikes,
        key=lambda strike: abs(strike - underlying_price),
    )

    return closest_strike


# ============================================================
# FIND OPTION DATA FOR DATE
# ============================================================

def get_option_row(option_data, date):

    rows = option_data[
        option_data["Date"] == date
    ]

    if rows.empty:
        return None

    return rows.iloc[0]


# ============================================================
# GET NEXT AVAILABLE TRADING DATE
# ============================================================

def get_next_dates(option_data, entry_date, count):

    dates = sorted(
        option_data.loc[
            option_data["Date"] > entry_date,
            "Date"
        ].unique()
    )

    return dates[:count]


# ============================================================
# SIMULATE OPTION TRADE
# ============================================================

def simulate_trade(
    option_data,
    signal_date,
    entry_date,
    signal,
    strike,
):

    option_type = "CE" if signal == "BUY" else "PE"

    entry_row = get_option_row(
        option_data,
        entry_date,
    )

    if entry_row is None:
        return None

    entry_price = float(entry_row["Open"])

    if entry_price <= 0:
        return None

    if signal == "BUY":

        target_price = entry_price * (1 + TARGET_PCT)
        stop_price = entry_price * (1 - STOP_PCT)

    else:

        # For the option itself we are still buying CE/PE.
        # Therefore option price rises = profit.
        target_price = entry_price * (1 + TARGET_PCT)
        stop_price = entry_price * (1 - STOP_PCT)

    holding_dates = get_next_dates(
        option_data,
        entry_date,
        MAX_HOLDING_DAYS,
    )

    # Include entry day in evaluation.
    evaluation_dates = [entry_date] + holding_dates

    exit_date = None
    exit_price = None
    exit_reason = None

    for current_date in evaluation_dates:

        row = get_option_row(
            option_data,
            current_date,
        )

        if row is None:
            continue

        high = float(row["High"])
        low = float(row["Low"])
        close = float(row["Close"])

        target_hit = high >= target_price
        stop_hit = low <= stop_price

        # Conservative assumption:
        # If both target and stop are touched
        # on the same candle, assume STOP first.
        if target_hit and stop_hit:

            exit_date = current_date
            exit_price = stop_price
            exit_reason = "STOP_AMBIGUOUS"

            break

        if stop_hit:

            exit_date = current_date
            exit_price = stop_price
            exit_reason = "STOP"

            break

        if target_hit:

            exit_date = current_date
            exit_price = target_price
            exit_reason = "TARGET"

            break

        # Last allowed day -> exit at close
        if current_date == evaluation_dates[-1]:

            exit_date = current_date
            exit_price = close
            exit_reason = "TIME"

            break

    if exit_date is None:

        return None

    pnl_pct = (
        (exit_price - entry_price)
        / entry_price
    ) * 100

    return {
        "signal_date": signal_date,
        "entry_date": entry_date,
        "exit_date": exit_date,
        "signal": signal,
        "option_type": option_type,
        "strike": strike,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "target_price": target_price,
        "stop_price": stop_price,
        "pnl_pct": pnl_pct,
        "exit_reason": exit_reason,
    }


# ============================================================
# BUILD UNDERLYING DATA
# ============================================================

def load_underlying_data():

    try:

        import yfinance as yf

        ticker = f"{UNDERLYING}.NS"

        print()
        print("=" * 80)
        print("DOWNLOADING HDFCBANK UNDERLYING DATA")
        print("=" * 80)

        data = yf.download(
            ticker,
            period="1mo",
            interval="1d",
            auto_adjust=False,
            progress=False,
        )

        if data.empty:
            raise RuntimeError(
                "Could not download HDFCBANK underlying data."
            )

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = [
            "Open",
            "High",
            "Low",
            "Close",
        ]

        data = data[required].copy()

        data.index = pd.to_datetime(
            data.index
        ).normalize()

        data = data.reset_index()

        data.rename(
            columns={"Date": "Date"},
            inplace=True,
        )

        return data

    except Exception as exc:

        raise RuntimeError(
            f"Underlying data download failed: {exc}"
        )


# ============================================================
# RUN BACKTEST
# ============================================================

def run_backtest():

    print()
    print("=" * 80)
    print("HDFCBANK MULTI-STRIKE OPTION BACKTEST")
    print("=" * 80)

    print()
    print("Loading historical option contracts...")

    contracts = load_contracts()

    lookup = create_lookup(contracts)

    print(
        f"Contracts available: {len(lookup)}"
    )

    # --------------------------------------------------------
    # Load underlying
    # --------------------------------------------------------

    underlying = load_underlying_data()

    underlying = create_underlying_signal(
        underlying
    )

    # --------------------------------------------------------
    # Create date list from option data
    # --------------------------------------------------------

    all_dates = set()

    for option_data in lookup.values():

        all_dates.update(
            option_data["Date"].tolist()
        )

    all_dates = sorted(all_dates)

    if len(all_dates) < 2:

        raise RuntimeError(
            "Not enough historical option dates."
        )

    # --------------------------------------------------------
    # Build underlying date lookup
    # --------------------------------------------------------

    underlying_lookup = {}

    for _, row in underlying.iterrows():

        date = pd.Timestamp(
            row["Date"]
        ).normalize()

        underlying_lookup[date] = row

    trades = []

    # --------------------------------------------------------
    # Process every signal date
    # --------------------------------------------------------

    for signal_date in all_dates:

        signal_date = pd.Timestamp(
            signal_date
        ).normalize()

        if signal_date not in underlying_lookup:
            continue

        underlying_row = underlying_lookup[
            signal_date
        ]

        signal = underlying_row["Signal"]

        underlying_close = float(
            underlying_row["Close"]
        )

        if signal == "NO TRADE":
            continue

        option_type = (
            "CE"
            if signal == "BUY"
            else "PE"
        )

        # ----------------------------------------------------
        # Strike selection
        # ----------------------------------------------------

        strike = select_strike(
            underlying_close,
            option_type,
            AVAILABLE_STRIKES,
        )

        if strike is None:
            continue

        key = (
            option_type,
            strike,
        )

        if key not in lookup:
            continue

        option_data = lookup[key]

        # ----------------------------------------------------
        # Find next option trading date
        # ----------------------------------------------------

        future_dates = sorted(
            option_data.loc[
                option_data["Date"] > signal_date,
                "Date"
            ].unique()
        )

        if not future_dates:
            continue

        entry_date = pd.Timestamp(
            future_dates[0]
        ).normalize()

        # ----------------------------------------------------
        # Simulate
        # ----------------------------------------------------

        trade = simulate_trade(
            option_data=option_data,
            signal_date=signal_date,
            entry_date=entry_date,
            signal=signal,
            strike=strike,
        )

        if trade is None:
            continue

        trade["underlying_price"] = (
            underlying_close
        )

        trades.append(trade)

    # ========================================================
    # RESULTS
    # ========================================================

    if not trades:

        print()
        print("No trades generated.")

        return

    results = pd.DataFrame(trades)

    results.sort_values(
        "entry_date",
        inplace=True,
    )

    results.reset_index(
        drop=True,
        inplace=True,
    )

    # --------------------------------------------------------
    # Calculate statistics
    # --------------------------------------------------------

    wins = results[
        results["pnl_pct"] > 0
    ]

    losses = results[
        results["pnl_pct"] < 0
    ]

    total_trades = len(results)

    win_count = len(wins)

    loss_count = len(losses)

    win_rate = (
        win_count
        / total_trades
        * 100
    )

    total_pnl = results[
        "pnl_pct"
    ].sum()

    gross_profit = wins[
        "pnl_pct"
    ].sum()

    gross_loss = abs(
        losses[
            "pnl_pct"
        ].sum()
    )

    if gross_loss > 0:

        profit_factor = (
            gross_profit
            / gross_loss
        )

    else:

        profit_factor = float("inf")

    # --------------------------------------------------------
    # Equity / drawdown
    # --------------------------------------------------------

    results["equity"] = (
        results["pnl_pct"]
        .cumsum()
    )

    results["peak"] = (
        results["equity"]
        .cummax()
    )

    results["drawdown"] = (
        results["equity"]
        - results["peak"]
    )

    max_drawdown = results[
        "drawdown"
    ].min()

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results.to_csv(
        RESULT_FILE,
        index=False,
    )

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print()
    print("=" * 80)
    print("MULTI-STRIKE OPTION BACKTEST RESULTS")
    print("=" * 80)

    print(
        f"Underlying       : {UNDERLYING}"
    )

    print(
        f"Expiry           : {EXPIRY}"
    )

    print(
        f"Contracts        : {len(lookup)}"
    )

    print(
        f"Target           : +{TARGET_PCT * 100:.2f}%"
    )

    print(
        f"Stop             : -{STOP_PCT * 100:.2f}%"
    )

    print(
        f"Max holding      : {MAX_HOLDING_DAYS} days"
    )

    print("-" * 80)

    print(
        f"Trades           : {total_trades}"
    )

    print(
        f"Wins             : {win_count}"
    )

    print(
        f"Losses           : {loss_count}"
    )

    print(
        f"Win rate         : {win_rate:.2f}%"
    )

    print(
        f"P&L              : {total_pnl:+.2f}%"
    )

    print(
        f"Profit factor    : {profit_factor:.3f}"
    )

    print(
        f"Max drawdown     : {max_drawdown:.2f}%"
    )

    print("-" * 80)

    print("EXIT BREAKDOWN")

    print(
        results[
            "exit_reason"
        ].value_counts()
        .to_string()
    )

    print("-" * 80)

    print("SIGNAL BREAKDOWN")

    print(
        results[
            "signal"
        ].value_counts()
        .to_string()
    )

    print("-" * 80)

    print("STRIKE BREAKDOWN")

    strike_summary = (
        results
        .groupby(
            [
                "signal",
                "option_type",
                "strike",
            ]
        )
        .agg(
            trades=("pnl_pct", "count"),
            win_rate=(
                "pnl_pct",
                lambda x: (
                    x.gt(0).mean() * 100
                ),
            ),
            pnl=("pnl_pct", "sum"),
            avg_pnl=("pnl_pct", "mean"),
        )
        .reset_index()
    )

    print(
        strike_summary.to_string(
            index=False
        )
    )

    print("-" * 80)

    print(
        f"Results saved to:\n{RESULT_FILE}"
    )

    print("=" * 80)

    # --------------------------------------------------------
    # Last 20 trades
    # --------------------------------------------------------

    print()
    print("LAST 20 TRADES")
    print("=" * 80)

    display_columns = [
        "signal_date",
        "entry_date",
        "exit_date",
        "signal",
        "option_type",
        "strike",
        "underlying_price",
        "entry_price",
        "exit_price",
        "pnl_pct",
        "exit_reason",
    ]

    print(
        results[
            display_columns
        ]
        .tail(20)
        .to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    run_backtest()