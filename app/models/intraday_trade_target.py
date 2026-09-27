from __future__ import annotations

import pandas as pd

from app.analysis.indicators import add_technical_indicators
from app.data.market_data import get_historical_data


SYMBOL = "HDFCBANK.NS"
INTERVAL = "5m"
PERIOD = "1mo"

TARGET_PERCENT = 0.0030   # 0.30%
STOP_PERCENT = 0.0020     # 0.20%
LOOKAHEAD_CANDLES = 6     # 30 minutes


def create_trade_target(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create future trade-outcome labels.

    Entry:
        Next candle OPEN.

    BUY:
        +0.30% target reached before +0.20% opposing level
        and before the BUY stop.

    SELL:
        -0.30% target reached before -0.20% opposing level
        and before the SELL stop.

    NO TRADE:
        No decisive target is reached within 30 minutes,
        or the result is ambiguous from OHLC data.

    Target:
        -1 = SELL
         0 = NO TRADE
        +1 = BUY
    """

    result = data.copy()
    targets = []

    for i in range(len(result)):

        if i + LOOKAHEAD_CANDLES >= len(result):
            targets.append(None)
            continue

        entry_index = i + 1

        entry_price = float(
            result.iloc[entry_index]["Open"]
        )

        buy_target = entry_price * (1 + TARGET_PERCENT)
        buy_stop = entry_price * (1 - STOP_PERCENT)

        sell_target = entry_price * (1 - TARGET_PERCENT)
        sell_stop = entry_price * (1 + STOP_PERCENT)

        outcome = 0

        for j in range(
            entry_index,
            entry_index + LOOKAHEAD_CANDLES
        ):

            high = float(result.iloc[j]["High"])
            low = float(result.iloc[j]["Low"])

            buy_target_hit = high >= buy_target
            buy_stop_hit = low <= buy_stop

            sell_target_hit = low <= sell_target
            sell_stop_hit = high >= sell_stop

            # -------------------------------------------------
            # 1. Completely ambiguous candle
            # -------------------------------------------------
            #
            # If the candle crosses both major directional
            # targets, OHLC cannot tell us which happened first.
            #
            if buy_target_hit and sell_target_hit:
                outcome = 0
                break

            # -------------------------------------------------
            # 2. BUY target and BUY stop in same candle
            # -------------------------------------------------

            if buy_target_hit and buy_stop_hit:
                outcome = 0
                break

            # -------------------------------------------------
            # 3. SELL target and SELL stop in same candle
            # -------------------------------------------------

            if sell_target_hit and sell_stop_hit:
                outcome = 0
                break

            # -------------------------------------------------
            # 4. BUY target reached
            # -------------------------------------------------

            if buy_target_hit:
                outcome = 1
                break

            # -------------------------------------------------
            # 5. SELL target reached
            # -------------------------------------------------

            if sell_target_hit:
                outcome = -1
                break

            # -------------------------------------------------
            # 6. Opposing level reached first
            # -------------------------------------------------

            if buy_stop_hit:
                outcome = 0
                break

            if sell_stop_hit:
                outcome = 0
                break

        targets.append(outcome)

    result["Trade_Target"] = targets

    return result


def print_distribution(data: pd.DataFrame) -> None:

    print()
    print("=" * 70)
    print("TRADE TARGET DISTRIBUTION")
    print("=" * 70)

    counts = data["Trade_Target"].value_counts().sort_index()

    total = counts.sum()

    labels = {
        -1: "SELL",
        0: "NO TRADE",
        1: "BUY",
    }

    for value in [-1, 0, 1]:

        count = int(counts.get(value, 0))

        percentage = (
            count / total * 100
            if total
            else 0
        )

        print(
            f"{labels[value]:10s}: "
            f"{count:4d} "
            f"({percentage:6.2f}%)"
        )


def main() -> None:

    print("#" * 70)
    print("INTRADAY TRADE OUTCOME TARGET")
    print("HDFCBANK - 5 MINUTE DATA")
    print("#" * 70)

    print()
    print("=" * 70)
    print("LOADING DATA")
    print("=" * 70)

    print(f"Symbol   : {SYMBOL}")
    print(f"Interval : {INTERVAL}")
    print(f"Period   : {PERIOD}")

    data = get_historical_data(
        SYMBOL,
        period=PERIOD,
        interval=INTERVAL,
    )

    print()
    print(f"Raw candles: {len(data)}")
    print(f"Start: {data.index[0]}")
    print(f"End  : {data.index[-1]}")

    print()
    print("=" * 70)
    print("ADDING TECHNICAL INDICATORS")
    print("=" * 70)

    data = add_technical_indicators(data)

    print(f"Columns: {len(data.columns)}")

    print()
    print("=" * 70)
    print("CREATING TRADE OUTCOME TARGET")
    print("=" * 70)

    data = create_trade_target(data)

    ml_data = data.dropna(
        subset=["Trade_Target"]
    ).copy()

    print()
    print(f"Usable target rows: {len(ml_data)}")

    print_distribution(ml_data)

    print()
    print("=" * 70)
    print("TRADE RULES")
    print("=" * 70)

    print("Entry          : Next candle OPEN")
    print(
        f"Target         : "
        f"{TARGET_PERCENT * 100:.2f}%"
    )
    print(
        f"Stop           : "
        f"{STOP_PERCENT * 100:.2f}%"
    )
    print(
        f"Look-ahead     : "
        f"{LOOKAHEAD_CANDLES} candles "
        f"({LOOKAHEAD_CANDLES * 5} minutes)"
    )

    print()
    print("=" * 70)
    print("TARGET DEFINITIONS")
    print("=" * 70)

    print("SELL      = -1")
    print("NO TRADE  =  0")
    print("BUY       = +1")

    print()
    print("#" * 70)
    print("TARGET GENERATION COMPLETE")
    print("#" * 70)


if __name__ == "__main__":
    main()