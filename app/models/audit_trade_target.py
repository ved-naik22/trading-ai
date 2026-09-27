from __future__ import annotations

import pandas as pd

from app.analysis.indicators import add_technical_indicators
from app.data.market_data import get_historical_data
from app.models.intraday_trade_target import (
    TARGET_PERCENT,
    STOP_PERCENT,
    LOOKAHEAD_CANDLES,
    create_trade_target,
)


SYMBOL = "HDFCBANK.NS"
INTERVAL = "5m"
PERIOD = "1mo"


def audit_example(data: pd.DataFrame, row_position: int) -> None:
    signal_time = data.index[row_position]

    entry_position = row_position + 1

    if entry_position >= len(data):
        return

    entry_time = data.index[entry_position]
    entry_price = float(data.iloc[entry_position]["Open"])

    buy_target = entry_price * (1 + TARGET_PERCENT)
    buy_stop = entry_price * (1 - STOP_PERCENT)

    sell_target = entry_price * (1 - TARGET_PERCENT)
    sell_stop = entry_price * (1 + STOP_PERCENT)

    print()
    print("=" * 80)
    print("TARGET AUDIT")
    print("=" * 80)

    print(f"Signal candle : {signal_time}")
    print(f"Signal close  : {data.iloc[row_position]['Close']:.2f}")

    print()
    print(f"Entry candle  : {entry_time}")
    print(f"Entry price   : {entry_price:.2f}")

    print()
    print("BUY levels:")
    print(f"  Target : {buy_target:.2f}")
    print(f"  Stop   : {buy_stop:.2f}")

    print()
    print("SELL levels:")
    print(f"  Target : {sell_target:.2f}")
    print(f"  Stop   : {sell_stop:.2f}")

    print()
    print("-" * 80)
    print("FUTURE CANDLES")
    print("-" * 80)

    result = 0
    reason = "No level reached"

    for step in range(LOOKAHEAD_CANDLES):
        position = entry_position + step

        if position >= len(data):
            break

        candle = data.iloc[position]

        high = float(candle["High"])
        low = float(candle["Low"])

        buy_target_hit = high >= buy_target
        buy_stop_hit = low <= buy_stop

        sell_target_hit = low <= sell_target
        sell_stop_hit = high >= sell_stop

        print(
            f"{step + 1}. {data.index[position]} | "
            f"O={candle['Open']:.2f} "
            f"H={high:.2f} "
            f"L={low:.2f} "
            f"C={candle['Close']:.2f}"
        )

        if buy_target_hit:
            print("   -> BUY TARGET HIT")
        if buy_stop_hit:
            print("   -> BUY STOP HIT")
        if sell_target_hit:
            print("   -> SELL TARGET HIT")
        if sell_stop_hit:
            print("   -> SELL STOP HIT")

        # Same candle ambiguity
        if buy_target_hit and buy_stop_hit:
            result = 0
            reason = "BUY target and BUY stop hit in same candle"
            break

        if sell_target_hit and sell_stop_hit:
            result = 0
            reason = "SELL target and SELL stop hit in same candle"
            break

        if buy_target_hit and sell_target_hit:
            result = 0
            reason = "BUY and SELL targets hit in same candle"
            break

        if buy_target_hit:
            result = 1
            reason = "BUY target reached first"
            break

        if sell_target_hit:
            result = -1
            reason = "SELL target reached first"
            break

        if buy_stop_hit:
            result = 0
            reason = "BUY stop reached before BUY target"
            break

        if sell_stop_hit:
            result = 0
            reason = "SELL stop reached before SELL target"
            break

    label = {
        -1: "SELL",
        0: "NO TRADE",
        1: "BUY",
    }[result]

    print()
    print("-" * 80)
    print("RESULT")
    print("-" * 80)

    print(f"Label  : {label}")
    print(f"Reason : {reason}")


def main() -> None:
    print("=" * 80)
    print("TRADE TARGET AUDIT")
    print("=" * 80)

    data = get_historical_data(
        SYMBOL,
        period=PERIOD,
        interval=INTERVAL,
    )

    data = add_technical_indicators(data)

    target_data = create_trade_target(data)

    valid = target_data.dropna(
        subset=["Trade_Target"]
    )

    target_positions = []

    for i in range(len(valid)):
        value = int(valid.iloc[i]["Trade_Target"])

        if value != 0:
            original_time = valid.index[i]

            original_position = data.index.get_loc(
                original_time
            )

            target_positions.append(
                original_position
            )

    # Audit up to 2 SELL and 2 BUY examples.
    sell_count = 0
    buy_count = 0

    for position in target_positions:
        label = int(
            target_data.iloc[position]["Trade_Target"]
        )

        if label == -1 and sell_count < 2:
            audit_example(target_data, position)
            sell_count += 1

        elif label == 1 and buy_count < 2:
            audit_example(target_data, position)
            buy_count += 1

        if sell_count >= 2 and buy_count >= 2:
            break


if __name__ == "__main__":
    main()