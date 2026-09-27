from __future__ import annotations

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier

from app.data.market_data import get_historical_data
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}


CANDIDATES = {
    "A_30m_020": {
        "horizon": 6,
        "target": 0.0020,
        "stop": 0.0020,
    },
    "B_30m_030": {
        "horizon": 6,
        "target": 0.0030,
        "stop": 0.0030,
    },
    "C_60m_030": {
        "horizon": 12,
        "target": 0.0030,
        "stop": 0.0030,
    },
}


def create_target(
    data: pd.DataFrame,
    horizon: int,
    threshold: float,
) -> pd.Series:

    entry = data["Open"].shift(-1)

    future = data["Close"].shift(
        -(horizon + 1)
    )

    future_return = (
        future / entry
    ) - 1

    target = pd.Series(
        0,
        index=data.index,
        dtype="int64",
    )

    target[
        future_return >= threshold
    ] = 1

    target[
        future_return <= -threshold
    ] = -1

    target[
        future_return.isna()
    ] = pd.NA

    return target.astype("Int64")


def train_and_predict(
    data: pd.DataFrame,
    target: pd.Series,
):

    dataset = data[
        INTRADAY_FEATURE_COLUMNS
    ].copy()

    dataset["Target"] = target

    dataset = dataset.dropna()

    total = len(dataset)

    train_end = int(
        total * 0.70
    )

    validation_end = int(
        total * 0.85
    )

    train = dataset.iloc[
        :train_end
    ]

    test = dataset.iloc[
        validation_end:
    ]

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train[INTRADAY_FEATURE_COLUMNS],
        train["Target"].astype(int),
    )

    predictions = model.predict(
        test[INTRADAY_FEATURE_COLUMNS]
    )

    return test, predictions


def simulate_trade(
    data: pd.DataFrame,
    position: int,
    signal: int,
    horizon: int,
    target_pct: float,
    stop_pct: float,
):

    start = position + 1
    end = start + horizon

    if end > len(data):
        return None

    future = data.iloc[start:end]

    if len(future) < horizon:
        return None

    entry = float(
        future.iloc[0]["Open"]
    )

    if signal == 1:

        target = (
            entry * (1 + target_pct)
        )

        stop = (
            entry * (1 - stop_pct)
        )

    else:

        target = (
            entry * (1 - target_pct)
        )

        stop = (
            entry * (1 + stop_pct)
        )

    exit_price = None
    reason = None
    ambiguous = False

    for timestamp, candle in future.iterrows():

        high = float(candle["High"])
        low = float(candle["Low"])

        if signal == 1:

            target_hit = high >= target
            stop_hit = low <= stop

        else:

            target_hit = low <= target
            stop_hit = high >= stop

        if target_hit and stop_hit:

            ambiguous = True

            # Conservative assumption.
            exit_price = stop
            reason = "STOP_AMBIGUOUS"

            break

        if target_hit:

            exit_price = target
            reason = "TARGET"

            break

        if stop_hit:

            exit_price = stop
            reason = "STOP"

            break

    if exit_price is None:

        exit_price = float(
            future.iloc[-1]["Close"]
        )

        reason = "TIME_EXIT"

    if signal == 1:

        gross_return = (
            exit_price / entry
        ) - 1

    else:

        gross_return = (
            entry / exit_price
        ) - 1

    return {
        "Signal": signal,
        "Gross_Return": gross_return,
        "Exit_Reason": reason,
        "Ambiguous": ambiguous,
    }


def calculate_stats(
    trades: pd.DataFrame,
):

    if trades.empty:

        return {
            "Trades": 0,
            "WinRate": 0,
            "Return": 0,
            "PF": 0,
            "MaxDD": 0,
        }

    returns = trades[
        "Gross_Return"
    ]

    wins = returns[
        returns > 0
    ]

    losses = returns[
        returns <= 0
    ]

    gross_profit = wins.sum()

    gross_loss = abs(
        losses.sum()
    )

    if gross_loss > 0:
        pf = (
            gross_profit
            / gross_loss
        )
    else:
        pf = np.inf

    equity = (
        1 + returns
    ).cumprod()

    running_max = equity.cummax()

    drawdown = (
        equity / running_max
    ) - 1

    return {
        "Trades": len(trades),

        "WinRate":
            (returns > 0).mean(),

        "Return":
            returns.sum(),

        "PF":
            pf,

        "MaxDD":
            drawdown.min(),
    }


def run_candidate(
    candidate_name: str,
    config: dict,
):

    horizon = config["horizon"]
    target_pct = config["target"]
    stop_pct = config["stop"]

    all_trades = []

    print()
    print("=" * 70)
    print(candidate_name)
    print("=" * 70)

    print(
        f"Horizon : {horizon * 5} minutes"
    )

    print(
        f"Target  : {target_pct:.2%}"
    )

    print(
        f"Stop    : {stop_pct:.2%}"
    )

    for stock_name, symbol in STOCKS.items():

        print(
            f"Testing {stock_name}..."
        )

        data = get_historical_data(
            symbol,
            period="1mo",
            interval="5m",
        )

        if data.empty:
            continue

        data = add_technical_indicators(
            data
        )

        target = create_target(
            data,
            horizon,
            target_pct,
        )

        test, predictions = train_and_predict(
            data,
            target,
        )

        for timestamp, prediction in zip(
            test.index,
            predictions,
        ):

            signal = int(prediction)

            if signal == 0:
                continue

            try:
                position = data.index.get_loc(
                    timestamp
                )
            except KeyError:
                continue

            trade = simulate_trade(
                data,
                position,
                signal,
                horizon,
                target_pct,
                stop_pct,
            )

            if trade is not None:

                trade["Stock"] = stock_name

                all_trades.append(
                    trade
                )

    return pd.DataFrame(
        all_trades
    )


def main():

    print("#" * 70)
    print(
        "CANDIDATE A / B / C "
        "TRADING COMPARISON"
    )
    print("#" * 70)

    results = []

    for candidate_name, config in CANDIDATES.items():

        trades = run_candidate(
            candidate_name,
            config,
        )

        stats = calculate_stats(
            trades
        )

        results.append({
            "Candidate":
                candidate_name,

            "Trades":
                stats["Trades"],

            "Win_Rate":
                stats["WinRate"],

            "Gross_Return":
                stats["Return"],

            "Profit_Factor":
                stats["PF"],

            "Max_Drawdown":
                stats["MaxDD"],
        })

        print()
        print(
            f"{candidate_name}"
        )

        print(
            f"Trades       : "
            f"{stats['Trades']}"
        )

        print(
            f"Win rate     : "
            f"{stats['WinRate']:.2%}"
        )

        print(
            f"Gross return : "
            f"{stats['Return']:.2%}"
        )

        print(
            f"Profit factor: "
            f"{stats['PF']:.3f}"
        )

        print(
            f"Max drawdown : "
            f"{stats['MaxDD']:.2%}"
        )

        if not trades.empty:

            print()
            print(
                "By stock:"
            )

            for stock in STOCKS:

                stock_trades = trades[
                    trades["Stock"]
                    == stock
                ]

                stock_stats = calculate_stats(
                    stock_trades
                )

                print(
                    f"{stock:<12}"
                    f" Trades={stock_stats['Trades']:<4}"
                    f" Win={stock_stats['WinRate']:>7.2%}"
                    f" Return={stock_stats['Return']:>8.2%}"
                    f" PF={stock_stats['PF']:>6.3f}"
                )

    summary = pd.DataFrame(
        results
    )

    print()
    print("#" * 70)
    print(
        "FINAL COMPARISON"
    )
    print("#" * 70)

    print()

    print(
        summary.to_string(
            index=False,
            formatters={
                "Win_Rate":
                    lambda x:
                    f"{x:.2%}",

                "Gross_Return":
                    lambda x:
                    f"{x:.2%}",

                "Profit_Factor":
                    lambda x:
                    f"{x:.3f}",

                "Max_Drawdown":
                    lambda x:
                    f"{x:.2%}",
            },
        )
    )

    summary.to_csv(
        "candidate_comparison_results.csv",
        index=False,
    )

    print()

    print(
        "Saved:"
    )

    print(
        "candidate_comparison_results.csv"
    )


if __name__ == "__main__":
    main()