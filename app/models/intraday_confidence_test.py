from pathlib import Path

import pandas as pd


TEST_FILE = Path(
    "data/intraday/"
    "intraday_test_predictions.csv"
)

TARGET_PCT = 0.30
STOP_PCT = 0.20


# Confidence levels to test
THRESHOLDS = [
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
]


def profit_factor(returns):

    gross_profit = returns[
        returns > 0
    ].sum()

    gross_loss = abs(
        returns[
            returns < 0
        ].sum()
    )

    if gross_loss == 0:

        return float("inf")

    return gross_profit / gross_loss


def max_drawdown(returns):

    equity = (
        1 + returns / 100
    ).cumprod()

    peak = equity.cummax()

    drawdown = (
        equity / peak - 1
    ) * 100

    return drawdown.min()


def simulate_trade(
    data,
    position,
    signal,
    horizon=6,
):

    future = data.iloc[
        position + 1:
        position + 1 + horizon
    ]

    if future.empty:

        return None

    entry = float(
        data["Close"].iloc[position]
    )

    if signal == "BUY":

        target = (
            entry
            * (1 + TARGET_PCT / 100)
        )

        stop = (
            entry
            * (1 - STOP_PCT / 100)
        )

    else:

        target = (
            entry
            * (1 - TARGET_PCT / 100)
        )

        stop = (
            entry
            * (1 + STOP_PCT / 100)
        )

    for _, candle in future.iterrows():

        high = float(
            candle["High"]
        )

        low = float(
            candle["Low"]
        )

        if signal == "BUY":

            target_hit = (
                high >= target
            )

            stop_hit = (
                low <= stop
            )

        else:

            target_hit = (
                low <= target
            )

            stop_hit = (
                high >= stop
            )

        # Conservative treatment
        # when both are touched.
        if target_hit and stop_hit:

            return -STOP_PCT

        if target_hit:

            return TARGET_PCT

        if stop_hit:

            return -STOP_PCT

    # Neither target nor stop
    # was reached.
    return 0.0


def test_threshold(
    data,
    threshold,
):

    trades = []

    occupied_until = -1

    for i, (_, row) in enumerate(
        data.iterrows()
    ):

        # Prevent overlapping trades.
        if i <= occupied_until:

            continue

        buy_probability = float(
            row["Prob_Buy"]
        )

        sell_probability = float(
            row["Prob_Sell"]
        )

        signal = None

        confidence = 0.0

        # BUY
        if (
            buy_probability >= threshold
            and buy_probability > sell_probability
        ):

            signal = "BUY"
            confidence = buy_probability

        # SELL
        elif (
            sell_probability >= threshold
            and sell_probability > buy_probability
        ):

            signal = "SELL"
            confidence = sell_probability

        if signal is None:

            continue

        result = simulate_trade(
            data,
            i,
            signal,
            horizon=6,
        )

        if result is None:

            continue

        trades.append(
            {
                "Time": data.index[i],
                "Signal": signal,
                "Confidence": confidence,
                "Return": result,
            }
        )

        occupied_until = i + 6

    trades = pd.DataFrame(
        trades
    )

    if trades.empty:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "pnl": 0.0,
            "profit_factor": 0.0,
            "drawdown": 0.0,
        }

    returns = trades[
        "Return"
    ]

    wins = (
        returns > 0
    ).sum()

    return {
        "trades": len(trades),
        "win_rate":
            wins / len(trades) * 100,
        "pnl":
            returns.sum(),
        "profit_factor":
            profit_factor(returns),
        "drawdown":
            max_drawdown(returns),
    }


def main():

    print()
    print("=" * 70)
    print("INTRADAY CONFIDENCE TEST")
    print("=" * 70)

    if not TEST_FILE.exists():

        raise FileNotFoundError(
            f"Missing:\n{TEST_FILE}\n\n"
            "Run intraday_target_model first."
        )

    data = pd.read_csv(
        TEST_FILE,
        index_col=0,
        parse_dates=True,
    )

    print(
        f"Prediction rows: {len(data)}"
    )

    print()
    print(
        "Testing confidence thresholds..."
    )

    print()

    print(
        f"{'Threshold':>10} "
        f"{'Trades':>8} "
        f"{'Win %':>10} "
        f"{'P&L %':>10} "
        f"{'PF':>8} "
        f"{'DD %':>10}"
    )

    print("-" * 62)

    results = []

    for threshold in THRESHOLDS:

        result = test_threshold(
            data,
            threshold,
        )

        results.append(
            {
                "threshold": threshold,
                **result,
            }
        )

        pf = result[
            "profit_factor"
        ]

        if pf == float("inf"):

            pf_text = "INF"

        else:

            pf_text = f"{pf:.3f}"

        print(
            f"{threshold:10.2f} "
            f"{result['trades']:8d} "
            f"{result['win_rate']:10.2f} "
            f"{result['pnl']:10.2f} "
            f"{pf_text:>8} "
            f"{result['drawdown']:10.2f}"
        )

    results_df = pd.DataFrame(
        results
    )

    # Prefer positive P&L with
    # at least 5 trades.
    valid = results_df[
        (results_df["trades"] >= 5)
        &
        (results_df["pnl"] > 0)
    ]

    if not valid.empty:

        best = valid.sort_values(
            [
                "pnl",
                "profit_factor",
            ],
            ascending=False,
        ).iloc[0]

        print()
        print(
            "=" * 70
        )

        print(
            "BEST VALIDATED THRESHOLD"
        )

        print(
            "=" * 70
        )

        print(
            f"Threshold    : "
            f"{best['threshold']:.2f}"
        )

        print(
            f"Trades       : "
            f"{int(best['trades'])}"
        )

        print(
            f"Win rate     : "
            f"{best['win_rate']:.2f}%"
        )

        print(
            f"P&L          : "
            f"{best['pnl']:.2f}%"
        )

        print(
            f"Profit factor: "
            f"{best['profit_factor']:.3f}"
        )

        print(
            f"Drawdown     : "
            f"{best['drawdown']:.2f}%"
        )

    else:

        print()
        print(
            "No confidence threshold "
            "produced a positive result "
            "with at least 5 trades."
        )

    output = Path(
        "data/intraday/"
        "intraday_confidence_results.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        output,
        index=False,
    )

    print()
    print(
        f"Results saved: {output}"
    )


if __name__ == "__main__":
    main()