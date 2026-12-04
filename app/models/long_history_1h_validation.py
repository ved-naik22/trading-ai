from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators

warnings.filterwarnings("ignore")


# ============================================================
# SETTINGS
# ============================================================

STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}


# Locked strategy from previous experiments
TARGET_PCT = 0.0030       # 0.30%
STOP_PCT = 0.0030         # 0.30%
HORIZON = 1                # 1 hourly candle
CONFIDENCE_THRESHOLD = 0.55


# Walk-forward settings
TRAIN_BARS = 500
TEST_BARS = 100
STEP_BARS = 100


# Random Forest settings
RANDOM_STATE = 42


FEATURE_COLUMNS = [
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "ROC_10",
    "ATR_14",
    "ATR_Percent",
    "BB_Width",
    "BB_Position",
    "Volatility_20D",
    "Volume_Ratio",
    "OBV",
    "Price_vs_SMA20",
    "Price_vs_SMA50",
    "Price_vs_SMA200",
    "Price_vs_EMA20",
    "EMA9_vs_EMA20",
    "EMA20_vs_EMA50",
    "SMA50_vs_SMA200",
]


# ============================================================
# DOWNLOAD LONG HISTORY
# ============================================================

def download_data(symbol: str) -> pd.DataFrame:

    print(f"Downloading {symbol}...")

    data = yf.download(
        symbol,
        period="max",
        interval="1h",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(
            f"No data returned for {symbol}"
        )

    # Handle yfinance MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):

        data.columns = [
            column[0]
            for column in data.columns
        ]

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = [
        column
        for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    data = data[
        required
    ].copy()

    data = data.dropna()

    return data


# ============================================================
# TARGET CREATION
# ============================================================

def create_target(
    data: pd.DataFrame,
) -> pd.DataFrame:

    df = data.copy()

    future_close = (
        df["Close"]
        .shift(-HORIZON)
    )

    # Return from NEXT candle open
    entry_price = (
        df["Open"]
        .shift(-1)
    )

    future_return = (
        future_close / entry_price
    ) - 1.0

    target = np.where(
        future_return >= TARGET_PCT,
        "BUY",
        np.where(
            future_return <= -TARGET_PCT,
            "SELL",
            "NO TRADE",
        ),
    )

    df["Future_Return"] = future_return
    df["Target"] = target

    return df


# ============================================================
# PREPARE DATASET
# ============================================================

def prepare_dataset(
    data: pd.DataFrame,
) -> pd.DataFrame:

    df = data.copy()

    print("Adding technical indicators...")

    df = add_technical_indicators(df)

    df = create_target(df)

    available_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature in df.columns
    ]

    if len(available_features) < 10:
        raise ValueError(
            "Too few feature columns available."
        )

    df = df.dropna(
        subset=available_features + [
            "Target"
        ]
    )

    return df


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    train_data: pd.DataFrame,
    features: list[str],
) -> RandomForestClassifier:

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        train_data[features],
        train_data["Target"],
    )

    return model


# ============================================================
# SIMULATE ONE TRADE
# ============================================================

def simulate_trade(
    data: pd.DataFrame,
    signal_index: int,
) -> dict | None:

    entry_index = signal_index + 1

    if entry_index >= len(data):
        return None

    entry = float(
        data["Open"].iloc[entry_index]
    )

    if not np.isfinite(entry):
        return None

    target_price = (
        entry * (1.0 - TARGET_PCT)
    )

    stop_price = (
        entry * (1.0 + STOP_PCT)
    )

    # Since this is 1-hour horizon,
    # inspect the next hourly candle.
    exit_index = entry_index

    high = float(
        data["High"].iloc[exit_index]
    )

    low = float(
        data["Low"].iloc[exit_index]
    )

    target_hit = (
        low <= target_price
    )

    stop_hit = (
        high >= stop_price
    )

    # Conservative treatment when both
    # target and stop are touched.
    if target_hit and stop_hit:

        return {
            "gross_return": -STOP_PCT,
            "exit_reason": "STOP_AMBIGUOUS",
        }

    if target_hit:

        return {
            "gross_return": TARGET_PCT,
            "exit_reason": "TARGET",
        }

    if stop_hit:

        return {
            "gross_return": -STOP_PCT,
            "exit_reason": "STOP",
        }

    # Time exit
    exit_price = float(
        data["Close"].iloc[exit_index]
    )

    gross_return = (
        entry / exit_price
    ) - 1.0

    return {
        "gross_return": gross_return,
        "exit_reason": "TIME_EXIT",
    }


# ============================================================
# WALK-FORWARD TEST
# ============================================================

def walk_forward_test(
    data: pd.DataFrame,
    features: list[str],
) -> list[dict]:

    all_trades = []

    n = len(data)

    train_start = 0

    while True:

        train_end = (
            train_start
            + TRAIN_BARS
        )

        test_end = (
            train_end
            + TEST_BARS
        )

        if test_end >= n:
            break

        train_data = data.iloc[
            train_start:train_end
        ].copy()

        test_data = data.iloc[
            train_end:test_end
        ].copy()

        if len(train_data) < TRAIN_BARS:
            break

        if len(test_data) == 0:
            break

        # Need all classes in training
        # for probability estimates.
        if (
            train_data["Target"]
            .nunique()
            < 2
        ):
            train_start += STEP_BARS
            continue

        model = train_model(
            train_data,
            features,
        )

        predictions = model.predict(
            test_data[features]
        )

        probabilities = (
            model.predict_proba(
                test_data[features]
            )
        )

        classes = list(
            model.classes_
        )

        for local_index, prediction in enumerate(
            predictions
        ):

            # ------------------------------------------------
            # LOCKED FILTER
            # SELL ONLY
            # CONFIDENCE >= 55%
            # ------------------------------------------------

            if prediction != "SELL":
                continue

            probability_row = (
                probabilities[
                    local_index
                ]
            )

            confidence = float(
                np.max(
                    probability_row
                )
            )

            if (
                confidence
                < CONFIDENCE_THRESHOLD
            ):
                continue

            # Convert test-local index
            # into original data index.
            global_index = (
                train_end
                + local_index
            )

            result = simulate_trade(
                data,
                global_index,
            )

            if result is None:
                continue

            all_trades.append(
                {
                    "timestamp": data.index[
                        global_index
                    ],
                    "confidence": confidence,
                    "gross_return": result[
                        "gross_return"
                    ],
                    "exit_reason": result[
                        "exit_reason"
                    ],
                }
            )

        print(
            f"Walk-forward window "
            f"{train_start}:{train_end} "
            f"-> {train_end}:{test_end} "
            f"| Trades so far: "
            f"{len(all_trades)}"
        )

        train_start += STEP_BARS

    return all_trades


# ============================================================
# STATISTICS
# ============================================================

def calculate_stats(
    trades: list[dict],
) -> dict:

    if not trades:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "return": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }

    returns = np.array(
        [
            trade["gross_return"]
            for trade in trades
        ],
        dtype=float,
    )

    wins = returns[
        returns > 0
    ]

    losses = returns[
        returns < 0
    ]

    win_rate = (
        len(wins)
        / len(returns)
    )

    gross_profit = wins.sum()

    gross_loss = abs(
        losses.sum()
    )

    if gross_loss > 0:

        profit_factor = (
            gross_profit
            / gross_loss
        )

    else:

        profit_factor = np.inf

    equity = np.cumsum(
        returns
    )

    running_max = np.maximum.accumulate(
        equity
    )

    drawdown = (
        equity - running_max
    )

    return {
        "trades": len(returns),
        "win_rate": win_rate,
        "return": returns.sum(),
        "profit_factor": profit_factor,
        "max_drawdown": drawdown.min(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("#" * 80)
    print(
        "LONG-HISTORY 1H WALK-FORWARD VALIDATION"
    )
    print("#" * 80)

    print()
    print(
        "LOCKED STRATEGY:"
    )

    print(
        "SELL ONLY"
    )

    print(
        "Confidence >= 55%"
    )

    print(
        "Target = 0.30%"
    )

    print(
        "Stop = 0.30%"
    )

    print(
        "1-hour horizon"
    )

    print(
        f"Train = {TRAIN_BARS} bars"
    )

    print(
        f"Test = {TEST_BARS} bars"
    )

    print(
        f"Step = {STEP_BARS} bars"
    )

    combined_trades = []

    per_stock_results = []

    # ========================================================
    # STOCK LOOP
    # ========================================================

    for stock, symbol in STOCKS.items():

        print()
        print("=" * 80)
        print(stock)
        print("=" * 80)

        try:

            raw_data = download_data(
                symbol
            )

            print(
                f"Raw rows: {len(raw_data)}"
            )

            prepared = prepare_dataset(
                raw_data
            )

            print(
                f"Usable rows: {len(prepared)}"
            )

            features = [
                feature
                for feature
                in FEATURE_COLUMNS
                if feature in prepared.columns
            ]

            print(
                f"Features: {len(features)}"
            )

            trades = walk_forward_test(
                prepared,
                features,
            )

            stats = calculate_stats(
                trades
            )

            print()
            print(
                f"{stock} RESULTS"
            )

            print(
                f"Trades: "
                f"{stats['trades']}"
            )

            print(
                f"Win rate: "
                f"{stats['win_rate'] * 100:.2f}%"
            )

            print(
                f"Gross return: "
                f"{stats['return'] * 100:.2f}%"
            )

            print(
                f"Profit factor: "
                f"{stats['profit_factor']:.3f}"
            )

            print(
                f"Max drawdown: "
                f"{stats['max_drawdown'] * 100:.2f}%"
            )

            for trade in trades:

                trade["stock"] = stock

            combined_trades.extend(
                trades
            )

            per_stock_results.append(
                {
                    "stock": stock,
                    **stats,
                }
            )

        except Exception as exc:

            print(
                f"ERROR for {stock}: "
                f"{exc}"
            )

    # ========================================================
    # COMBINED RESULTS
    # ========================================================

    print()
    print("#" * 80)
    print(
        "COMBINED WALK-FORWARD RESULTS"
    )
    print("#" * 80)

    combined_stats = calculate_stats(
        combined_trades
    )

    print()
    print(
        f"Trades: "
        f"{combined_stats['trades']}"
    )

    print(
        f"Win rate: "
        f"{combined_stats['win_rate'] * 100:.2f}%"
    )

    print(
        f"Gross return: "
        f"{combined_stats['return'] * 100:.2f}%"
    )

    print(
        f"Profit factor: "
        f"{combined_stats['profit_factor']:.3f}"
    )

    print(
        f"Max drawdown: "
        f"{combined_stats['max_drawdown'] * 100:.2f}%"
    )

    # ========================================================
    # COST SENSITIVITY
    # ========================================================

    print()
    print("#" * 80)
    print(
        "COST SENSITIVITY"
    )
    print("#" * 80)

    costs = {
        "ZERO_COST": 0.0000,
        "0.025%": 0.00025,
        "0.05%": 0.0005,
        "0.075%": 0.00075,
        "0.10%": 0.0010,
        "0.15%": 0.0015,
        "0.20%": 0.0020,
    }

    if combined_trades:

        gross_returns = np.array(
            [
                trade[
                    "gross_return"
                ]
                for trade
                in combined_trades
            ]
        )

        for name, cost in costs.items():

            net_returns = (
                gross_returns
                - cost
            )

            wins = net_returns[
                net_returns > 0
            ]

            losses = net_returns[
                net_returns < 0
            ]

            if len(losses) > 0:

                pf = (
                    wins.sum()
                    / abs(losses.sum())
                )

            else:

                pf = np.inf

            equity = np.cumsum(
                net_returns
            )

            running_max = (
                np.maximum.accumulate(
                    equity
                )
            )

            dd = (
                equity
                - running_max
            )

            print(
                f"{name:<12}"
                f" Trades={len(net_returns):4d}"
                f" Win={np.mean(net_returns > 0) * 100:7.2f}%"
                f" Net={net_returns.sum() * 100:9.2f}%"
                f" PF={pf:7.3f}"
                f" DD={dd.min() * 100:9.2f}%"
            )

    # ========================================================
    # EXIT BREAKDOWN
    # ========================================================

    print()
    print("#" * 80)
    print(
        "EXIT BREAKDOWN"
    )
    print("#" * 80)

    if combined_trades:

        exit_df = pd.DataFrame(
            combined_trades
        )

        for reason in sorted(
            exit_df[
                "exit_reason"
            ].unique()
        ):

            subset = exit_df[
                exit_df[
                    "exit_reason"
                ]
                == reason
            ]

            returns = subset[
                "gross_return"
            ]

            print(
                f"{reason:<18}"
                f" Trades={len(subset):4d}"
                f" Return={returns.sum() * 100:9.2f}%"
                f" Avg={returns.mean() * 100:8.4f}%"
            )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    pd.DataFrame(
        per_stock_results
    ).to_csv(
        "long_history_1h_results.csv",
        index=False,
    )

    pd.DataFrame(
        combined_trades
    ).to_csv(
        "long_history_1h_trades.csv",
        index=False,
    )

    print()
    print("#" * 80)
    print("Saved:")
    print("long_history_1h_results.csv")
    print("long_history_1h_trades.csv")
    print("#" * 80)


if __name__ == "__main__":
    main()
    