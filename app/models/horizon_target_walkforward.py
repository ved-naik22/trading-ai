from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators


# ============================================================
# WARNING CONTROL
# ============================================================

warnings.filterwarnings("ignore")


# ============================================================
# STOCKS
# ============================================================

STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}


# ============================================================
# EXPERIMENT DESIGNS
# ============================================================
#
# target = profit target for SELL
# stop   = stop-loss for SELL
# horizon = number of hourly candles held
#
# Example:
# 0.0050 = 0.50%
#
# ============================================================

DESIGNS = {
    "A_1H_030_030": {
        "horizon": 1,
        "target": 0.0030,
        "stop": 0.0030,
    },

    "B_2H_050_030": {
        "horizon": 2,
        "target": 0.0050,
        "stop": 0.0030,
    },

    "C_2H_050_050": {
        "horizon": 2,
        "target": 0.0050,
        "stop": 0.0050,
    },

    "D_3H_075_050": {
        "horizon": 3,
        "target": 0.0075,
        "stop": 0.0050,
    },

    "E_3H_100_075": {
        "horizon": 3,
        "target": 0.0100,
        "stop": 0.0075,
    },
}


# ============================================================
# WALK-FORWARD SETTINGS
# ============================================================

TRAIN_BARS = 500
TEST_BARS = 100
STEP_BARS = 100


# ============================================================
# SIGNAL SETTINGS
# ============================================================

# SELL only
CONFIDENCE_THRESHOLD = 0.55


# ============================================================
# RANDOM FOREST SETTINGS
# ============================================================

N_ESTIMATORS = 500
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 8

# IMPORTANT:
# Previously this was -1.
# -1 = use every CPU core.
#
# We use 2 workers to prevent the machine/terminal
# from becoming overloaded.
N_JOBS = 2

RANDOM_STATE = 42


# ============================================================
# FEATURES
# ============================================================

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
# DOWNLOAD DATA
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
# CREATE TARGET
# ============================================================

def create_target(
    data: pd.DataFrame,
    horizon: int,
    target_pct: float,
) -> pd.DataFrame:

    df = data.copy()

    # Entry happens at the NEXT candle OPEN.
    entry_price = (
        df["Open"].shift(-1)
    )

    # Future close after the selected horizon.
    future_close = (
        df["Close"].shift(-horizon)
    )

    future_return = (
        future_close / entry_price
    ) - 1.0

    df["Future_Return"] = future_return

    # Classification target.
    #
    # BUY:
    # future return >= target
    #
    # SELL:
    # future return <= -target
    #
    # Otherwise:
    # NO TRADE

    df["Target"] = np.where(
        future_return >= target_pct,
        "BUY",
        np.where(
            future_return <= -target_pct,
            "SELL",
            "NO TRADE",
        ),
    )

    return df


# ============================================================
# PREPARE DATASET
# ============================================================

def prepare_dataset(
    raw_data: pd.DataFrame,
    horizon: int,
    target_pct: float,
) -> tuple[pd.DataFrame, list[str]]:

    df = raw_data.copy()

    # Add technical indicators.
    df = add_technical_indicators(
        df
    )

    # Add classification target.
    df = create_target(
        df,
        horizon,
        target_pct,
    )

    # Keep only features that exist.
    features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature in df.columns
    ]

    # Remove rows with incomplete indicators.
    df = df.dropna(
        subset=features + ["Target"]
    )

    return df, features


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

def train_model(
    train_data: pd.DataFrame,
    features: list[str],
) -> RandomForestClassifier:

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )

    model.fit(
        train_data[features],
        train_data["Target"],
    )

    return model


# ============================================================
# SIMULATE SELL TRADE
# ============================================================

def simulate_sell_trade(
    data: pd.DataFrame,
    signal_index: int,
    horizon: int,
    target_pct: float,
    stop_pct: float,
) -> dict | None:

    # Entry happens on the next candle.
    entry_index = signal_index + 1

    if entry_index >= len(data):
        return None

    entry = float(
        data["Open"].iloc[entry_index]
    )

    if (
        not np.isfinite(entry)
        or entry <= 0
    ):
        return None

    # SELL:
    #
    # Profit when price falls.
    #
    # Example:
    # Entry = 100
    # Target 0.50%
    # Target price = 99.50

    target_price = (
        entry * (1.0 - target_pct)
    )

    # Stop is above entry.
    stop_price = (
        entry * (1.0 + stop_pct)
    )

    # Last candle available for this trade.
    last_index = min(
        entry_index + horizon - 1,
        len(data) - 1,
    )

    # --------------------------------------------------------
    # Check target/stop
    # --------------------------------------------------------

    for j in range(
        entry_index,
        last_index + 1,
    ):

        high = float(
            data["High"].iloc[j]
        )

        low = float(
            data["Low"].iloc[j]
        )

        target_hit = (
            low <= target_price
        )

        stop_hit = (
            high >= stop_price
        )

        # ----------------------------------------------------
        # Same candle hits both target and stop.
        #
        # We use the conservative assumption:
        # STOP.
        # ----------------------------------------------------

        if (
            target_hit
            and stop_hit
        ):

            return {
                "gross_return": -stop_pct,
                "exit_reason": "STOP_AMBIGUOUS",
            }

        # Target hit.
        if target_hit:

            return {
                "gross_return": target_pct,
                "exit_reason": "TARGET",
            }

        # Stop hit.
        if stop_hit:

            return {
                "gross_return": -stop_pct,
                "exit_reason": "STOP",
            }

    # --------------------------------------------------------
    # Time exit
    # --------------------------------------------------------

    final_close = float(
        data["Close"].iloc[last_index]
    )

    # SELL return:
    #
    # Entry = 100
    # Exit = 99.70
    #
    # Return = 100 / 99.70 - 1
    #
    # Positive = profit
    # Negative = loss

    gross_return = (
        entry / final_close
    ) - 1.0

    return {
        "gross_return": gross_return,
        "exit_reason": "TIME_EXIT",
    }


# ============================================================
# WALK-FORWARD TEST
# ============================================================

def walk_forward(
    data: pd.DataFrame,
    features: list[str],
    horizon: int,
    target_pct: float,
    stop_pct: float,
) -> list[dict]:

    trades = []

    n = len(data)

    train_start = 0

    window_number = 0

    while True:

        train_end = (
            train_start
            + TRAIN_BARS
        )

        test_end = (
            train_end
            + TEST_BARS
        )

        # Not enough data for another test window.
        if test_end >= n:
            break

        window_number += 1

        train_data = data.iloc[
            train_start:train_end
        ]

        test_data = data.iloc[
            train_end:test_end
        ]

        # Need at least two classes.
        if (
            train_data["Target"]
            .nunique()
            < 2
        ):

            train_start += STEP_BARS

            continue

        # ----------------------------------------------------
        # Train only on historical data.
        # ----------------------------------------------------

        model = train_model(
            train_data,
            features,
        )

        # ----------------------------------------------------
        # Predict the future test window.
        # ----------------------------------------------------

        predictions = model.predict(
            test_data[features]
        )

        probabilities = (
            model.predict_proba(
                test_data[features]
            )
        )

        # ----------------------------------------------------
        # Process each test signal.
        # ----------------------------------------------------

        for local_index, prediction in enumerate(
            predictions
        ):

            # =================================================
            # SELL ONLY
            # =================================================

            if prediction != "SELL":
                continue

            # =================================================
            # CONFIDENCE
            # =================================================

            confidence = float(
                np.max(
                    probabilities[
                        local_index
                    ]
                )
            )

            if (
                confidence
                < CONFIDENCE_THRESHOLD
            ):
                continue

            # Convert local test position
            # into global dataset position.
            global_index = (
                train_end
                + local_index
            )

            # =================================================
            # SIMULATE TRADE
            # =================================================

            result = simulate_sell_trade(
                data,
                global_index,
                horizon,
                target_pct,
                stop_pct,
            )

            if result is None:
                continue

            trades.append(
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

                    "walk_forward_window":
                        window_number,
                }
            )

        # Move forward without overlapping
        # test windows.
        train_start += STEP_BARS

    return trades


# ============================================================
# CALCULATE PERFORMANCE
# ============================================================

def calculate_stats(
    trades: list[dict],
    cost: float = 0.0,
) -> dict:

    if not trades:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "net_return": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }

    gross = np.array(
        [
            trade["gross_return"]
            for trade in trades
        ],
        dtype=float,
    )

    # Cost is round-trip cost per trade.
    net = gross - cost

    # --------------------------------------------------------
    # Win rate
    # --------------------------------------------------------

    wins = net[
        net > 0
    ]

    losses = net[
        net < 0
    ]

    # --------------------------------------------------------
    # Profit factor
    # --------------------------------------------------------

    if len(losses) > 0:

        profit_factor = (
            wins.sum()
            / abs(losses.sum())
        )

    else:

        profit_factor = np.inf

    # --------------------------------------------------------
    # Equity curve
    # --------------------------------------------------------

    equity = np.cumsum(
        net
    )

    running_max = np.maximum.accumulate(
        equity
    )

    drawdown = (
        equity - running_max
    )

    return {
        "trades": len(net),

        "win_rate": np.mean(
            net > 0
        ),

        "net_return": net.sum(),

        "profit_factor": profit_factor,

        "max_drawdown": drawdown.min(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("#" * 88)
    print(
        "HORIZON + TARGET WALK-FORWARD TEST"
    )
    print("#" * 88)

    print()

    print(
        "Direction: SELL ONLY"
    )

    print(
        "Confidence >= 55%"
    )

    print(
        "No strategy selection from test data"
    )

    print(
        f"Random Forest trees: {N_ESTIMATORS}"
    )

    print(
        f"Random Forest workers: {N_JOBS}"
    )

    print()

    all_results = []

    all_trades = []

    # ========================================================
    # STOCK LOOP
    # ========================================================

    for stock, symbol in STOCKS.items():

        print()
        print("=" * 88)
        print(stock)
        print("=" * 88)

        try:

            raw_data = download_data(
                symbol
            )

            print(
                f"Raw rows: {len(raw_data)}"
            )

        except Exception as exc:

            print(
                f"Download error: {exc}"
            )

            continue

        # ====================================================
        # DESIGN LOOP
        # ====================================================

        for design_name, config in DESIGNS.items():

            horizon = config[
                "horizon"
            ]

            target_pct = config[
                "target"
            ]

            stop_pct = config[
                "stop"
            ]

            print()
            print(
                f"{design_name}"
            )

            print(
                f"Horizon={horizon}h "
                f"Target={target_pct * 100:.2f}% "
                f"Stop={stop_pct * 100:.2f}%"
            )

            try:

                # ------------------------------------------------
                # Prepare dataset
                # ------------------------------------------------

                data, features = (
                    prepare_dataset(
                        raw_data,
                        horizon,
                        target_pct,
                    )
                )

                # ------------------------------------------------
                # Walk-forward test
                # ------------------------------------------------

                trades = walk_forward(
                    data,
                    features,
                    horizon,
                    target_pct,
                    stop_pct,
                )

                # ------------------------------------------------
                # Statistics
                # ------------------------------------------------

                stats = calculate_stats(
                    trades
                )

                print(
                    f"Trades={stats['trades']} "
                    f"Win={stats['win_rate'] * 100:.2f}% "
                    f"Return={stats['net_return'] * 100:.2f}% "
                    f"PF={stats['profit_factor']:.3f} "
                    f"DD={stats['max_drawdown'] * 100:.2f}%"
                )

                # ------------------------------------------------
                # Store stock-level result
                # ------------------------------------------------

                all_results.append(
                    {
                        "stock": stock,
                        "design": design_name,
                        **stats,
                    }
                )

                # ------------------------------------------------
                # Store individual trades
                # ------------------------------------------------

                for trade in trades:

                    trade["stock"] = stock

                    trade["design"] = (
                        design_name
                    )

                all_trades.extend(
                    trades
                )

            except Exception as exc:

                print(
                    f"ERROR: {exc}"
                )

    # ========================================================
    # COMBINED RESULTS
    # ========================================================

    print()
    print("#" * 88)
    print(
        "COMBINED WALK-FORWARD RESULTS"
    )
    print("#" * 88)

    combined_rows = []

    for design_name in DESIGNS:

        trades = [
            trade
            for trade in all_trades
            if trade["design"]
            == design_name
        ]

        stats = calculate_stats(
            trades
        )

        combined_rows.append(
            {
                "design": design_name,
                **stats,
            }
        )

        print(
            f"{design_name:<22}"
            f" Trades={stats['trades']:4d}"
            f" Win={stats['win_rate'] * 100:7.2f}%"
            f" Return={stats['net_return'] * 100:9.2f}%"
            f" PF={stats['profit_factor']:7.3f}"
            f" DD={stats['max_drawdown'] * 100:9.2f}%"
        )

    # ========================================================
    # COST SENSITIVITY
    # ========================================================

    print()
    print("#" * 88)
    print(
        "COMBINED COST SENSITIVITY"
    )
    print("#" * 88)

    # Round-trip cost assumptions.
    costs = {
        "0.00%": 0.0000,
        "0.025%": 0.00025,
        "0.05%": 0.00050,
        "0.075%": 0.00075,
        "0.10%": 0.00100,
        "0.15%": 0.00150,
        "0.20%": 0.00200,
    }

    for design_name in DESIGNS:

        trades = [
            trade
            for trade in all_trades
            if trade["design"]
            == design_name
        ]

        print()
        print(
            f"--- {design_name} ---"
        )

        for cost_name, cost in costs.items():

            stats = calculate_stats(
                trades,
                cost,
            )

            print(
                f"{cost_name:<10}"
                f" Trades={stats['trades']:4d}"
                f" Win={stats['win_rate'] * 100:7.2f}%"
                f" Net={stats['net_return'] * 100:9.2f}%"
                f" PF={stats['profit_factor']:7.3f}"
                f" DD={stats['max_drawdown'] * 100:9.2f}%"
            )

    # ========================================================
    # EXIT BREAKDOWN
    # ========================================================

    print()
    print("#" * 88)
    print(
        "EXIT BREAKDOWN"
    )
    print("#" * 88)

    for design_name in DESIGNS:

        trades = [
            trade
            for trade in all_trades
            if trade["design"]
            == design_name
        ]

        print()
        print(
            f"--- {design_name} ---"
        )

        if not trades:
            continue

        trade_df = pd.DataFrame(
            trades
        )

        for reason in sorted(
            trade_df[
                "exit_reason"
            ].unique()
        ):

            subset = trade_df[
                trade_df[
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
        combined_rows
    ).to_csv(
        "horizon_target_walkforward_results.csv",
        index=False,
    )

    pd.DataFrame(
        all_results
    ).to_csv(
        "horizon_target_walkforward_stock_results.csv",
        index=False,
    )

    pd.DataFrame(
        all_trades
    ).to_csv(
        "horizon_target_walkforward_trades.csv",
        index=False,
    )

    # ========================================================
    # FINISHED
    # ========================================================

    print()
    print("#" * 88)
    print(
        "EXPERIMENT FINISHED"
    )
    print("#" * 88)

    print()
    print("Saved:")

    print(
        "horizon_target_walkforward_results.csv"
    )

    print(
        "horizon_target_walkforward_stock_results.csv"
    )

    print(
        "horizon_target_walkforward_trades.csv"
    )

    print()
    print(
        "You can now review the results."
    )

    print("#" * 88)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()