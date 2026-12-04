import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


# ============================================================
# LOCKED STRATEGY
# ============================================================

SYMBOLS = [
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "RELIANCE.NS",
    "INFY.NS",
    "TCS.NS",
]

# ------------------------------------------------------------
# THESE VALUES ARE NOW LOCKED
# ------------------------------------------------------------

TARGET_PCT = 0.40
STOP_PCT = 0.20
HORIZON = 6

# Threshold candidates.
# The final threshold is selected ONLY from validation.
THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]

# ------------------------------------------------------------
# Walk-forward structure
# ------------------------------------------------------------

TRAIN_SIZE = 500
VALIDATION_SIZE = 150
FINAL_TEST_SIZE = 150

RANDOM_STATE = 42


# ============================================================
# DOWNLOAD DATA
# ============================================================

def download_data(symbol):

    print(f"\nDownloading {symbol}...")

    data = yf.download(
        symbol,
        period="1mo",
        interval="5m",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        print(f"No data for {symbol}")
        return None

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    for column in required:

        if column not in data.columns:

            print(
                f"Missing column {column}"
            )

            return None

    data = data[required].copy()

    data = data.dropna()

    print(
        f"Raw rows: {len(data)}"
    )

    return data


# ============================================================
# FEATURE ENGINE
# ============================================================

def add_features(data):

    df = data.copy()

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    delta = df["Close"].diff()

    gain = delta.clip(
        lower=0
    )

    loss = -delta.clip(
        upper=0
    )

    avg_gain = (
        gain
        .rolling(14)
        .mean()
    )

    avg_loss = (
        loss
        .rolling(14)
        .mean()
    )

    rs = (
        avg_gain
        /
        avg_loss.replace(
            0,
            np.nan
        )
    )

    df["RSI_14"] = (
        100
        -
        (
            100
            /
            (1 + rs)
        )
    )

    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    df["EMA_9"] = (
        df["Close"]
        .ewm(
            span=9,
            adjust=False
        )
        .mean()
    )

    df["EMA_20"] = (
        df["Close"]
        .ewm(
            span=20,
            adjust=False
        )
        .mean()
    )

    df["EMA_50"] = (
        df["Close"]
        .ewm(
            span=50,
            adjust=False
        )
        .mean()
    )

    # --------------------------------------------------------
    # SMA
    # --------------------------------------------------------

    df["SMA_20"] = (
        df["Close"]
        .rolling(20)
        .mean()
    )

    df["SMA_50"] = (
        df["Close"]
        .rolling(50)
        .mean()
    )

    df["SMA_200"] = (
        df["Close"]
        .rolling(200)
        .mean()
    )

    # --------------------------------------------------------
    # MACD
    # --------------------------------------------------------

    ema12 = (
        df["Close"]
        .ewm(
            span=12,
            adjust=False
        )
        .mean()
    )

    ema26 = (
        df["Close"]
        .ewm(
            span=26,
            adjust=False
        )
        .mean()
    )

    df["MACD"] = (
        ema12 - ema26
    )

    df["MACD_Signal"] = (
        df["MACD"]
        .ewm(
            span=9,
            adjust=False
        )
        .mean()
    )

    df["MACD_Histogram"] = (
        df["MACD"]
        -
        df["MACD_Signal"]
    )

    # --------------------------------------------------------
    # ROC
    # --------------------------------------------------------

    df["ROC_10"] = (
        df["Close"]
        .pct_change(10)
        * 100
    )

    # --------------------------------------------------------
    # ATR
    # --------------------------------------------------------

    high_low = (
        df["High"]
        -
        df["Low"]
    )

    high_close = (
        df["High"]
        -
        df["Close"].shift()
    ).abs()

    low_close = (
        df["Low"]
        -
        df["Close"].shift()
    ).abs()

    true_range = pd.concat(
        [
            high_low,
            high_close,
            low_close,
        ],
        axis=1
    ).max(axis=1)

    df["ATR_14"] = (
        true_range
        .rolling(14)
        .mean()
    )

    df["ATR_Percent"] = (
        df["ATR_14"]
        /
        df["Close"]
        * 100
    )

    # --------------------------------------------------------
    # Bollinger Bands
    # --------------------------------------------------------

    bb_middle = (
        df["Close"]
        .rolling(20)
        .mean()
    )

    bb_std = (
        df["Close"]
        .rolling(20)
        .std()
    )

    bb_upper = (
        bb_middle
        +
        2 * bb_std
    )

    bb_lower = (
        bb_middle
        -
        2 * bb_std
    )

    df["BB_Width"] = (
        (
            bb_upper
            -
            bb_lower
        )
        /
        bb_middle
    )

    df["BB_Position"] = (
        (
            df["Close"]
            -
            bb_lower
        )
        /
        (
            bb_upper
            -
            bb_lower
        )
    )

    # --------------------------------------------------------
    # Volatility
    # --------------------------------------------------------

    df["Volatility_20D"] = (
        df["Close"]
        .pct_change()
        .rolling(20)
        .std()
    )

    # --------------------------------------------------------
    # Volume
    # --------------------------------------------------------

    volume_mean = (
        df["Volume"]
        .rolling(20)
        .mean()
    )

    df["Volume_Ratio"] = (
        df["Volume"]
        /
        volume_mean
    )

    # --------------------------------------------------------
    # OBV
    # --------------------------------------------------------

    direction = (
        np.sign(
            df["Close"].diff()
        )
        .fillna(0)
    )

    df["OBV"] = (
        direction
        *
        df["Volume"]
    ).cumsum()

    # --------------------------------------------------------
    # Price relationships
    # --------------------------------------------------------

    df["Price_vs_SMA20"] = (
        df["Close"]
        /
        df["SMA_20"]
        -
        1
    )

    df["Price_vs_SMA50"] = (
        df["Close"]
        /
        df["SMA_50"]
        -
        1
    )

    df["Price_vs_SMA200"] = (
        df["Close"]
        /
        df["SMA_200"]
        -
        1
    )

    df["Price_vs_EMA20"] = (
        df["Close"]
        /
        df["EMA_20"]
        -
        1
    )

    df["EMA9_vs_EMA20"] = (
        df["EMA_9"]
        /
        df["EMA_20"]
        -
        1
    )

    df["EMA20_vs_EMA50"] = (
        df["EMA_20"]
        /
        df["EMA_50"]
        -
        1
    )

    df["SMA50_vs_SMA200"] = (
        df["SMA_50"]
        /
        df["SMA_200"]
        -
        1
    )

    return df


# ============================================================
# CREATE TARGETS
# ============================================================

def create_targets(df):

    df = df.copy()

    buy_targets = []
    sell_targets = []

    highs = df["High"].values
    lows = df["Low"].values
    opens = df["Open"].values

    n = len(df)

    for i in range(n):

        entry_index = i + 1

        if entry_index >= n:

            buy_targets.append(
                np.nan
            )

            sell_targets.append(
                np.nan
            )

            continue

        entry = opens[
            entry_index
        ]

        buy_target = (
            entry
            *
            (
                1
                +
                TARGET_PCT / 100
            )
        )

        buy_stop = (
            entry
            *
            (
                1
                -
                STOP_PCT / 100
            )
        )

        sell_target = (
            entry
            *
            (
                1
                -
                TARGET_PCT / 100
            )
        )

        sell_stop = (
            entry
            *
            (
                1
                +
                STOP_PCT / 100
            )
        )

        end = min(
            entry_index
            +
            HORIZON,
            n - 1
        )

        # ----------------------------------------------------
        # BUY
        # ----------------------------------------------------

        buy_result = 0

        for j in range(
            entry_index,
            end + 1
        ):

            target_hit = (
                highs[j]
                >=
                buy_target
            )

            stop_hit = (
                lows[j]
                <=
                buy_stop
            )

            # Conservative ambiguity
            if (
                target_hit
                and
                stop_hit
            ):

                buy_result = 0
                break

            if target_hit:

                buy_result = 1
                break

            if stop_hit:

                buy_result = 0
                break

        # ----------------------------------------------------
        # SELL
        # ----------------------------------------------------

        sell_result = 0

        for j in range(
            entry_index,
            end + 1
        ):

            target_hit = (
                lows[j]
                <=
                sell_target
            )

            stop_hit = (
                highs[j]
                >=
                sell_stop
            )

            if (
                target_hit
                and
                stop_hit
            ):

                sell_result = 0
                break

            if target_hit:

                sell_result = 1
                break

            if stop_hit:

                sell_result = 0
                break

        buy_targets.append(
            buy_result
        )

        sell_targets.append(
            sell_result
        )

    df["BUY_TARGET"] = (
        buy_targets
    )

    df["SELL_TARGET"] = (
        sell_targets
    )

    return df


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(X, y):

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X,
        y
    )

    return model


# ============================================================
# BACKTEST
# ============================================================

def run_backtest(
    df,
    buy_model,
    sell_model,
    threshold,
):

    if df.empty:

        return pd.DataFrame()

    X = df[
        INTRADAY_FEATURE_COLUMNS
    ]

    buy_probability = (
        buy_model
        .predict_proba(X)[:, 1]
    )

    sell_probability = (
        sell_model
        .predict_proba(X)[:, 1]
    )

    trades = []

    i = 0

    while (
        i
        <
        len(df)
        -
        HORIZON
        -
        1
    ):

        buy_p = (
            buy_probability[i]
        )

        sell_p = (
            sell_probability[i]
        )

        signal = None

        # ----------------------------------------------------
        # SIGNAL
        # ----------------------------------------------------

        if (
            buy_p >= threshold
            and
            sell_p >= threshold
        ):

            if (
                buy_p
                >
                sell_p + 0.05
            ):

                signal = "BUY"

            elif (
                sell_p
                >
                buy_p + 0.05
            ):

                signal = "SELL"

        elif buy_p >= threshold:

            signal = "BUY"

        elif sell_p >= threshold:

            signal = "SELL"

        if signal is None:

            i += 1
            continue

        entry_index = i + 1

        if entry_index >= len(df):

            break

        entry = float(
            df["Open"].iloc[
                entry_index
            ]
        )

        # ----------------------------------------------------
        # LEVELS
        # ----------------------------------------------------

        if signal == "BUY":

            target = (
                entry
                *
                (
                    1
                    +
                    TARGET_PCT / 100
                )
            )

            stop = (
                entry
                *
                (
                    1
                    -
                    STOP_PCT / 100
                )
            )

        else:

            target = (
                entry
                *
                (
                    1
                    -
                    TARGET_PCT / 100
                )
            )

            stop = (
                entry
                *
                (
                    1
                    +
                    STOP_PCT / 100
                )
            )

        end = min(
            entry_index
            +
            HORIZON,
            len(df) - 1
        )

        exit_type = "TIME"
        pnl = 0.0
        finished = False

        # ----------------------------------------------------
        # FUTURE CANDLES
        # ----------------------------------------------------

        for j in range(
            entry_index,
            end + 1
        ):

            high = float(
                df["High"].iloc[j]
            )

            low = float(
                df["Low"].iloc[j]
            )

            if signal == "BUY":

                target_hit = (
                    high >= target
                )

                stop_hit = (
                    low <= stop
                )

                # Conservative:
                # ambiguous candle = no trade
                if (
                    target_hit
                    and
                    stop_hit
                ):

                    pnl = 0.0
                    exit_type = (
                        "AMBIGUOUS"
                    )
                    finished = True
                    break

                if target_hit:

                    pnl = TARGET_PCT
                    exit_type = (
                        "TARGET"
                    )
                    finished = True
                    break

                if stop_hit:

                    pnl = -STOP_PCT
                    exit_type = (
                        "STOP"
                    )
                    finished = True
                    break

            else:

                target_hit = (
                    low <= target
                )

                stop_hit = (
                    high >= stop
                )

                if (
                    target_hit
                    and
                    stop_hit
                ):

                    pnl = 0.0
                    exit_type = (
                        "AMBIGUOUS"
                    )
                    finished = True
                    break

                if target_hit:

                    pnl = TARGET_PCT
                    exit_type = (
                        "TARGET"
                    )
                    finished = True
                    break

                if stop_hit:

                    pnl = -STOP_PCT
                    exit_type = (
                        "STOP"
                    )
                    finished = True
                    break

        # ----------------------------------------------------
        # TIME EXIT
        # ----------------------------------------------------

        if not finished:

            exit_price = float(
                df["Close"].iloc[end]
            )

            if signal == "BUY":

                pnl = (
                    (
                        exit_price
                        -
                        entry
                    )
                    /
                    entry
                ) * 100

            else:

                pnl = (
                    (
                        entry
                        -
                        exit_price
                    )
                    /
                    entry
                ) * 100

            exit_type = "TIME"

        trades.append(
            {
                "index": i,
                "signal": signal,
                "buy_probability": buy_p,
                "sell_probability": sell_p,
                "entry": entry,
                "pnl": pnl,
                "exit_type": exit_type,
            }
        )

        # ----------------------------------------------------
        # NO OVERLAPPING TRADES
        # ----------------------------------------------------

        i = end + 1

    return pd.DataFrame(
        trades
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    trades
):

    if trades.empty:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "pnl": 0.0,
            "profit_factor": 0.0,
            "drawdown": 0.0,
        }

    pnl = trades[
        "pnl"
    ]

    wins = pnl[
        pnl > 0
    ]

    losses = pnl[
        pnl < 0
    ]

    win_rate = (
        len(wins)
        /
        len(pnl)
        *
        100
    )

    gross_profit = (
        wins.sum()
    )

    gross_loss = abs(
        losses.sum()
    )

    if gross_loss > 0:

        profit_factor = (
            gross_profit
            /
            gross_loss
        )

    else:

        profit_factor = np.inf

    equity = (
        pnl.cumsum()
    )

    running_max = (
        equity.cummax()
    )

    drawdown = (
        equity
        -
        running_max
    )

    return {
        "trades": len(trades),
        "win_rate": win_rate,
        "pnl": pnl.sum(),
        "profit_factor":
            profit_factor,
        "drawdown":
            drawdown.min(),
    }


# ============================================================
# SELECT THRESHOLD
# ============================================================

def select_threshold(
    validation,
    buy_model,
    sell_model,
):

    rows = []

    best_threshold = (
        THRESHOLDS[0]
    )

    best_pnl = -np.inf

    for threshold in THRESHOLDS:

        trades = run_backtest(
            validation,
            buy_model,
            sell_model,
            threshold,
        )

        metrics = (
            calculate_metrics(
                trades
            )
        )

        rows.append(
            {
                "threshold":
                    threshold,
                **metrics,
            }
        )

        if (
            metrics["trades"] > 0
            and
            metrics["pnl"]
            >
            best_pnl
        ):

            best_pnl = (
                metrics["pnl"]
            )

            best_threshold = (
                threshold
            )

    return (
        best_threshold,
        pd.DataFrame(rows)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore"
    )

    print("=" * 78)
    print(
        "LOCKED D3 HOLDOUT VALIDATION"
    )
    print("=" * 78)

    print(
        "\nLOCKED PARAMETERS:"
    )

    print(
        f"Target:  +{TARGET_PCT:.2f}%"
    )

    print(
        f"Stop:    -{STOP_PCT:.2f}%"
    )

    print(
        f"Horizon: {HORIZON} x 5 minutes"
    )

    print(
        "\nModel:"
    )

    print(
        "Random Forest 500 trees"
    )

    print(
        "max_depth=8"
    )

    print(
        "min_samples_leaf=8"
    )

    print(
        "class_weight=balanced"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "Threshold is selected ONLY "
        "from validation."
    )

    print(
        "The final 150 bars are never "
        "used for threshold selection."
    )

    all_results = []

    stock_summaries = []

    for symbol in SYMBOLS:

        try:

            # ------------------------------------------------
            # DOWNLOAD
            # ------------------------------------------------

            data = download_data(
                symbol
            )

            if data is None:
                continue

            data = add_features(
                data
            )

            data = create_targets(
                data
            )

            required_columns = (
                INTRADAY_FEATURE_COLUMNS
                +
                [
                    "BUY_TARGET",
                    "SELL_TARGET",
                ]
            )

            data = data.dropna(
                subset=required_columns
            ).reset_index(
                drop=True
            )

            print(
                f"\n{symbol}"
            )

            print(
                f"Usable rows: "
                f"{len(data)}"
            )

            minimum_required = (
                TRAIN_SIZE
                +
                VALIDATION_SIZE
                +
                FINAL_TEST_SIZE
            )

            if (
                len(data)
                <
                minimum_required
            ):

                print(
                    "Not enough rows."
                )

                continue

            # ------------------------------------------------
            # DATA SPLIT
            # ------------------------------------------------

            # Final 150 bars are locked
            # and never used during
            # threshold selection.

            final_test_start = (
                len(data)
                -
                FINAL_TEST_SIZE
            )

            final_test = (
                data.iloc[
                    final_test_start:
                ].copy()
            )

            development = (
                data.iloc[
                    :final_test_start
                ].copy()
            )

            # Last 150 development rows
            # become validation.

            validation_start = (
                len(development)
                -
                VALIDATION_SIZE
            )

            validation = (
                development.iloc[
                    validation_start:
                ].copy()
            )

            train = (
                development.iloc[
                    :validation_start
                ].copy()
            )

            # ------------------------------------------------
            # TRAIN
            # ------------------------------------------------

            print(
                f"Training rows: "
                f"{len(train)}"
            )

            print(
                f"Validation rows: "
                f"{len(validation)}"
            )

            print(
                f"FINAL HOLDOUT rows: "
                f"{len(final_test)}"
            )

            X_train = train[
                INTRADAY_FEATURE_COLUMNS
            ]

            y_buy = train[
                "BUY_TARGET"
            ]

            y_sell = train[
                "SELL_TARGET"
            ]

            buy_model = train_model(
                X_train,
                y_buy
            )

            sell_model = train_model(
                X_train,
                y_sell
            )

            # ------------------------------------------------
            # VALIDATION
            # ------------------------------------------------

            (
                threshold,
                threshold_table
            ) = select_threshold(
                validation,
                buy_model,
                sell_model
            )

            validation_trades = (
                run_backtest(
                    validation,
                    buy_model,
                    sell_model,
                    threshold
                )
            )

            validation_metrics = (
                calculate_metrics(
                    validation_trades
                )
            )

            print(
                "\nValidation:"
            )

            print(
                threshold_table.to_string(
                    index=False,
                    float_format=lambda x:
                    f"{x:.4f}"
                )
            )

            print(
                f"\nSELECTED threshold: "
                f"{threshold:.2f}"
            )

            print(
                f"Validation trades: "
                f"{validation_metrics['trades']}"
            )

            print(
                f"Validation P&L: "
                f"{validation_metrics['pnl']:.4f}%"
            )

            print(
                f"Validation PF: "
                f"{validation_metrics['profit_factor']:.4f}"
            )

            # ------------------------------------------------
            # FINAL HOLDOUT
            # ------------------------------------------------

            final_trades = (
                run_backtest(
                    final_test,
                    buy_model,
                    sell_model,
                    threshold
                )
            )

            final_metrics = (
                calculate_metrics(
                    final_trades
                )
            )

            print(
                "\nFINAL HOLDOUT:"
            )

            print(
                f"Trades: "
                f"{final_metrics['trades']}"
            )

            print(
                f"Win rate: "
                f"{final_metrics['win_rate']:.2f}%"
            )

            print(
                f"P&L: "
                f"{final_metrics['pnl']:.4f}%"
            )

            print(
                f"Profit factor: "
                f"{final_metrics['profit_factor']:.4f}"
            )

            print(
                f"Max drawdown: "
                f"{final_metrics['drawdown']:.4f}%"
            )

            # ------------------------------------------------
            # BUY / SELL
            # ------------------------------------------------

            buy_count = 0
            sell_count = 0

            if not final_trades.empty:

                buy_count = len(
                    final_trades[
                        final_trades[
                            "signal"
                        ]
                        ==
                        "BUY"
                    ]
                )

                sell_count = len(
                    final_trades[
                        final_trades[
                            "signal"
                        ]
                        ==
                        "SELL"
                    ]
                )

            print(
                f"BUY trades: "
                f"{buy_count}"
            )

            print(
                f"SELL trades: "
                f"{sell_count}"
            )

            # ------------------------------------------------
            # STORE
            # ------------------------------------------------

            if not final_trades.empty:

                final_trades[
                    "symbol"
                ] = symbol

                final_trades[
                    "threshold"
                ] = threshold

                all_results.append(
                    final_trades
                )

            stock_summaries.append(
                {
                    "symbol": symbol,
                    "threshold": threshold,
                    "validation_trades":
                        validation_metrics[
                            "trades"
                        ],
                    "validation_pnl":
                        validation_metrics[
                            "pnl"
                        ],
                    "validation_pf":
                        validation_metrics[
                            "profit_factor"
                        ],
                    "holdout_trades":
                        final_metrics[
                            "trades"
                        ],
                    "holdout_win_rate":
                        final_metrics[
                            "win_rate"
                        ],
                    "holdout_pnl":
                        final_metrics[
                            "pnl"
                        ],
                    "holdout_pf":
                        final_metrics[
                            "profit_factor"
                        ],
                    "holdout_dd":
                        final_metrics[
                            "drawdown"
                        ],
                    "buy_trades":
                        buy_count,
                    "sell_trades":
                        sell_count,
                }
            )

        except Exception as e:

            print(
                f"\nERROR with "
                f"{symbol}: {e}"
            )

    # ========================================================
    # COMBINED RESULTS
    # ========================================================

    if not stock_summaries:

        print(
            "\nNo results."
        )

        return

    summary_df = pd.DataFrame(
        stock_summaries
    )

    os.makedirs(
        "data",
        exist_ok=True
    )

    summary_file = (
        "data/"
        "intraday_locked_d3_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    # ========================================================
    # COMBINED METRICS
    # ========================================================

    combined_trades = (
        summary_df[
            "holdout_trades"
        ].sum()
    )

    combined_pnl = (
        summary_df[
            "holdout_pnl"
        ].sum()
    )

    positive_stocks = (
        summary_df[
            "holdout_pnl"
        ]
        .gt(0)
        .sum()
    )

    break_even_cost = 0.0

    if combined_trades > 0:

        break_even_cost = (
            combined_pnl
            /
            combined_trades
        )

    # ========================================================
    # COST SENSITIVITY
    # ========================================================

    costs = [
        0.000,
        0.005,
        0.010,
        0.015,
        0.020,
        0.025,
        0.030,
        0.040,
        0.050,
    ]

    cost_rows = []

    for cost in costs:

        total_cost = (
            combined_trades
            *
            cost
        )

        net_pnl = (
            combined_pnl
            -
            total_cost
        )

        cost_rows.append(
            {
                "cost_per_trade":
                    cost,
                "trades":
                    combined_trades,
                "gross_pnl":
                    combined_pnl,
                "cost":
                    total_cost,
                "net_pnl":
                    net_pnl,
            }
        )

    cost_df = pd.DataFrame(
        cost_rows
    )

    cost_file = (
        "data/"
        "intraday_locked_d3_costs.csv"
    )

    cost_df.to_csv(
        cost_file,
        index=False
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n")
    print("=" * 78)
    print(
        "LOCKED D3 FINAL REPORT"
    )
    print("=" * 78)

    print(
        "\nPer-stock results:"
    )

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}"
        )
    )

    print("\n")
    print(
        "COMBINED FINAL HOLDOUT"
    )

    print(
        f"Total trades: "
        f"{int(combined_trades)}"
    )

    print(
        f"Gross P&L: "
        f"{combined_pnl:.4f}%"
    )

    print(
        f"Profitable stocks: "
        f"{positive_stocks}/"
        f"{len(summary_df)}"
    )

    print(
        f"Break-even cost/trade: "
        f"{break_even_cost:.5f}%"
    )

    print("\n")
    print(
        "COST SENSITIVITY"
    )

    print(
        cost_df.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}"
        )
    )

    print("\n")
    print("=" * 78)
    print(
        "FILES SAVED"
    )
    print("=" * 78)

    print(
        summary_file
    )

    print(
        cost_file
    )

    if all_results:

        trade_df = pd.concat(
            all_results,
            ignore_index=True
        )

        trade_file = (
            "data/"
            "intraday_locked_d3_trades.csv"
        )

        trade_df.to_csv(
            trade_file,
            index=False
        )

        print(
            trade_file
        )

    print("\n")
    print(
        "IMPORTANT:"
    )

    print(
        "D3 was selected before this "
        "holdout audit."
    )

    print(
        "The final holdout was not "
        "used to select the threshold."
    )

    print(
        "This is still not live-trading proof."
    )


if __name__ == "__main__":
    main()