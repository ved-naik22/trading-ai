import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


# ============================================================
# CONFIGURATION
# ============================================================

SYMBOLS = [
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "RELIANCE.NS",
    "INFY.NS",
    "TCS.NS",
]

# Target %, Stop %, Horizon in 5-minute candles
DESIGNS = [
    {
        "name": "DESIGN_1",
        "target": 0.20,
        "stop": 0.15,
        "horizon": 3,
    },
    {
        "name": "DESIGN_2",
        "target": 0.30,
        "stop": 0.20,
        "horizon": 6,
    },
    {
        "name": "DESIGN_3",
        "target": 0.40,
        "stop": 0.20,
        "horizon": 6,
    },
    {
        "name": "DESIGN_4",
        "target": 0.50,
        "stop": 0.25,
        "horizon": 9,
    },
    {
        "name": "DESIGN_5",
        "target": 0.60,
        "stop": 0.30,
        "horizon": 12,
    },
]

TRAIN_SIZE = 500
VALIDATION_SIZE = 150
TEST_SIZE = 150
STEP = 100

THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]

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
        print(f"No data available for {symbol}")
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
                f"Missing {column} for {symbol}"
            )
            return None

    data = data[required].copy()

    data = data.dropna()

    print(
        f"Raw rows: {len(data)}"
    )

    return data


# ============================================================
# FEATURES
# ============================================================

def add_features(data):

    df = data.copy()

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = (
        avg_gain
        / avg_loss.replace(0, np.nan)
    )

    df["RSI_14"] = (
        100
        - (100 / (1 + rs))
    )

    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    df["EMA_9"] = (
        df["Close"]
        .ewm(span=9, adjust=False)
        .mean()
    )

    df["EMA_20"] = (
        df["Close"]
        .ewm(span=20, adjust=False)
        .mean()
    )

    df["EMA_50"] = (
        df["Close"]
        .ewm(span=50, adjust=False)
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
        .ewm(span=12, adjust=False)
        .mean()
    )

    ema26 = (
        df["Close"]
        .ewm(span=26, adjust=False)
        .mean()
    )

    df["MACD"] = ema12 - ema26

    df["MACD_Signal"] = (
        df["MACD"]
        .ewm(span=9, adjust=False)
        .mean()
    )

    df["MACD_Histogram"] = (
        df["MACD"]
        - df["MACD_Signal"]
    )

    # --------------------------------------------------------
    # ROC
    # --------------------------------------------------------

    df["ROC_10"] = (
        df["Close"].pct_change(10)
        * 100
    )

    # --------------------------------------------------------
    # ATR
    # --------------------------------------------------------

    high_low = (
        df["High"] - df["Low"]
    )

    high_close = (
        df["High"]
        - df["Close"].shift()
    ).abs()

    low_close = (
        df["Low"]
        - df["Close"].shift()
    ).abs()

    true_range = pd.concat(
        [
            high_low,
            high_close,
            low_close,
        ],
        axis=1,
    ).max(axis=1)

    df["ATR_14"] = (
        true_range
        .rolling(14)
        .mean()
    )

    df["ATR_Percent"] = (
        df["ATR_14"]
        / df["Close"]
    ) * 100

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
        bb_middle + 2 * bb_std
    )

    bb_lower = (
        bb_middle - 2 * bb_std
    )

    df["BB_Width"] = (
        (bb_upper - bb_lower)
        / bb_middle
    )

    df["BB_Position"] = (
        (df["Close"] - bb_lower)
        / (bb_upper - bb_lower)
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
        / volume_mean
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
        * df["Volume"]
    ).cumsum()

    # --------------------------------------------------------
    # Price relationships
    # --------------------------------------------------------

    df["Price_vs_SMA20"] = (
        df["Close"]
        / df["SMA_20"]
        - 1
    )

    df["Price_vs_SMA50"] = (
        df["Close"]
        / df["SMA_50"]
        - 1
    )

    df["Price_vs_SMA200"] = (
        df["Close"]
        / df["SMA_200"]
        - 1
    )

    df["Price_vs_EMA20"] = (
        df["Close"]
        / df["EMA_20"]
        - 1
    )

    df["EMA9_vs_EMA20"] = (
        df["EMA_9"]
        / df["EMA_20"]
        - 1
    )

    df["EMA20_vs_EMA50"] = (
        df["EMA_20"]
        / df["EMA_50"]
        - 1
    )

    df["SMA50_vs_SMA200"] = (
        df["SMA_50"]
        / df["SMA_200"]
        - 1
    )

    return df


# ============================================================
# CREATE TARGETS
# ============================================================

def create_targets(
    df,
    target_pct,
    stop_pct,
    horizon,
):

    df = df.copy()

    buy_target = []
    sell_target = []

    highs = df["High"].values
    lows = df["Low"].values
    opens = df["Open"].values

    n = len(df)

    for i in range(n):

        entry_index = i + 1

        if entry_index >= n:
            buy_target.append(np.nan)
            sell_target.append(np.nan)
            continue

        entry = opens[entry_index]

        buy_target_price = (
            entry
            * (1 + target_pct / 100)
        )

        buy_stop_price = (
            entry
            * (1 - stop_pct / 100)
        )

        sell_target_price = (
            entry
            * (1 - target_pct / 100)
        )

        sell_stop_price = (
            entry
            * (1 + stop_pct / 100)
        )

        end = min(
            entry_index + horizon,
            n - 1,
        )

        # ----------------------------------------------------
        # BUY TARGET
        # ----------------------------------------------------

        buy_result = 0

        for j in range(
            entry_index,
            end + 1,
        ):

            target_hit = (
                highs[j]
                >= buy_target_price
            )

            stop_hit = (
                lows[j]
                <= buy_stop_price
            )

            # Ambiguous candle
            if target_hit and stop_hit:
                buy_result = 0
                break

            if target_hit:
                buy_result = 1
                break

            if stop_hit:
                buy_result = 0
                break

        # ----------------------------------------------------
        # SELL TARGET
        # ----------------------------------------------------

        sell_result = 0

        for j in range(
            entry_index,
            end + 1,
        ):

            target_hit = (
                lows[j]
                <= sell_target_price
            )

            stop_hit = (
                highs[j]
                >= sell_stop_price
            )

            # Ambiguous candle
            if target_hit and stop_hit:
                sell_result = 0
                break

            if target_hit:
                sell_result = 1
                break

            if stop_hit:
                sell_result = 0
                break

        buy_target.append(
            buy_result
        )

        sell_target.append(
            sell_result
        )

    df["BUY_TARGET"] = buy_target
    df["SELL_TARGET"] = sell_target

    return df


# ============================================================
# MODEL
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

    model.fit(X, y)

    return model


# ============================================================
# BACKTEST
# ============================================================

def run_backtest(
    df,
    buy_model,
    sell_model,
    threshold,
    target_pct,
    stop_pct,
    horizon,
):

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

    while i < len(df) - horizon - 1:

        buy_p = buy_probability[i]
        sell_p = sell_probability[i]

        signal = None

        # ----------------------------------------------------
        # BOTH BUY AND SELL
        # ----------------------------------------------------

        if (
            buy_p >= threshold
            and sell_p >= threshold
        ):

            if buy_p > sell_p + 0.05:
                signal = "BUY"

            elif sell_p > buy_p + 0.05:
                signal = "SELL"

        # ----------------------------------------------------
        # BUY
        # ----------------------------------------------------

        elif buy_p >= threshold:

            signal = "BUY"

        # ----------------------------------------------------
        # SELL
        # ----------------------------------------------------

        elif sell_p >= threshold:

            signal = "SELL"

        # ----------------------------------------------------
        # NO SIGNAL
        # ----------------------------------------------------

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
        # PRICE LEVELS
        # ----------------------------------------------------

        if signal == "BUY":

            target = (
                entry
                * (1 + target_pct / 100)
            )

            stop = (
                entry
                * (1 - stop_pct / 100)
            )

        else:

            target = (
                entry
                * (1 - target_pct / 100)
            )

            stop = (
                entry
                * (1 + stop_pct / 100)
            )

        exit_found = False

        pnl = 0.0

        exit_type = "TIME"

        end = min(
            entry_index + horizon,
            len(df) - 1,
        )

        # ----------------------------------------------------
        # WALK THROUGH FUTURE CANDLES
        # ----------------------------------------------------

        for j in range(
            entry_index,
            end + 1,
        ):

            high = float(
                df["High"].iloc[j]
            )

            low = float(
                df["Low"].iloc[j]
            )

            # ------------------------------------------------
            # BUY
            # ------------------------------------------------

            if signal == "BUY":

                target_hit = (
                    high >= target
                )

                stop_hit = (
                    low <= stop
                )

                # Ambiguous
                if (
                    target_hit
                    and stop_hit
                ):

                    pnl = 0.0
                    exit_type = (
                        "NO TRADE"
                    )
                    exit_found = True
                    break

                if target_hit:

                    pnl = target_pct

                    exit_type = (
                        "TARGET"
                    )

                    exit_found = True
                    break

                if stop_hit:

                    pnl = -stop_pct

                    exit_type = (
                        "STOP"
                    )

                    exit_found = True
                    break

            # ------------------------------------------------
            # SELL
            # ------------------------------------------------

            else:

                target_hit = (
                    low <= target
                )

                stop_hit = (
                    high >= stop
                )

                # Ambiguous
                if (
                    target_hit
                    and stop_hit
                ):

                    pnl = 0.0
                    exit_type = (
                        "NO TRADE"
                    )
                    exit_found = True
                    break

                if target_hit:

                    pnl = target_pct

                    exit_type = (
                        "TARGET"
                    )

                    exit_found = True
                    break

                if stop_hit:

                    pnl = -stop_pct

                    exit_type = (
                        "STOP"
                    )

                    exit_found = True
                    break

        # ----------------------------------------------------
        # TIME EXIT
        # ----------------------------------------------------

        if not exit_found:

            exit_price = float(
                df["Close"].iloc[end]
            )

            if signal == "BUY":

                pnl = (
                    (
                        exit_price
                        - entry
                    )
                    / entry
                ) * 100

            else:

                pnl = (
                    (
                        entry
                        - exit_price
                    )
                    / entry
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

        # No overlapping trades
        i = end + 1

    return pd.DataFrame(trades)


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

    pnl = trades["pnl"]

    wins = pnl[
        pnl > 0
    ]

    losses = pnl[
        pnl < 0
    ]

    win_rate = (
        len(wins)
        / len(pnl)
    ) * 100

    gross_profit = (
        wins.sum()
    )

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

    equity = pnl.cumsum()

    running_max = (
        equity.cummax()
    )

    drawdown = (
        equity
        - running_max
    )

    max_drawdown = (
        drawdown.min()
    )

    return {
        "trades": len(trades),
        "win_rate": win_rate,
        "pnl": pnl.sum(),
        "profit_factor":
            profit_factor,
        "drawdown":
            max_drawdown,
    }


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def select_threshold(
    validation_df,
    buy_model,
    sell_model,
    target_pct,
    stop_pct,
    horizon,
):

    best_threshold = (
        THRESHOLDS[0]
    )

    best_pnl = -float("inf")

    validation_results = []

    for threshold in THRESHOLDS:

        trades = run_backtest(
            validation_df,
            buy_model,
            sell_model,
            threshold,
            target_pct,
            stop_pct,
            horizon,
        )

        metrics = calculate_metrics(
            trades
        )

        validation_results.append(
            {
                "threshold":
                    threshold,
                **metrics,
            }
        )

        if (
            metrics["trades"] > 0
            and metrics["pnl"]
            > best_pnl
        ):

            best_pnl = (
                metrics["pnl"]
            )

            best_threshold = (
                threshold
            )

    return (
        best_threshold,
        validation_results,
    )


# ============================================================
# ONE DESIGN / ONE STOCK
# ============================================================

def validate_design(
    symbol,
    data,
    design,
):

    target_pct = design["target"]
    stop_pct = design["stop"]
    horizon = design["horizon"]

    df = create_targets(
        data,
        target_pct,
        stop_pct,
        horizon,
    )

    df = df.dropna(
        subset=(
            INTRADAY_FEATURE_COLUMNS
            + [
                "BUY_TARGET",
                "SELL_TARGET",
            ]
        )
    ).reset_index(
        drop=True
    )

    print(
        f"\n{symbol} | "
        f"{design['name']} | "
        f"Target {target_pct}% | "
        f"Stop {stop_pct}% | "
        f"Horizon {horizon}"
    )

    print(
        f"Usable rows: {len(df)}"
    )

    required_rows = (
        TRAIN_SIZE
        + VALIDATION_SIZE
        + TEST_SIZE
    )

    if len(df) < required_rows:

        print(
            "Not enough rows."
        )

        return []

    results = []

    start = 0
    window = 1

    while True:

        train_end = (
            start + TRAIN_SIZE
        )

        validation_end = (
            train_end
            + VALIDATION_SIZE
        )

        test_end = (
            validation_end
            + TEST_SIZE
        )

        if test_end > len(df):
            break

        train = df.iloc[
            start:train_end
        ].copy()

        validation = df.iloc[
            train_end:validation_end
        ].copy()

        test = df.iloc[
            validation_end:test_end
        ].copy()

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
            y_buy,
        )

        sell_model = train_model(
            X_train,
            y_sell,
        )

        # ----------------------------------------------------
        # VALIDATION THRESHOLD
        # ----------------------------------------------------

        (
            threshold,
            validation_results,
        ) = select_threshold(
            validation,
            buy_model,
            sell_model,
            target_pct,
            stop_pct,
            horizon,
        )

        validation_trades = (
            run_backtest(
                validation,
                buy_model,
                sell_model,
                threshold,
                target_pct,
                stop_pct,
                horizon,
            )
        )

        validation_metrics = (
            calculate_metrics(
                validation_trades
            )
        )

        # ----------------------------------------------------
        # UNSEEN TEST
        # ----------------------------------------------------

        test_trades = run_backtest(
            test,
            buy_model,
            sell_model,
            threshold,
            target_pct,
            stop_pct,
            horizon,
        )

        test_metrics = (
            calculate_metrics(
                test_trades
            )
        )

        buy_count = 0
        sell_count = 0

        if not test_trades.empty:

            buy_count = len(
                test_trades[
                    test_trades["signal"]
                    == "BUY"
                ]
            )

            sell_count = len(
                test_trades[
                    test_trades["signal"]
                    == "SELL"
                ]
            )

        print(
            f"  Window {window}: "
            f"Threshold {threshold:.2f} | "
            f"Test trades "
            f"{test_metrics['trades']} | "
            f"Win "
            f"{test_metrics['win_rate']:.1f}% | "
            f"P&L "
            f"{test_metrics['pnl']:.3f}% | "
            f"PF "
            f"{test_metrics['profit_factor']:.3f}"
        )

        results.append(
            {
                "symbol": symbol,
                "design": design["name"],
                "target": target_pct,
                "stop": stop_pct,
                "horizon": horizon,
                "window": window,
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

                "test_trades":
                    test_metrics[
                        "trades"
                    ],

                "test_win_rate":
                    test_metrics[
                        "win_rate"
                    ],

                "test_pnl":
                    test_metrics[
                        "pnl"
                    ],

                "test_pf":
                    test_metrics[
                        "profit_factor"
                    ],

                "test_dd":
                    test_metrics[
                        "drawdown"
                    ],

                "buy_trades":
                    buy_count,

                "sell_trades":
                    sell_count,
            }
        )

        start += STEP
        window += 1

    return results


# ============================================================
# COST ANALYSIS
# ============================================================

def cost_analysis(
    summary_df
):

    costs = [
        0.00,
        0.005,
        0.010,
        0.015,
        0.020,
        0.025,
        0.030,
        0.040,
        0.050,
    ]

    rows = []

    for design, group in (
        summary_df.groupby(
            "design"
        )
    ):

        trades = group[
            "test_trades"
        ].sum()

        gross_pnl = group[
            "test_pnl"
        ].sum()

        for cost in costs:

            total_cost = (
                trades * cost
            )

            net_pnl = (
                gross_pnl
                - total_cost
            )

            rows.append(
                {
                    "design": design,
                    "cost_per_trade":
                        cost,
                    "trades":
                        trades,
                    "gross_pnl":
                        gross_pnl,
                    "total_cost":
                        total_cost,
                    "net_pnl":
                        net_pnl,
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
    )

    print("=" * 75)
    print(
        "MULTI-STOCK TARGET / STOP COMPARISON"
    )
    print("=" * 75)

    print(
        "\nStrict walk-forward validation:"
    )

    print(
        "500 train / 150 validation / "
        "150 unseen test"
    )

    print(
        "Threshold selected using validation only."
    )

    print(
        f"\nStocks: {len(SYMBOLS)}"
    )

    print(
        f"Designs: {len(DESIGNS)}"
    )

    # --------------------------------------------------------
    # Download all stocks once
    # --------------------------------------------------------

    stock_data = {}

    for symbol in SYMBOLS:

        try:

            data = download_data(
                symbol
            )

            if data is not None:

                data = add_features(
                    data
                )

                stock_data[symbol] = (
                    data
                )

        except Exception as e:

            print(
                f"ERROR downloading "
                f"{symbol}: {e}"
            )

    # --------------------------------------------------------
    # Run all designs
    # --------------------------------------------------------

    all_results = []

    for symbol in SYMBOLS:

        if symbol not in stock_data:
            continue

        for design in DESIGNS:

            try:

                results = (
                    validate_design(
                        symbol,
                        stock_data[symbol],
                        design,
                    )
                )

                all_results.extend(
                    results
                )

            except Exception as e:

                print(
                    f"ERROR: "
                    f"{symbol} "
                    f"{design['name']} "
                    f"{e}"
                )

    if not all_results:

        print(
            "\nNo results generated."
        )

        return

    results_df = pd.DataFrame(
        all_results
    )

    os.makedirs(
        "data",
        exist_ok=True
    )

    detailed_file = (
        "data/"
        "intraday_multi_stock_target_comparison.csv"
    )

    results_df.to_csv(
        detailed_file,
        index=False,
    )

    # ========================================================
    # SUMMARY BY DESIGN
    # ========================================================

    summary_rows = []

    for design, group in (
        results_df.groupby(
            "design"
        )
    ):

        total_trades = group[
            "test_trades"
        ].sum()

        total_pnl = group[
            "test_pnl"
        ].sum()

        positive_windows = (
            group["test_pnl"] > 0
        ).sum()

        total_windows = len(
            group
        )

        avg_pf = (
            group["test_pf"]
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .mean()
        )

        avg_win_rate = (
            group[
                "test_win_rate"
            ].mean()
        )

        max_dd = (
            group["test_dd"].min()
        )

        if total_trades > 0:

            break_even_cost = (
                total_pnl
                / total_trades
            )

        else:

            break_even_cost = 0.0

        summary_rows.append(
            {
                "design": design,
                "windows":
                    total_windows,
                "trades":
                    total_trades,
                "gross_pnl":
                    total_pnl,
                "avg_win_rate":
                    avg_win_rate,
                "positive_windows":
                    positive_windows,
                "avg_pf":
                    avg_pf,
                "worst_window_dd":
                    max_dd,
                "break_even_cost":
                    break_even_cost,
            }
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_file = (
        "data/"
        "intraday_multi_stock_target_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print("\n")
    print("=" * 75)
    print(
        "FINAL TARGET / STOP COMPARISON"
    )
    print("=" * 75)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}",
        )
    )

    # ========================================================
    # COST ANALYSIS
    # ========================================================

    cost_df = cost_analysis(
        results_df
    )

    cost_file = (
        "data/"
        "intraday_multi_stock_target_costs.csv"
    )

    cost_df.to_csv(
        cost_file,
        index=False,
    )

    print("\n")
    print("=" * 75)
    print(
        "COST SENSITIVITY"
    )
    print("=" * 75)

    print(
        cost_df.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}",
        )
    )

    # ========================================================
    # BEST DESIGN
    # ========================================================

    # Rank by net P&L at 0.02% cost
    cost_002 = cost_df[
        cost_df[
            "cost_per_trade"
        ] == 0.020
    ].copy()

    if not cost_002.empty:

        best = (
            cost_002
            .sort_values(
                "net_pnl",
                ascending=False,
            )
            .iloc[0]
        )

        print("\n")
        print("=" * 75)
        print(
            "BEST DESIGN AT 0.02% COST"
        )
        print("=" * 75)

        print(
            f"Design: "
            f"{best['design']}"
        )

        print(
            f"Trades: "
            f"{int(best['trades'])}"
        )

        print(
            f"Gross P&L: "
            f"{best['gross_pnl']:.4f}%"
        )

        print(
            f"Estimated costs: "
            f"{best['total_cost']:.4f}%"
        )

        print(
            f"Net P&L: "
            f"{best['net_pnl']:.4f}%"
        )

    # ========================================================
    # FILES
    # ========================================================

    print("\n")
    print("=" * 75)
    print("FILES SAVED")
    print("=" * 75)

    print(
        detailed_file
    )

    print(
        summary_file
    )

    print(
        cost_file
    )

    print("\n")
    print(
        "IMPORTANT: These are still "
        "backtest results, not live-trading proof."
    )


if __name__ == "__main__":
    main()