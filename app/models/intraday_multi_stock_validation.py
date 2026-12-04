import os
import warnings
import joblib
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

TARGET_PCT = 0.20
STOP_PCT = 0.15
HORIZON = 3

TRAIN_SIZE = 500
VALIDATION_SIZE = 150
TEST_SIZE = 150
STEP = 100

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]

RANDOM_STATE = 42


# ============================================================
# DATA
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

    # Handle yfinance MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    for col in required:
        if col not in data.columns:
            print(f"Missing {col} for {symbol}")
            return None

    data = data[required].copy()
    data = data.dropna()

    print(f"Raw rows: {len(data)}")

    return data


# ============================================================
# TECHNICAL FEATURES
# ============================================================

def add_features(data):
    df = data.copy()

    # RSI
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI_14"] = 100 - (100 / (1 + rs))

    # EMA
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()

    # SMA
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["SMA_200"] = df["Close"].rolling(200).mean()

    # MACD
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Histogram"] = (
        df["MACD"] - df["MACD_Signal"]
    )

    # ROC
    df["ROC_10"] = df["Close"].pct_change(10) * 100

    # ATR
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()

    true_range = pd.concat(
        [high_low, high_close, low_close],
        axis=1
    ).max(axis=1)

    df["ATR_14"] = true_range.rolling(14).mean()

    df["ATR_Percent"] = (
        df["ATR_14"] / df["Close"]
    ) * 100

    # Bollinger Bands
    bb_middle = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()

    bb_upper = bb_middle + 2 * bb_std
    bb_lower = bb_middle - 2 * bb_std

    df["BB_Width"] = (
        (bb_upper - bb_lower) /
        bb_middle
    )

    df["BB_Position"] = (
        (df["Close"] - bb_lower) /
        (bb_upper - bb_lower)
    )

    # Volatility
    df["Volatility_20D"] = (
        df["Close"]
        .pct_change()
        .rolling(20)
        .std()
    )

    # Volume
    volume_mean = df["Volume"].rolling(20).mean()

    df["Volume_Ratio"] = (
        df["Volume"] / volume_mean
    )

    # OBV
    direction = np.sign(df["Close"].diff()).fillna(0)

    df["OBV"] = (
        direction * df["Volume"]
    ).cumsum()

    # Price relationships
    df["Price_vs_SMA20"] = (
        df["Close"] / df["SMA_20"] - 1
    )

    df["Price_vs_SMA50"] = (
        df["Close"] / df["SMA_50"] - 1
    )

    df["Price_vs_SMA200"] = (
        df["Close"] / df["SMA_200"] - 1
    )

    df["Price_vs_EMA20"] = (
        df["Close"] / df["EMA_20"] - 1
    )

    df["EMA9_vs_EMA20"] = (
        df["EMA_9"] / df["EMA_20"] - 1
    )

    df["EMA20_vs_EMA50"] = (
        df["EMA_20"] / df["EMA_50"] - 1
    )

    df["SMA50_vs_SMA200"] = (
        df["SMA_50"] / df["SMA_200"] - 1
    )

    return df


# ============================================================
# TARGET CREATION
# ============================================================

def create_targets(df):
    df = df.copy()

    buy_target = []
    sell_target = []

    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values
    opens = df["Open"].values

    n = len(df)

    for i in range(n):

        buy_result = 0
        sell_result = 0

        entry_index = i + 1

        if entry_index >= n:
            buy_target.append(np.nan)
            sell_target.append(np.nan)
            continue

        entry = opens[entry_index]

        buy_price = entry * (1 + TARGET_PCT / 100)
        buy_stop = entry * (1 - STOP_PCT / 100)

        sell_price = entry * (1 - TARGET_PCT / 100)
        sell_stop = entry * (1 + STOP_PCT / 100)

        end = min(
            entry_index + HORIZON,
            n - 1
        )

        # -------------------------
        # BUY
        # -------------------------

        for j in range(entry_index, end + 1):

            hit_target = highs[j] >= buy_price
            hit_stop = lows[j] <= buy_stop

            # Ambiguous candle
            if hit_target and hit_stop:
                buy_result = 0
                break

            if hit_target:
                buy_result = 1
                break

            if hit_stop:
                buy_result = 0
                break

        # -------------------------
        # SELL
        # -------------------------

        for j in range(entry_index, end + 1):

            hit_target = lows[j] <= sell_price
            hit_stop = highs[j] >= sell_stop

            # Ambiguous candle
            if hit_target and hit_stop:
                sell_result = 0
                break

            if hit_target:
                sell_result = 1
                break

            if hit_stop:
                sell_result = 0
                break

        buy_target.append(buy_result)
        sell_target.append(sell_result)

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
):
    X = df[INTRADAY_FEATURE_COLUMNS]

    buy_prob = buy_model.predict_proba(X)[:, 1]
    sell_prob = sell_model.predict_proba(X)[:, 1]

    trades = []

    i = 0

    while i < len(df) - HORIZON - 1:

        buy_p = buy_prob[i]
        sell_p = sell_prob[i]

        signal = None

        # Both signals
        if (
            buy_p >= threshold
            and sell_p >= threshold
        ):
            if buy_p > sell_p + 0.05:
                signal = "BUY"

            elif sell_p > buy_p + 0.05:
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
            df["Open"].iloc[entry_index]
        )

        if signal == "BUY":

            target = entry * (
                1 + TARGET_PCT / 100
            )

            stop = entry * (
                1 - STOP_PCT / 100
            )

        else:

            target = entry * (
                1 - TARGET_PCT / 100
            )

            stop = entry * (
                1 + STOP_PCT / 100
            )

        exit_found = False
        pnl = 0.0
        exit_type = "TIME"

        end = min(
            entry_index + HORIZON,
            len(df) - 1
        )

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

                target_hit = high >= target
                stop_hit = low <= stop

                if target_hit and stop_hit:
                    exit_type = "NO TRADE"
                    pnl = 0.0
                    exit_found = True
                    break

                if target_hit:
                    pnl = TARGET_PCT
                    exit_type = "TARGET"
                    exit_found = True
                    break

                if stop_hit:
                    pnl = -STOP_PCT
                    exit_type = "STOP"
                    exit_found = True
                    break

            else:

                target_hit = low <= target
                stop_hit = high >= stop

                if target_hit and stop_hit:
                    exit_type = "NO TRADE"
                    pnl = 0.0
                    exit_found = True
                    break

                if target_hit:
                    pnl = TARGET_PCT
                    exit_type = "TARGET"
                    exit_found = True
                    break

                if stop_hit:
                    pnl = -STOP_PCT
                    exit_type = "STOP"
                    exit_found = True
                    break

        # TIME exit
        if not exit_found:

            exit_price = float(
                df["Close"].iloc[end]
            )

            if signal == "BUY":
                pnl = (
                    (exit_price - entry)
                    / entry
                ) * 100

            else:
                pnl = (
                    (entry - exit_price)
                    / entry
                ) * 100

            exit_type = "TIME"

        trades.append(
            {
                "index": i,
                "entry_index": entry_index,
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

def calculate_metrics(trades):

    if trades.empty:
        return {
            "trades": 0,
            "win_rate": 0,
            "pnl": 0,
            "profit_factor": 0,
            "drawdown": 0,
        }

    pnl = trades["pnl"]

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    win_rate = (
        len(wins) / len(pnl)
    ) * 100

    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())

    if gross_loss > 0:
        profit_factor = (
            gross_profit / gross_loss
        )
    else:
        profit_factor = np.inf

    equity = pnl.cumsum()

    running_max = equity.cummax()

    drawdown = equity - running_max

    max_drawdown = drawdown.min()

    return {
        "trades": len(trades),
        "win_rate": win_rate,
        "pnl": pnl.sum(),
        "profit_factor": profit_factor,
        "drawdown": max_drawdown,
    }


# ============================================================
# SELECT THRESHOLD ON VALIDATION
# ============================================================

def select_threshold(
    validation_df,
    buy_model,
    sell_model,
):

    best_threshold = THRESHOLDS[0]
    best_pnl = -float("inf")

    results = []

    for threshold in THRESHOLDS:

        trades = run_backtest(
            validation_df,
            buy_model,
            sell_model,
            threshold,
        )

        metrics = calculate_metrics(trades)

        results.append(
            (
                threshold,
                metrics
            )
        )

        if metrics["trades"] > 0:

            if metrics["pnl"] > best_pnl:

                best_pnl = metrics["pnl"]
                best_threshold = threshold

    return best_threshold, results


# ============================================================
# WALK FORWARD FOR ONE STOCK
# ============================================================

def validate_symbol(symbol):

    data = download_data(symbol)

    if data is None:
        return []

    data = add_features(data)

    data = create_targets(data)

    data = data.dropna(
        subset=INTRADAY_FEATURE_COLUMNS
        + [
            "BUY_TARGET",
            "SELL_TARGET",
        ]
    ).reset_index(drop=True)

    print(
        f"Usable rows: {len(data)}"
    )

    if len(data) < (
        TRAIN_SIZE
        + VALIDATION_SIZE
        + TEST_SIZE
    ):
        print(
            f"Not enough data for {symbol}"
        )
        return []

    results = []

    start = 0
    window_number = 1

    while True:

        train_end = start + TRAIN_SIZE

        validation_end = (
            train_end
            + VALIDATION_SIZE
        )

        test_end = (
            validation_end
            + TEST_SIZE
        )

        if test_end > len(data):
            break

        train = data.iloc[
            start:train_end
        ].copy()

        validation = data.iloc[
            train_end:validation_end
        ].copy()

        test = data.iloc[
            validation_end:test_end
        ].copy()

        print(
            f"\n{symbol} - WINDOW {window_number}"
        )

        print(
            f"Train: {len(train)} | "
            f"Validation: {len(validation)} | "
            f"Test: {len(test)}"
        )

        # -------------------------
        # Train BUY model
        # -------------------------

        X_train = train[
            INTRADAY_FEATURE_COLUMNS
        ]

        y_buy = train["BUY_TARGET"]

        y_sell = train["SELL_TARGET"]

        buy_model = train_model(
            X_train,
            y_buy
        )

        sell_model = train_model(
            X_train,
            y_sell
        )

        # -------------------------
        # Select threshold
        # ONLY validation
        # -------------------------

        threshold, validation_results = (
            select_threshold(
                validation,
                buy_model,
                sell_model,
            )
        )

        validation_trades = run_backtest(
            validation,
            buy_model,
            sell_model,
            threshold,
        )

        validation_metrics = calculate_metrics(
            validation_trades
        )

        # -------------------------
        # FINAL UNSEEN TEST
        # -------------------------

        test_trades = run_backtest(
            test,
            buy_model,
            sell_model,
            threshold,
        )

        test_metrics = calculate_metrics(
            test_trades
        )

        buy_count = (
            len(
                test_trades[
                    test_trades["signal"] == "BUY"
                ]
            )
            if not test_trades.empty
            else 0
        )

        sell_count = (
            len(
                test_trades[
                    test_trades["signal"] == "SELL"
                ]
            )
            if not test_trades.empty
            else 0
        )

        print(
            f"Threshold: {threshold:.2f}"
        )

        print(
            "Validation:"
        )

        print(
            f"  Trades: "
            f"{validation_metrics['trades']}"
        )

        print(
            f"  Win%: "
            f"{validation_metrics['win_rate']:.2f}"
        )

        print(
            f"  P&L: "
            f"{validation_metrics['pnl']:.2f}%"
        )

        print(
            f"  PF: "
            f"{validation_metrics['profit_factor']:.3f}"
        )

        print(
            "UNSEEN TEST:"
        )

        print(
            f"  Trades: "
            f"{test_metrics['trades']}"
        )

        print(
            f"  Win%: "
            f"{test_metrics['win_rate']:.2f}"
        )

        print(
            f"  P&L: "
            f"{test_metrics['pnl']:.2f}%"
        )

        print(
            f"  PF: "
            f"{test_metrics['profit_factor']:.3f}"
        )

        print(
            f"  DD: "
            f"{test_metrics['drawdown']:.2f}%"
        )

        print(
            f"  BUY: {buy_count} | "
            f"SELL: {sell_count}"
        )

        results.append(
            {
                "symbol": symbol,
                "window": window_number,
                "threshold": threshold,
                "validation_trades":
                    validation_metrics["trades"],
                "validation_pnl":
                    validation_metrics["pnl"],
                "validation_pf":
                    validation_metrics["profit_factor"],
                "test_trades":
                    test_metrics["trades"],
                "test_win_rate":
                    test_metrics["win_rate"],
                "test_pnl":
                    test_metrics["pnl"],
                "test_pf":
                    test_metrics["profit_factor"],
                "test_dd":
                    test_metrics["drawdown"],
                "buy_trades":
                    buy_count,
                "sell_trades":
                    sell_count,
            }
        )

        start += STEP
        window_number += 1

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning
    )

    all_results = []

    print("=" * 70)
    print("MULTI-STOCK INTRADAY VALIDATION")
    print("=" * 70)

    print(
        f"Target: {TARGET_PCT}%"
    )

    print(
        f"Stop: {STOP_PCT}%"
    )

    print(
        f"Horizon: {HORIZON} bars"
    )

    print(
        f"Train/Validation/Test: "
        f"{TRAIN_SIZE}/"
        f"{VALIDATION_SIZE}/"
        f"{TEST_SIZE}"
    )

    print(
        "Threshold selected on validation only."
    )

    for symbol in SYMBOLS:

        try:

            results = validate_symbol(
                symbol
            )

            all_results.extend(
                results
            )

        except Exception as e:

            print(
                f"\nERROR in {symbol}: {e}"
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

    output_file = (
        "data/"
        "intraday_multi_stock_validation.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    # ========================================================
    # PER-STOCK SUMMARY
    # ========================================================

    summary = []

    for symbol, group in results_df.groupby(
        "symbol"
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

        avg_pf = group[
            "test_pf"
        ].replace(
            [np.inf, -np.inf],
            np.nan
        ).mean()

        avg_win_rate = group[
            "test_win_rate"
        ].mean()

        summary.append(
            {
                "symbol": symbol,
                "windows": len(group),
                "trades": total_trades,
                "pnl": total_pnl,
                "avg_win_rate":
                    avg_win_rate,
                "positive_windows":
                    positive_windows,
                "avg_pf": avg_pf,
            }
        )

    summary_df = pd.DataFrame(
        summary
    )

    print("\n")
    print("=" * 70)
    print("PER-STOCK FINAL SUMMARY")
    print("=" * 70)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.3f}"
        )
    )

    # ========================================================
    # COMBINED SUMMARY
    # ========================================================

    total_trades = results_df[
        "test_trades"
    ].sum()

    total_pnl = results_df[
        "test_pnl"
    ].sum()

    positive_windows = (
        results_df["test_pnl"] > 0
    ).sum()

    total_windows = len(
        results_df
    )

    avg_pf = results_df[
        "test_pf"
    ].replace(
        [np.inf, -np.inf],
        np.nan
    ).mean()

    avg_win_rate = results_df[
        "test_win_rate"
    ].mean()

    print("\n")
    print("=" * 70)
    print("COMBINED FINAL RESULT")
    print("=" * 70)

    print(
        f"Stocks tested: "
        f"{len(SYMBOLS)}"
    )

    print(
        f"Total windows: "
        f"{total_windows}"
    )

    print(
        f"Total unseen trades: "
        f"{total_trades}"
    )

    print(
        f"Total gross P&L: "
        f"{total_pnl:.4f}%"
    )

    print(
        f"Average window win rate: "
        f"{avg_win_rate:.2f}%"
    )

    print(
        f"Positive windows: "
        f"{positive_windows}/"
        f"{total_windows}"
    )

    print(
        f"Average PF: "
        f"{avg_pf:.3f}"
    )

    print(
        "\nResults saved to:"
    )

    print(
        output_file
    )


if __name__ == "__main__":
    main()