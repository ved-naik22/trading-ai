from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.indicators import add_technical_indicators


# ============================================================
# CONFIGURATION
# ============================================================

HDFCBANK = "HDFCBANK.NS"
NIFTY = "^NSEI"
BANKNIFTY = "^NSEBANK"

TARGET_PCT = 0.75
STOP_PCT = 0.50
HORIZON_DAYS = 2

CONFIDENCE_THRESHOLDS = [
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]

DEVELOPMENT_PERCENT = 0.70
VALIDATION_PERCENT = 0.30

MIN_VALIDATION_TRADES = 10


# ============================================================
# HDFCBANK FEATURES
# ============================================================

HDFCBANK_FEATURES = [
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
# DOWNLOAD
# ============================================================

def download_daily(symbol, name):

    print(
        f"Downloading {name}..."
    )

    data = yf.download(
        symbol,
        period="5y",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:

        raise RuntimeError(
            f"No data returned for {name}"
        )

    if isinstance(
        data.columns,
        pd.MultiIndex,
    ):

        data.columns = (
            data.columns
            .get_level_values(0)
        )

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = [
        col
        for col in required
        if col not in data.columns
    ]

    if missing:

        raise RuntimeError(
            f"{name} missing columns: {missing}"
        )

    data = data[
        required
    ].copy()

    data.index = pd.to_datetime(
        data.index
    )

    data.sort_index(
        inplace=True
    )

    print(
        f"{name} rows: {len(data)}"
    )

    return data


# ============================================================
# MARKET CONTEXT
# ============================================================

def create_market_context(
    nifty,
    banknifty,
):

    context = pd.DataFrame(
        index=nifty.index
    )

    # --------------------------------------------------------
    # NIFTY
    # --------------------------------------------------------

    nifty_close = nifty[
        "Close"
    ]

    context["NIFTY_Return_1D"] = (
        nifty_close
        .pct_change()
        * 100
    )

    context["NIFTY_Return_5D"] = (
        nifty_close
        .pct_change(5)
        * 100
    )

    context["NIFTY_SMA20"] = (
        nifty_close
        / nifty_close.rolling(20).mean()
        - 1
    ) * 100

    context["NIFTY_SMA50"] = (
        nifty_close
        / nifty_close.rolling(50).mean()
        - 1
    ) * 100

    context["NIFTY_Trend"] = (
        context["NIFTY_SMA20"]
        - context["NIFTY_SMA50"]
    )

    # --------------------------------------------------------
    # BANK NIFTY
    # --------------------------------------------------------

    bank_close = banknifty[
        "Close"
    ]

    context["BANK_Return_1D"] = (
        bank_close
        .pct_change()
        * 100
    )

    context["BANK_Return_5D"] = (
        bank_close
        .pct_change(5)
        * 100
    )

    context["BANK_SMA20"] = (
        bank_close
        / bank_close.rolling(20).mean()
        - 1
    ) * 100

    context["BANK_SMA50"] = (
        bank_close
        / bank_close.rolling(50).mean()
        - 1
    ) * 100

    context["BANK_Trend"] = (
        context["BANK_SMA20"]
        - context["BANK_SMA50"]
    )

    return context


# ============================================================
# SELL TARGET
# ============================================================

def create_sell_target(data):

    data = data.copy()

    targets = []

    for i in range(len(data)):

        entry_index = i + 1

        if (
            entry_index >= len(data)
            or entry_index + HORIZON_DAYS
            > len(data)
        ):

            targets.append(np.nan)
            continue

        entry_price = float(
            data.iloc[
                entry_index
            ]["Open"]
        )

        target_price = (
            entry_price
            * (1 - TARGET_PCT / 100)
        )

        stop_price = (
            entry_price
            * (1 + STOP_PCT / 100)
        )

        result = 0

        for j in range(
            entry_index,
            entry_index + HORIZON_DAYS,
        ):

            high = float(
                data.iloc[j]["High"]
            )

            low = float(
                data.iloc[j]["Low"]
            )

            target_hit = (
                low <= target_price
            )

            stop_hit = (
                high >= stop_price
            )

            # Conservative ambiguity.
            if (
                target_hit
                and stop_hit
            ):

                result = 0
                break

            if stop_hit:

                result = 0
                break

            if target_hit:

                result = 1
                break

        targets.append(result)

    data["Target"] = targets

    return data


# ============================================================
# PREPARE HDFCBANK DATA
# ============================================================

def prepare_data(
    hdfcbank,
    nifty,
    banknifty,
):

    hdfcbank = add_technical_indicators(
        hdfcbank.copy()
    )

    context = create_market_context(
        nifty,
        banknifty,
    )

    # Align everything by trading date.
    data = hdfcbank.join(
        context,
        how="inner",
    )

    data = create_sell_target(
        data
    )

    context_features = [
        "NIFTY_Return_1D",
        "NIFTY_Return_5D",
        "NIFTY_SMA20",
        "NIFTY_SMA50",
        "NIFTY_Trend",
        "BANK_Return_1D",
        "BANK_Return_5D",
        "BANK_SMA20",
        "BANK_SMA50",
        "BANK_Trend",
    ]

    all_features = (
        HDFCBANK_FEATURES
        + context_features
    )

    data = data.dropna(
        subset=all_features + ["Target"]
    )

    data["Target"] = (
        data["Target"].astype(int)
    )

    return data, context_features


# ============================================================
# MODEL
# ============================================================

def create_model():

    return RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    )


# ============================================================
# SELL PROBABILITY
# ============================================================

def sell_probability(
    model,
    X,
):

    probabilities = (
        model.predict_proba(X)
    )

    classes = list(
        model.classes_
    )

    if 1 not in classes:

        return np.zeros(
            len(X)
        )

    sell_index = classes.index(1)

    return probabilities[
        :,
        sell_index,
    ]


# ============================================================
# TRADE SIMULATION
# ============================================================

def simulate_trade(
    data,
    index,
):

    entry_index = index + 1

    if (
        entry_index >= len(data)
        or entry_index + HORIZON_DAYS
        > len(data)
    ):

        return 0.0

    entry_price = float(
        data.iloc[
            entry_index
        ]["Open"]
    )

    target_price = (
        entry_price
        * (1 - TARGET_PCT / 100)
    )

    stop_price = (
        entry_price
        * (1 + STOP_PCT / 100)
    )

    for j in range(
        entry_index,
        entry_index + HORIZON_DAYS,
    ):

        high = float(
            data.iloc[j]["High"]
        )

        low = float(
            data.iloc[j]["Low"]
        )

        target_hit = (
            low <= target_price
        )

        stop_hit = (
            high >= stop_price
        )

        if (
            target_hit
            and stop_hit
        ):

            return -STOP_PCT

        if stop_hit:

            return -STOP_PCT

        if target_hit:

            return TARGET_PCT

    # Time exit.
    final_close = float(
        data.iloc[
            entry_index
            + HORIZON_DAYS
            - 1
        ]["Close"]
    )

    return (
        (
            entry_price
            - final_close
        )
        / entry_price
        * 100
    )


# ============================================================
# STATISTICS
# ============================================================

def calculate_stats(
    returns
):

    returns = list(returns)

    if not returns:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "pnl": 0.0,
            "pf": 0.0,
            "dd": 0.0,
        }

    series = pd.Series(
        returns,
        dtype=float,
    )

    wins = series[
        series > 0
    ]

    losses = series[
        series < 0
    ]

    trades = len(series)

    win_rate = (
        len(wins)
        / trades
        * 100
    )

    pnl = series.sum()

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

        pf = float("inf")

    equity = series.cumsum()

    peak = equity.cummax()

    drawdown = (
        equity - peak
    )

    dd = drawdown.min()

    return {
        "trades": trades,
        "win_rate": win_rate,
        "pnl": pnl,
        "pf": pf,
        "dd": dd,
    }


# ============================================================
# EVALUATE
# ============================================================

def evaluate(
    data,
    probabilities,
    threshold,
    start_index,
):

    returns = []

    for local_index, probability in enumerate(
        probabilities
    ):

        if probability < threshold:
            continue

        absolute_index = (
            start_index
            + local_index
        )

        result = simulate_trade(
            data,
            absolute_index,
        )

        returns.append(result)

    return calculate_stats(
        returns
    )


# ============================================================
# RUN MODEL
# ============================================================

def run_model(
    data,
    feature_columns,
    model_name,
):

    X = data[
        feature_columns
    ]

    y = data["Target"]

    # --------------------------------------------------------
    # DEVELOPMENT / FINAL TEST
    # --------------------------------------------------------

    development_end = int(
        len(data)
        * DEVELOPMENT_PERCENT
    )

    X_development = X.iloc[
        :development_end
    ]

    y_development = y.iloc[
        :development_end
    ]

    # --------------------------------------------------------
    # TRAIN / VALIDATION
    # --------------------------------------------------------

    validation_split = int(
        len(X_development)
        * (1 - VALIDATION_PERCENT)
    )

    X_train = X_development.iloc[
        :validation_split
    ]

    y_train = y_development.iloc[
        :validation_split
    ]

    X_validation = X_development.iloc[
        validation_split:
    ]

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    validation_probability = (
        sell_probability(
            model,
            X_validation,
        )
    )

    # --------------------------------------------------------
    # THRESHOLD TEST
    # --------------------------------------------------------

    threshold_results = []

    for threshold in CONFIDENCE_THRESHOLDS:

        stats = evaluate(
            data,
            validation_probability,
            threshold,
            validation_split,
        )

        if (
            stats["trades"]
            >= MIN_VALIDATION_TRADES
        ):

            threshold_results.append(
                (
                    threshold,
                    stats,
                )
            )

    if not threshold_results:

        raise RuntimeError(
            f"No valid threshold for {model_name}"
        )

    best_threshold, validation_stats = max(
        threshold_results,
        key=lambda item: (
            item[1]["pnl"],
            item[1]["pf"],
        ),
    )

    # --------------------------------------------------------
    # FINAL MODEL
    # --------------------------------------------------------

    final_model = create_model()

    final_model.fit(
        X_development,
        y_development,
    )

    X_test = X.iloc[
        development_end:
    ]

    test_probability = (
        sell_probability(
            final_model,
            X_test,
        )
    )

    test_stats = evaluate(
        data,
        test_probability,
        best_threshold,
        development_end,
    )

    return (
        best_threshold,
        validation_stats,
        test_stats,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 80)
    print("HDFCBANK MARKET CONTEXT EXPERIMENT")
    print("=" * 80)

    print()
    print(
        f"Target  : {TARGET_PCT:.2f}%"
    )

    print(
        f"Stop    : {STOP_PCT:.2f}%"
    )

    print(
        f"Horizon : {HORIZON_DAYS} days"
    )

    print()
    print(
        "Downloading market data..."
    )

    hdfcbank = download_daily(
        HDFCBANK,
        "HDFCBANK",
    )

    nifty = download_daily(
        NIFTY,
        "NIFTY 50",
    )

    banknifty = download_daily(
        BANKNIFTY,
        "BANK NIFTY",
    )

    data, context_features = prepare_data(
        hdfcbank,
        nifty,
        banknifty,
    )

    print()
    print(
        f"Usable rows: {len(data)}"
    )

    print()
    print(
        "Target distribution:"
    )

    print(
        data["Target"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # ========================================================
    # MODEL A
    # ========================================================

    print()
    print("=" * 80)
    print("MODEL A - HDFCBANK TECHNICAL INDICATORS ONLY")
    print("=" * 80)

    (
        baseline_threshold,
        baseline_validation,
        baseline_test,
    ) = run_model(
        data,
        HDFCBANK_FEATURES,
        "BASELINE",
    )

    print()
    print(
        f"Locked threshold : "
        f"{baseline_threshold:.2f}"
    )

    print(
        f"Validation       : "
        f"{baseline_validation['trades']} trades | "
        f"{baseline_validation['win_rate']:.2f}% | "
        f"{baseline_validation['pnl']:+.2f}% | "
        f"PF {baseline_validation['pf']:.3f}"
    )

    print(
        f"FINAL TEST       : "
        f"{baseline_test['trades']} trades | "
        f"{baseline_test['win_rate']:.2f}% | "
        f"{baseline_test['pnl']:+.2f}% | "
        f"PF {baseline_test['pf']:.3f} | "
        f"DD {baseline_test['dd']:+.2f}%"
    )

    # ========================================================
    # MODEL B
    # ========================================================

    print()
    print("=" * 80)
    print("MODEL B - HDFCBANK + NIFTY + BANK NIFTY")
    print("=" * 80)

    context_features_all = (
        HDFCBANK_FEATURES
        + context_features
    )

    (
        context_threshold,
        context_validation,
        context_test,
    ) = run_model(
        data,
        context_features_all,
        "MARKET_CONTEXT",
    )

    print()
    print(
        f"Locked threshold : "
        f"{context_threshold:.2f}"
    )

    print(
        f"Validation       : "
        f"{context_validation['trades']} trades | "
        f"{context_validation['win_rate']:.2f}% | "
        f"{context_validation['pnl']:+.2f}% | "
        f"PF {context_validation['pf']:.3f}"
    )

    print(
        f"FINAL TEST       : "
        f"{context_test['trades']} trades | "
        f"{context_test['win_rate']:.2f}% | "
        f"{context_test['pnl']:+.2f}% | "
        f"PF {context_test['pf']:.3f} | "
        f"DD {context_test['dd']:+.2f}%"
    )

    # ========================================================
    # COMPARISON
    # ========================================================

    print()
    print("=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)

    print()

    print(
        f"{'Metric':<20}"
        f"{'Baseline':>15}"
        f"{'Market Context':>20}"
    )

    print("-" * 55)

    print(
        f"{'Trades':<20}"
        f"{baseline_test['trades']:>15}"
        f"{context_test['trades']:>20}"
    )

    print(
        f"{'Win rate':<20}"
        f"{baseline_test['win_rate']:>14.2f}%"
        f"{context_test['win_rate']:>19.2f}%"
    )

    print(
        f"{'P&L':<20}"
        f"{baseline_test['pnl']:>14.2f}%"
        f"{context_test['pnl']:>19.2f}%"
    )

    print(
        f"{'Profit factor':<20}"
        f"{baseline_test['pf']:>15.3f}"
        f"{context_test['pf']:>20.3f}"
    )

    print(
        f"{'Max drawdown':<20}"
        f"{baseline_test['dd']:>14.2f}%"
        f"{context_test['dd']:>19.2f}%"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "The final test period was not used "
        "to choose the confidence threshold."
    )

    print(
        "No options data is used in this experiment."
    )

    print(
        "This experiment does not prove future profitability."
    )


if __name__ == "__main__":

    main()