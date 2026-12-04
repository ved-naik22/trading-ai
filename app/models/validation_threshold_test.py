from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS

warnings.filterwarnings("ignore")


# ============================================================
# CONFIG
# ============================================================

STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}

HORIZON = 6
TARGET_PCT = 0.002
STOP_PCT = 0.002

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

THRESHOLDS = [
    0.50,
    0.55,
    0.60,
]

RANDOM_STATE = 42


# ============================================================
# DATA
# ============================================================

def download_data(symbol: str) -> pd.DataFrame:

    data = yf.download(
        symbol,
        period="1mo",
        interval="5m",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data returned for {symbol}")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    data = data[required].dropna()

    return data


# ============================================================
# TARGET
# ============================================================

def create_target(data: pd.DataFrame) -> pd.Series:

    target = pd.Series(
        "NO TRADE",
        index=data.index,
        dtype="object",
    )

    opens = data["Open"].to_numpy()
    highs = data["High"].to_numpy()
    lows = data["Low"].to_numpy()

    n = len(data)

    for i in range(n - HORIZON - 1):

        entry_index = i + 1
        entry = opens[entry_index]

        if not np.isfinite(entry) or entry <= 0:
            continue

        buy_target = entry * (1 + TARGET_PCT)
        buy_stop = entry * (1 - STOP_PCT)

        sell_target = entry * (1 - TARGET_PCT)
        sell_stop = entry * (1 + STOP_PCT)

        label = "NO TRADE"

        for j in range(
            entry_index,
            min(entry_index + HORIZON, n),
        ):

            high = highs[j]
            low = lows[j]

            buy_target_hit = high >= buy_target
            buy_stop_hit = low <= buy_stop

            sell_target_hit = low <= sell_target
            sell_stop_hit = high >= sell_stop

            # Conservative ambiguity handling.
            if buy_target_hit and buy_stop_hit:
                label = "NO TRADE"
                break

            if sell_target_hit and sell_stop_hit:
                label = "NO TRADE"
                break

            if buy_target_hit:
                label = "BUY"
                break

            if sell_target_hit:
                label = "SELL"
                break

        target.iloc[i] = label

    return target


# ============================================================
# PREPARE DATASET
# ============================================================

def prepare_dataset(data: pd.DataFrame) -> pd.DataFrame:

    data = add_technical_indicators(data.copy())

    data["Target"] = create_target(data)

    data = data.iloc[: -(HORIZON + 1)].copy()

    features = [
        f
        for f in INTRADAY_FEATURE_COLUMNS
        if f in data.columns
    ]

    data = data.dropna(
        subset=features + ["Target"]
    )

    return data


# ============================================================
# MODEL
# ============================================================

def train_model(
    X: pd.DataFrame,
    y: pd.Series,
) -> RandomForestClassifier:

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
# EXACT TRADE SIMULATION
# ============================================================

def simulate(
    data: pd.DataFrame,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    model: RandomForestClassifier,
    threshold: float,
) -> dict:

    opens = data["Open"].to_numpy()
    highs = data["High"].to_numpy()
    lows = data["Low"].to_numpy()
    closes = data["Close"].to_numpy()

    returns = []

    for i in range(len(data) - HORIZON - 1):

        prediction = predictions[i]

        confidence = float(
            np.max(probabilities[i])
        )

        if confidence < threshold:
            continue

        if prediction == "NO TRADE":
            continue

        entry_index = i + 1

        entry = opens[entry_index]

        if not np.isfinite(entry) or entry <= 0:
            continue

        if prediction == "BUY":

            target = entry * (1 + TARGET_PCT)
            stop = entry * (1 - STOP_PCT)

        else:

            target = entry * (1 - TARGET_PCT)
            stop = entry * (1 + STOP_PCT)

        result = None

        for j in range(
            entry_index,
            min(entry_index + HORIZON, len(data)),
        ):

            high = highs[j]
            low = lows[j]

            if prediction == "BUY":

                target_hit = high >= target
                stop_hit = low <= stop

                if target_hit and stop_hit:
                    result = -STOP_PCT
                    break

                if target_hit:
                    result = TARGET_PCT
                    break

                if stop_hit:
                    result = -STOP_PCT
                    break

            else:

                target_hit = low <= target
                stop_hit = high >= stop

                if target_hit and stop_hit:
                    result = -STOP_PCT
                    break

                if target_hit:
                    result = TARGET_PCT
                    break

                if stop_hit:
                    result = -STOP_PCT
                    break

        # Time exit.
        if result is None:

            final_index = min(
                entry_index + HORIZON - 1,
                len(data) - 1,
            )

            final_price = closes[final_index]

            if prediction == "BUY":

                result = (
                    final_price / entry
                ) - 1

            else:

                result = (
                    entry / final_price
                ) - 1

        returns.append(result)

    if not returns:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "gross_return": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }

    returns = np.asarray(
        returns,
        dtype=float,
    )

    wins = returns[returns > 0]
    losses = returns[returns < 0]

    win_rate = (
        len(wins) / len(returns)
    )

    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf
    )

    equity = np.cumsum(returns)

    running_max = np.maximum.accumulate(
        equity
    )

    drawdown = equity - running_max

    max_drawdown = drawdown.min()

    return {
        "trades": len(returns),
        "win_rate": win_rate,
        "gross_return": returns.sum(),
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("#" * 70)
    print("VALIDATION THRESHOLD SELECTION")
    print("#" * 70)

    validation_results = []
    test_data_store = {}

    for stock, symbol in STOCKS.items():

        print()
        print("=" * 70)
        print(stock)
        print("=" * 70)

        print("Downloading...")

        try:
            raw = download_data(symbol)
            data = prepare_dataset(raw)

        except Exception as exc:

            print(f"ERROR: {exc}")
            continue

        n = len(data)

        train_end = int(
            n * TRAIN_RATIO
        )

        validation_end = int(
            n * (TRAIN_RATIO + VALIDATION_RATIO)
        )

        features = [
            f
            for f in INTRADAY_FEATURE_COLUMNS
            if f in data.columns
        ]

        X = data[features]
        y = data["Target"]

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]

        X_validation = X.iloc[
            train_end:validation_end
        ]

        y_validation = y.iloc[
            train_end:validation_end
        ]

        X_test = X.iloc[validation_end:]

        print(
            f"Train={len(X_train)} "
            f"Validation={len(X_validation)} "
            f"Test={len(X_test)}"
        )

        model = train_model(
            X_train,
            y_train,
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_predictions = model.predict(
            X_validation
        )

        val_probabilities = model.predict_proba(
            X_validation
        )

        validation_data = data.iloc[
            train_end:validation_end
        ].copy()

        print()
        print("Validation:")

        for threshold in THRESHOLDS:

            stats = simulate(
                validation_data,
                val_predictions,
                val_probabilities,
                model,
                threshold,
            )

            validation_results.append(
                {
                    "Stock": stock,
                    "Threshold": threshold,
                    **stats,
                }
            )

            print(
                f"{threshold * 100:.0f}%  "
                f"Trades={stats['trades']:3d}  "
                f"Win={stats['win_rate'] * 100:6.2f}%  "
                f"Return={stats['gross_return'] * 100:7.2f}%  "
                f"PF={stats['profit_factor']:.3f}  "
                f"DD={stats['max_drawdown'] * 100:7.2f}%"
            )

        # ----------------------------------------------------
        # STORE TEST DATA
        # ----------------------------------------------------

        test_data_store[stock] = (
            data.iloc[validation_end:].copy(),
            model,
        )

    # ========================================================
    # SELECT THRESHOLD USING VALIDATION ONLY
    # ========================================================

    validation_df = pd.DataFrame(
        validation_results
    )

    print()
    print("#" * 70)
    print("VALIDATION SUMMARY")
    print("#" * 70)

    summary = []

    for threshold in THRESHOLDS:

        subset = validation_df[
            validation_df["Threshold"]
            == threshold
        ]

        trades = int(
            subset["trades"].sum()
        )

        gross_return = subset[
            "gross_return"
        ].sum()

        wins = sum(
            row["trades"] * row["win_rate"]
            for _, row in subset.iterrows()
        )

        win_rate = (
            wins / trades
            if trades > 0
            else 0
        )

        summary.append(
            {
                "Threshold": threshold,
                "Trades": trades,
                "Win_Rate": win_rate,
                "Gross_Return": gross_return,
            }
        )

        print(
            f"{threshold * 100:.0f}%  "
            f"Trades={trades:3d}  "
            f"Win={win_rate * 100:6.2f}%  "
            f"Gross={gross_return * 100:7.2f}%"
        )

    summary_df = pd.DataFrame(summary)

    # --------------------------------------------------------
    # Selection rule
    #
    # Highest validation gross return among thresholds
    # with at least 20 combined trades.
    # --------------------------------------------------------

    eligible = summary_df[
        summary_df["Trades"] >= 20
    ]

    if eligible.empty:

        print(
            "\nNo threshold has enough validation trades."
        )

        return

    selected = eligible.sort_values(
        "Gross_Return",
        ascending=False,
    ).iloc[0]

    selected_threshold = float(
        selected["Threshold"]
    )

    print()
    print("#" * 70)
    print("LOCKED THRESHOLD")
    print("#" * 70)

    print(
        f"Selected threshold: "
        f"{selected_threshold * 100:.0f}%"
    )

    print(
        "This threshold was selected "
        "using VALIDATION DATA ONLY."
    )

    # ========================================================
    # FINAL TEST
    # ========================================================

    print()
    print("#" * 70)
    print("UNTOUCHED TEST RESULTS")
    print("#" * 70)

    test_results = []

    for stock, (
        test_data,
        model,
    ) in test_data_store.items():

        features = [
            f
            for f in INTRADAY_FEATURE_COLUMNS
            if f in test_data.columns
        ]

        X_test = test_data[features]

        predictions = model.predict(
            X_test
        )

        probabilities = model.predict_proba(
            X_test
        )

        stats = simulate(
            test_data,
            predictions,
            probabilities,
            model,
            selected_threshold,
        )

        test_results.append(
            {
                "Stock": stock,
                **stats,
            }
        )

        print(
            f"{stock:<12} "
            f"Trades={stats['trades']:3d}  "
            f"Win={stats['win_rate'] * 100:6.2f}%  "
            f"Return={stats['gross_return'] * 100:7.2f}%  "
            f"PF={stats['profit_factor']:.3f}  "
            f"DD={stats['max_drawdown'] * 100:7.2f}%"
        )

    # ========================================================
    # SAVE
    # ========================================================

    validation_df.to_csv(
        "validation_threshold_results.csv",
        index=False,
    )

    summary_df.to_csv(
        "validation_threshold_summary.csv",
        index=False,
    )

    pd.DataFrame(
        test_results
    ).to_csv(
        "locked_threshold_test_results.csv",
        index=False,
    )

    print()
    print("#" * 70)
    print("Saved:")
    print("validation_threshold_results.csv")
    print("validation_threshold_summary.csv")
    print("locked_threshold_test_results.csv")
    print("#" * 70)


if __name__ == "__main__":
    main()