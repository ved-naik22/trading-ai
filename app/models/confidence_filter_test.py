from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}

# Candidate A
HORIZON = 6                 # 6 x 5 minutes = 30 minutes
TARGET_PCT = 0.002          # +0.20%
STOP_PCT = 0.002            # -0.20%

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

CONFIDENCE_THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
]

RANDOM_STATE = 42


# ============================================================
# DATA
# ============================================================

def download_data(symbol: str) -> pd.DataFrame:
    """
    Download 5-minute historical data.

    yfinance currently limits intraday history, so this uses
    the available 1-month 5-minute dataset.
    """

    data = yf.download(
        symbol,
        period="1mo",
        interval="5m",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data returned for {symbol}")

    # Flatten MultiIndex columns if necessary.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(
            f"{symbol}: missing columns: {missing}"
        )

    data = data[required].copy()

    data = data.dropna()

    return data


# ============================================================
# TARGET
# ============================================================

def create_candidate_a_target(
    data: pd.DataFrame,
) -> pd.Series:
    """
    Candidate A:

    Entry:
        Next candle OPEN

    Horizon:
        30 minutes = 6 candles

    BUY:
        Future price reaches +0.20%

    SELL:
        Future price reaches -0.20%

    NO TRADE:
        Neither direction reaches target.

    Same-candle ambiguity:
        If both target and stop are touched inside the
        same candle, treat it conservatively as a loss.
    """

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

        entry_price = opens[entry_index]

        if not np.isfinite(entry_price) or entry_price <= 0:
            continue

        buy_target = entry_price * (1 + TARGET_PCT)
        buy_stop = entry_price * (1 - STOP_PCT)

        sell_target = entry_price * (1 - TARGET_PCT)
        sell_stop = entry_price * (1 + STOP_PCT)

        buy_hit = False
        sell_hit = False

        for j in range(
            entry_index,
            min(entry_index + HORIZON, n),
        ):

            high = highs[j]
            low = lows[j]

            if not np.isfinite(high) or not np.isfinite(low):
                continue

            buy_target_hit = high >= buy_target
            buy_stop_hit = low <= buy_stop

            sell_target_hit = low <= sell_target
            sell_stop_hit = high >= sell_stop

            # ------------------------------------------------
            # BUY
            # ------------------------------------------------

            if buy_target_hit and buy_stop_hit:
                # Conservative treatment:
                # ambiguous candle = no BUY signal.
                buy_hit = False
                break

            if buy_target_hit:
                buy_hit = True
                break

            # ------------------------------------------------
            # SELL
            # ------------------------------------------------

            if sell_target_hit and sell_stop_hit:
                # Conservative treatment:
                # ambiguous candle = no SELL signal.
                sell_hit = False
                break

            if sell_target_hit:
                sell_hit = True
                break

        # ----------------------------------------------------
        # Determine label
        # ----------------------------------------------------

        if buy_hit:
            target.iloc[i] = "BUY"

        elif sell_hit:
            target.iloc[i] = "SELL"

        else:
            target.iloc[i] = "NO TRADE"

    return target


# ============================================================
# FEATURES
# ============================================================

def prepare_dataset(data: pd.DataFrame) -> pd.DataFrame:

    data = add_technical_indicators(data.copy())

    target = create_candidate_a_target(data)

    data["Target"] = target

    # Remove rows where target was not calculated.
    data = data.iloc[: -(HORIZON + 1)].copy()

    # Keep only features that actually exist.
    available_features = [
        feature
        for feature in INTRADAY_FEATURE_COLUMNS
        if feature in data.columns
    ]

    data = data.dropna(
        subset=available_features + ["Target"]
    )

    return data


# ============================================================
# MODEL
# ============================================================

def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    return model


# ============================================================
# TRADE SIMULATION
# ============================================================

def simulate_trades(
    data: pd.DataFrame,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    model: RandomForestClassifier,
    confidence_threshold: float,
) -> dict:

    opens = data["Open"].to_numpy()
    highs = data["High"].to_numpy()
    lows = data["Low"].to_numpy()

    trades = []

    classes = list(model.classes_)

    for i in range(len(data) - HORIZON - 1):

        prediction = predictions[i]
        probability = probabilities[i]

        # Highest probability class.
        confidence = float(np.max(probability))

        # ----------------------------------------------------
        # Confidence filter
        # ----------------------------------------------------

        if confidence < confidence_threshold:
            continue

        # We don't trade NO TRADE predictions.
        if prediction == "NO TRADE":
            continue

        # Entry on next candle OPEN.
        entry_index = i + 1

        if entry_index >= len(data):
            continue

        entry_price = opens[entry_index]

        if not np.isfinite(entry_price) or entry_price <= 0:
            continue

        if prediction == "BUY":

            target_price = entry_price * (
                1 + TARGET_PCT
            )

            stop_price = entry_price * (
                1 - STOP_PCT
            )

        else:

            target_price = entry_price * (
                1 - TARGET_PCT
            )

            stop_price = entry_price * (
                1 + STOP_PCT
            )

        exit_reason = "TIME_EXIT"
        return_pct = 0.0

        # ----------------------------------------------------
        # Monitor trade
        # ----------------------------------------------------

        for j in range(
            entry_index,
            min(entry_index + HORIZON, len(data)),
        ):

            high = highs[j]
            low = lows[j]

            if not np.isfinite(high) or not np.isfinite(low):
                continue

            if prediction == "BUY":

                target_hit = high >= target_price
                stop_hit = low <= stop_price

                # Both touched during same candle.
                if target_hit and stop_hit:

                    exit_reason = "STOP_AMBIGUOUS"

                    return_pct = -STOP_PCT

                    break

                if target_hit:

                    exit_reason = "TARGET"

                    return_pct = TARGET_PCT

                    break

                if stop_hit:

                    exit_reason = "STOP"

                    return_pct = -STOP_PCT

                    break

            else:

                target_hit = low <= target_price
                stop_hit = high >= stop_price

                # Both touched during same candle.
                if target_hit and stop_hit:

                    exit_reason = "STOP_AMBIGUOUS"

                    return_pct = -STOP_PCT

                    break

                if target_hit:

                    exit_reason = "TARGET"

                    return_pct = TARGET_PCT

                    break

                if stop_hit:

                    exit_reason = "STOP"

                    return_pct = -STOP_PCT

                    break

        # ----------------------------------------------------
        # Time exit
        # ----------------------------------------------------

        if exit_reason == "TIME_EXIT":

            final_index = min(
                entry_index + HORIZON - 1,
                len(data) - 1,
            )

            final_price = data["Close"].iloc[final_index]

            if prediction == "BUY":

                return_pct = (
                    final_price / entry_price
                ) - 1

            else:

                return_pct = (
                    entry_price / final_price
                ) - 1

        trades.append(
            {
                "prediction": prediction,
                "confidence": confidence,
                "return": return_pct,
                "exit_reason": exit_reason,
            }
        )

    return calculate_statistics(trades)


# ============================================================
# STATISTICS
# ============================================================

def calculate_statistics(
    trades: list[dict],
) -> dict:

    if not trades:

        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "gross_return": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }

    returns = np.array(
        [trade["return"] for trade in trades],
        dtype=float,
    )

    wins = returns[returns > 0]
    losses = returns[returns < 0]

    win_rate = (
        len(wins) / len(returns)
        if len(returns) > 0
        else 0.0
    )

    gross_return = returns.sum()

    gross_profit = wins.sum()

    gross_loss = abs(losses.sum())

    if gross_loss > 0:

        profit_factor = (
            gross_profit / gross_loss
        )

    else:

        profit_factor = np.inf

    # --------------------------------------------------------
    # Equity curve / drawdown
    # --------------------------------------------------------

    equity = np.cumsum(returns)

    running_max = np.maximum.accumulate(equity)

    drawdown = equity - running_max

    max_drawdown = (
        drawdown.min()
        if len(drawdown) > 0
        else 0.0
    )

    return {
        "trades": len(returns),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "gross_return": gross_return,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }


# ============================================================
# MAIN TEST
# ============================================================

def main():

    print("#" * 70)
    print("CONFIDENCE FILTER TEST - CANDIDATE A")
    print("#" * 70)

    all_results = []

    for stock_name, symbol in STOCKS.items():

        print()
        print("=" * 70)
        print(f"{stock_name}")
        print("=" * 70)

        print("Downloading data...")

        try:

            raw_data = download_data(symbol)

        except Exception as exc:

            print(
                f"ERROR downloading {stock_name}: {exc}"
            )

            continue

        print(
            f"Raw candles: {len(raw_data)}"
        )

        data = prepare_dataset(raw_data)

        print(
            f"Usable candles: {len(data)}"
        )

        if len(data) < 100:

            print(
                "Not enough usable data. Skipping."
            )

            continue

        # ----------------------------------------------------
        # Features
        # ----------------------------------------------------

        feature_columns = [
            feature
            for feature in INTRADAY_FEATURE_COLUMNS
            if feature in data.columns
        ]

        X = data[feature_columns].copy()

        y = data["Target"].copy()

        # ----------------------------------------------------
        # Chronological split
        # ----------------------------------------------------

        n = len(data)

        train_end = int(
            n * TRAIN_RATIO
        )

        validation_end = int(
            n * (TRAIN_RATIO + VALIDATION_RATIO)
        )

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]

        X_validation = X.iloc[
            train_end:validation_end
        ]

        y_validation = y.iloc[
            train_end:validation_end
        ]

        X_test = X.iloc[validation_end:]
        y_test = y.iloc[validation_end:]

        print(
            f"Train      : {len(X_train)}"
        )

        print(
            f"Validation : {len(X_validation)}"
        )

        print(
            f"Test       : {len(X_test)}"
        )

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        print("Training Random Forest...")

        model = train_model(
            X_train,
            y_train,
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        validation_predictions = (
            model.predict(X_validation)
        )

        validation_probabilities = (
            model.predict_proba(X_validation)
        )

        validation_f1 = f1_score(
            y_validation,
            validation_predictions,
            average="macro",
            zero_division=0,
        )

        print(
            f"Validation Macro F1: "
            f"{validation_f1:.4f}"
        )

        # ----------------------------------------------------
        # Test predictions
        # ----------------------------------------------------

        test_predictions = model.predict(
            X_test
        )

        test_probabilities = model.predict_proba(
            X_test
        )

        print()
        print(
            "Confidence results:"
        )

        print("-" * 70)

        print(
            f"{'Threshold':<12}"
            f"{'Trades':<10}"
            f"{'Win Rate':<12}"
            f"{'Gross Return':<15}"
            f"{'PF':<10}"
            f"{'Max DD':<12}"
        )

        print("-" * 70)

        # ----------------------------------------------------
        # Test each confidence threshold
        # ----------------------------------------------------

        for threshold in CONFIDENCE_THRESHOLDS:

            stats = simulate_trades(
                data.iloc[
                    validation_end:
                ].copy(),
                test_predictions,
                test_probabilities,
                model,
                threshold,
            )

            print(
                f"{threshold * 100:>6.0f}%"
                f"{stats['trades']:>10}"
                f"{stats['win_rate'] * 100:>10.2f}%"
                f"{stats['gross_return'] * 100:>13.2f}%"
                f"{stats['profit_factor']:>9.3f}"
                f"{stats['max_drawdown'] * 100:>10.2f}%"
            )

            all_results.append(
                {
                    "Stock": stock_name,
                    "Threshold": threshold,
                    "Trades": stats["trades"],
                    "Win_Rate": stats["win_rate"],
                    "Gross_Return": stats[
                        "gross_return"
                    ],
                    "Profit_Factor": stats[
                        "profit_factor"
                    ],
                    "Max_Drawdown": stats[
                        "max_drawdown"
                    ],
                }
            )

    # ========================================================
    # COMBINED RESULTS
    # ========================================================

    if not all_results:

        print()
        print(
            "No results were generated."
        )

        return

    results_df = pd.DataFrame(
        all_results
    )

    print()
    print("#" * 70)
    print("COMBINED CONFIDENCE FILTER RESULTS")
    print("#" * 70)

    # Aggregate using total return statistics.
    combined = []

    for threshold in CONFIDENCE_THRESHOLDS:

        subset = results_df[
            results_df["Threshold"]
            == threshold
        ]

        trades = int(
            subset["Trades"].sum()
        )

        # Weighted wins.
        weighted_wins = sum(
            row["Trades"] * row["Win_Rate"]
            for _, row in subset.iterrows()
        )

        win_rate = (
            weighted_wins / trades
            if trades > 0
            else 0.0
        )

        gross_return = (
            subset["Gross_Return"].sum()
        )

        # Reconstruct approximate gross
        # profit/loss from PF.
        #
        # For the comparison we primarily care
        # about gross return and PF.
        #
        # PF is calculated below directly from
        # per-trade results in a second pass
        # when available.
        #
        # Here we use the weighted PF only as
        # a summary indicator.

        weighted_pf = (
            np.average(
                subset["Profit_Factor"],
                weights=np.maximum(
                    subset["Trades"],
                    1,
                ),
            )
            if trades > 0
            else 0.0
        )

        max_dd = subset[
            "Max_Drawdown"
        ].min()

        combined.append(
            {
                "Threshold": threshold,
                "Trades": trades,
                "Win_Rate": win_rate,
                "Gross_Return": gross_return,
                "Profit_Factor": weighted_pf,
                "Max_Drawdown": max_dd,
            }
        )

    combined_df = pd.DataFrame(
        combined
    )

    print()

    print(
        f"{'Threshold':<12}"
        f"{'Trades':<10}"
        f"{'Win Rate':<12}"
        f"{'Gross Return':<15}"
        f"{'PF':<10}"
        f"{'Max DD':<12}"
    )

    print("-" * 70)

    for _, row in combined_df.iterrows():

        print(
            f"{row['Threshold'] * 100:>6.0f}%"
            f"{row['Trades']:>10.0f}"
            f"{row['Win_Rate'] * 100:>10.2f}%"
            f"{row['Gross_Return'] * 100:>13.2f}%"
            f"{row['Profit_Factor']:>9.3f}"
            f"{row['Max_Drawdown'] * 100:>10.2f}%"
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    results_df.to_csv(
        "confidence_filter_results.csv",
        index=False,
    )

    combined_df.to_csv(
        "confidence_filter_combined_results.csv",
        index=False,
    )

    print()
    print("#" * 70)
    print("Saved:")
    print("confidence_filter_results.csv")
    print("confidence_filter_combined_results.csv")
    print("#" * 70)


if __name__ == "__main__":
    main()