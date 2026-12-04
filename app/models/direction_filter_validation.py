from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from app.models.trade_design_cost_test import (
    STOCKS,
    TRADE_DESIGNS,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    RANDOM_STATE,
    download_data,
    prepare_dataset,
)
from app.models.intraday_features import (
    INTRADAY_FEATURE_COLUMNS,
)

warnings.filterwarnings("ignore")


# ============================================================
# DESIGNS
# ============================================================

DESIGNS = {
    "B_30m_030": TRADE_DESIGNS["B_30m_030"],
    "C_60m_030": TRADE_DESIGNS["C_60m_030"],
}


# ============================================================
# FILTER CANDIDATES
# ============================================================

FILTERS = {
    "ALL_50": {
        "direction": "ALL",
        "confidence": 0.50,
    },
    "SELL_50": {
        "direction": "SELL",
        "confidence": 0.50,
    },
    "SELL_55": {
        "direction": "SELL",
        "confidence": 0.55,
    },
    "SELL_60": {
        "direction": "SELL",
        "confidence": 0.60,
    },
    "BUY_50": {
        "direction": "BUY",
        "confidence": 0.50,
    },
    "BUY_55": {
        "direction": "BUY",
        "confidence": 0.55,
    },
}


# Minimum combined validation trades.
MIN_VALIDATION_TRADES = 20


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
# GENERATE RAW SIGNALS
# ============================================================

def generate_signals(
    data: pd.DataFrame,
    model: RandomForestClassifier,
    features: list[str],
    horizon: int,
    target_pct: float,
    stop_pct: float,
) -> list[dict]:

    X = data[features]

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    opens = data["Open"].to_numpy()
    highs = data["High"].to_numpy()
    lows = data["Low"].to_numpy()
    closes = data["Close"].to_numpy()

    trades = []

    for i in range(
        len(data) - horizon - 1
    ):

        prediction = predictions[i]

        confidence = float(
            np.max(probabilities[i])
        )

        if prediction == "NO TRADE":
            continue

        entry_index = i + 1

        entry = opens[entry_index]

        if (
            not np.isfinite(entry)
            or entry <= 0
        ):
            continue

        if prediction == "BUY":

            target_price = (
                entry * (1 + target_pct)
            )

            stop_price = (
                entry * (1 - stop_pct)
            )

        else:

            target_price = (
                entry * (1 - target_pct)
            )

            stop_price = (
                entry * (1 + stop_pct)
            )

        result = None
        exit_reason = "TIME_EXIT"

        for j in range(
            entry_index,
            min(
                entry_index + horizon,
                len(data),
            ),
        ):

            high = highs[j]
            low = lows[j]

            if prediction == "BUY":

                target_hit = (
                    high >= target_price
                )

                stop_hit = (
                    low <= stop_price
                )

                if (
                    target_hit
                    and stop_hit
                ):
                    result = -stop_pct
                    exit_reason = (
                        "STOP_AMBIGUOUS"
                    )
                    break

                if target_hit:
                    result = target_pct
                    exit_reason = "TARGET"
                    break

                if stop_hit:
                    result = -stop_pct
                    exit_reason = "STOP"
                    break

            else:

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
                    result = -stop_pct
                    exit_reason = (
                        "STOP_AMBIGUOUS"
                    )
                    break

                if target_hit:
                    result = target_pct
                    exit_reason = "TARGET"
                    break

                if stop_hit:
                    result = -stop_pct
                    exit_reason = "STOP"
                    break

        # ----------------------------------------------------
        # TIME EXIT
        # ----------------------------------------------------

        if result is None:

            final_index = min(
                entry_index + horizon - 1,
                len(data) - 1,
            )

            final_price = closes[
                final_index
            ]

            if prediction == "BUY":

                result = (
                    final_price / entry
                ) - 1

            else:

                result = (
                    entry / final_price
                ) - 1

        trades.append(
            {
                "timestamp": data.index[i],
                "direction": prediction,
                "confidence": confidence,
                "gross_return": result,
                "exit_reason": exit_reason,
            }
        )

    return trades


# ============================================================
# APPLY FILTER
# ============================================================

def apply_filter(
    trades: list[dict],
    direction: str,
    confidence: float,
) -> list[dict]:

    filtered = []

    for trade in trades:

        if trade["confidence"] < confidence:
            continue

        if (
            direction != "ALL"
            and trade["direction"] != direction
        ):
            continue

        filtered.append(trade)

    return filtered


# ============================================================
# STATS
# ============================================================

def stats(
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
        "win_rate": (
            (returns > 0).mean()
        ),
        "return": returns.sum(),
        "profit_factor": pf,
        "max_drawdown": drawdown.min(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("#" * 80)
    print(
        "VALIDATION-SELECTED DIRECTION FILTER"
    )
    print("#" * 80)

    validation_results = []
    test_data_store = {}

    # ========================================================
    # BUILD VALIDATION + TEST DATA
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

        except Exception as exc:

            print(
                f"Download error: {exc}"
            )
            continue

        for design_name, config in DESIGNS.items():

            horizon = config["horizon"]
            target_pct = config["target"]
            stop_pct = config["stop"]

            print(
                f"\n{design_name}"
            )

            try:

                data = prepare_dataset(
                    raw_data,
                    horizon,
                    target_pct,
                    stop_pct,
                )

                n = len(data)

                train_end = int(
                    n * TRAIN_RATIO
                )

                validation_end = int(
                    n
                    * (
                        TRAIN_RATIO
                        + VALIDATION_RATIO
                    )
                )

                features = [
                    feature
                    for feature
                    in INTRADAY_FEATURE_COLUMNS
                    if feature in data.columns
                ]

                train_data = data.iloc[
                    :train_end
                ]

                validation_data = data.iloc[
                    train_end:validation_end
                ]

                test_data = data.iloc[
                    validation_end:
                ]

                model = train_model(
                    train_data[features],
                    train_data["Target"],
                )

                validation_trades = generate_signals(
                    validation_data,
                    model,
                    features,
                    horizon,
                    target_pct,
                    stop_pct,
                )

                test_trades = generate_signals(
                    test_data,
                    model,
                    features,
                    horizon,
                    target_pct,
                    stop_pct,
                )

                test_data_store[
                    design_name
                ] = test_trades

                print(
                    f"Train={len(train_data)} "
                    f"Validation={len(validation_data)} "
                    f"Test={len(test_data)}"
                )

                # ------------------------------------------------
                # Evaluate filters on validation ONLY
                # ------------------------------------------------

                for filter_name, rule in FILTERS.items():

                    filtered = apply_filter(
                        validation_trades,
                        rule["direction"],
                        rule["confidence"],
                    )

                    s = stats(
                        filtered
                    )

                    validation_results.append(
                        {
                            "design": design_name,
                            "filter": filter_name,
                            "trades": s["trades"],
                            "win_rate": s["win_rate"],
                            "return": s["return"],
                            "profit_factor": s[
                                "profit_factor"
                            ],
                            "max_drawdown": s[
                                "max_drawdown"
                            ],
                        }
                    )

            except Exception as exc:

                print(
                    f"Error: {exc}"
                )

    # ========================================================
    # COMBINED VALIDATION
    # ========================================================

    validation_df = pd.DataFrame(
        validation_results
    )

    print()
    print("#" * 80)
    print("COMBINED VALIDATION RESULTS")
    print("#" * 80)

    selected_filters = {}

    for design_name in DESIGNS:

        subset = validation_df[
            validation_df["design"]
            == design_name
        ].copy()

        grouped = (
            subset
            .groupby("filter")
            .agg(
                trades=("trades", "sum"),
                return_=("return", "sum"),
            )
            .reset_index()
        )

        # Calculate combined PF correctly from
        # individual trade data later. For selection,
        # use gross validation return with minimum
        # trade requirement.

        eligible = grouped[
            grouped["trades"]
            >= MIN_VALIDATION_TRADES
        ].copy()

        eligible = eligible.sort_values(
            "return_",
            ascending=False,
        )

        print()
        print(
            f"--- {design_name} ---"
        )

        print(
            f"{'Filter':<12}"
            f"{'Trades':<10}"
            f"{'Return':<12}"
        )

        print("-" * 40)

        for _, row in grouped.iterrows():

            print(
                f"{row['filter']:<12}"
                f"{int(row['trades']):<10}"
                f"{row['return_'] * 100:>8.2f}%"
            )

        if eligible.empty:

            print(
                "No filter met minimum trade requirement."
            )

            continue

        selected = eligible.iloc[0]

        selected_filters[
            design_name
        ] = selected["filter"]

        print()
        print(
            f"SELECTED: {selected['filter']}"
        )
        print(
            f"Validation trades: "
            f"{int(selected['trades'])}"
        )
        print(
            f"Validation return: "
            f"{selected['return_'] * 100:.2f}%"
        )

    # ========================================================
    # TEST EVALUATION
    # ========================================================

    print()
    print("#" * 80)
    print(
        "LOCKED TEST RESULTS"
    )
    print("#" * 80)

    print()
    print(
        "Filters were selected using validation only."
    )

    print()

    for design_name in DESIGNS:

        filter_name = selected_filters[
            design_name
        ]

        rule = FILTERS[
            filter_name
        ]

        # Need to rebuild combined test trades
        # from stored per-stock data.
        #
        # test_data_store currently contains the
        # combined trades generated per stock only
        # because each stock overwrites the same
        # design key. Therefore this section is
        # intentionally handled below through a
        # second collection approach.

    # ========================================================
    # RE-RUN TESTS FOR EXACT COMBINED TEST RESULT
    # ========================================================

    final_test_results = []

    for stock, symbol in STOCKS.items():

        try:

            raw_data = download_data(
                symbol
            )

        except Exception:
            continue

        for design_name, config in DESIGNS.items():

            horizon = config["horizon"]
            target_pct = config["target"]
            stop_pct = config["stop"]

            data = prepare_dataset(
                raw_data,
                horizon,
                target_pct,
                stop_pct,
            )

            n = len(data)

            train_end = int(
                n * TRAIN_RATIO
            )

            validation_end = int(
                n
                * (
                    TRAIN_RATIO
                    + VALIDATION_RATIO
                )
            )

            features = [
                feature
                for feature
                in INTRADAY_FEATURE_COLUMNS
                if feature in data.columns
            ]

            train_data = data.iloc[
                :train_end
            ]

            test_data = data.iloc[
                validation_end:
            ]

            model = train_model(
                train_data[features],
                train_data["Target"],
            )

            trades = generate_signals(
                test_data,
                model,
                features,
                horizon,
                target_pct,
                stop_pct,
            )

            filter_name = selected_filters[
                design_name
            ]

            rule = FILTERS[
                filter_name
            ]

            filtered = apply_filter(
                trades,
                rule["direction"],
                rule["confidence"],
            )

            for trade in filtered:

                trade["stock"] = stock
                trade["design"] = design_name
                trade["filter"] = filter_name

                final_test_results.append(
                    trade
                )

    # ========================================================
    # TEST SUMMARY
    # ========================================================

    print()
    print(
        f"{'Design':<16}"
        f"{'Filter':<12}"
        f"{'Trades':<10}"
        f"{'Win Rate':<12}"
        f"{'Return':<12}"
        f"{'PF':<10}"
        f"{'Max DD':<12}"
    )

    print("-" * 82)

    for design_name in DESIGNS:

        trades = [
            trade
            for trade in final_test_results
            if trade["design"]
            == design_name
        ]

        s = stats(
            trades
        )

        print(
            f"{design_name:<16}"
            f"{selected_filters[design_name]:<12}"
            f"{s['trades']:<10}"
            f"{s['win_rate'] * 100:>8.2f}%"
            f"{s['return'] * 100:>9.2f}%"
            f"{s['profit_factor']:>10.3f}"
            f"{s['max_drawdown'] * 100:>10.2f}%"
        )

    # ========================================================
    # SAVE
    # ========================================================

    validation_df.to_csv(
        "direction_filter_validation.csv",
        index=False,
    )

    pd.DataFrame(
        final_test_results
    ).to_csv(
        "direction_filter_test.csv",
        index=False,
    )

    print()
    print("#" * 80)
    print("Saved:")
    print("direction_filter_validation.csv")
    print("direction_filter_test.csv")
    print("#" * 80)


if __name__ == "__main__":
    main()
    