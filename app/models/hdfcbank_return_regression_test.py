from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.indicators import add_technical_indicators


# ============================================================
# CONFIG
# ============================================================

SYMBOL = "HDFCBANK.NS"

HORIZONS = [1, 2, 3]

DEVELOPMENT_PERCENT = 0.70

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
# DOWNLOAD
# ============================================================

def download_data():

    print()
    print("=" * 80)
    print("DOWNLOADING HDFCBANK")
    print("=" * 80)

    data = yf.download(
        SYMBOL,
        period="5y",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:

        raise RuntimeError(
            "No HDFCBANK data returned."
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
        f"Raw rows: {len(data)}"
    )

    return data


# ============================================================
# CREATE FUTURE RETURN
# ============================================================

def create_target(
    data,
    horizon,
):

    data = data.copy()

    # Future close relative to today's close.
    data["Future_Return"] = (
        data["Close"].shift(-horizon)
        / data["Close"]
        - 1
    ) * 100

    return data


# ============================================================
# STATISTICS
# ============================================================

def direction_accuracy(
    actual,
    predicted,
):

    actual_direction = (
        actual > 0
    )

    predicted_direction = (
        predicted > 0
    )

    return (
        actual_direction
        == predicted_direction
    ).mean() * 100


# ============================================================
# SIMPLE TRADING TEST
# ============================================================

def trading_test(
    actual,
    predicted,
):

    """
    Simple research rule:

        predicted >= +0.50%
            BUY

        predicted <= -0.50%
            SELL

        otherwise
            NO TRADE

    The trade return is the actual future
    return over the selected horizon.

    This is deliberately simple. It is NOT
    an optimized strategy.
    """

    trades = []

    for prediction, actual_return in zip(
        predicted,
        actual,
    ):

        if prediction >= 0.50:

            trades.append(
                actual_return
            )

        elif prediction <= -0.50:

            trades.append(
                -actual_return
            )

    if not trades:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "pnl": 0.0,
            "pf": 0.0,
            "dd": 0.0,
        }

    series = pd.Series(
        trades,
        dtype=float,
    )

    wins = series[
        series > 0
    ]

    losses = series[
        series < 0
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

        pf = float("inf")

    equity = series.cumsum()

    peak = equity.cummax()

    drawdown = (
        equity - peak
    )

    return {
        "trades": len(series),
        "win_rate": (
            len(wins)
            / len(series)
            * 100
        ),
        "pnl": series.sum(),
        "pf": pf,
        "dd": drawdown.min(),
    }


# ============================================================
# MAIN HORIZON TEST
# ============================================================

def run_horizon(
    base_data,
    horizon,
):

    data = add_technical_indicators(
        base_data.copy()
    )

    data = create_target(
        data,
        horizon,
    )

    data = data.dropna(
        subset=FEATURE_COLUMNS
        + ["Future_Return"]
    )

    X = data[
        FEATURE_COLUMNS
    ]

    y = data[
        "Future_Return"
    ]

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

    X_test = X.iloc[
        development_end:
    ]

    y_test = y.iloc[
        development_end:
    ]

    print()
    print("-" * 80)
    print(
        f"HORIZON: {horizon} DAY(S)"
    )
    print("-" * 80)

    print(
        f"Usable rows       : {len(data)}"
    )

    print(
        f"Development rows  : "
        f"{len(X_development)}"
    )

    print(
        f"Final test rows   : "
        f"{len(X_test)}"
    )

    # ========================================================
    # MODEL 1 - RANDOM FOREST
    # ========================================================

    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=2,
    )

    rf.fit(
        X_development,
        y_development,
    )

    rf_prediction = rf.predict(
        X_test
    )

    # ========================================================
    # MODEL 2 - LINEAR BASELINE
    # ========================================================

    linear = LinearRegression()

    linear.fit(
        X_development,
        y_development,
    )

    linear_prediction = linear.predict(
        X_test
    )

    # ========================================================
    # RANDOM FOREST METRICS
    # ========================================================

    rf_mae = mean_absolute_error(
        y_test,
        rf_prediction,
    )

    rf_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            rf_prediction,
        )
    )

    rf_direction = direction_accuracy(
        y_test.to_numpy(),
        rf_prediction,
    )

    rf_trading = trading_test(
        y_test.to_numpy(),
        rf_prediction,
    )

    # ========================================================
    # LINEAR METRICS
    # ========================================================

    linear_mae = mean_absolute_error(
        y_test,
        linear_prediction,
    )

    linear_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            linear_prediction,
        )
    )

    linear_direction = direction_accuracy(
        y_test.to_numpy(),
        linear_prediction,
    )

    linear_trading = trading_test(
        y_test.to_numpy(),
        linear_prediction,
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    print()
    print("RANDOM FOREST")

    print(
        f"MAE             : "
        f"{rf_mae:.4f}%"
    )

    print(
        f"RMSE            : "
        f"{rf_rmse:.4f}%"
    )

    print(
        f"Direction       : "
        f"{rf_direction:.2f}%"
    )

    print(
        f"Trades          : "
        f"{rf_trading['trades']}"
    )

    print(
        f"Trading win rate: "
        f"{rf_trading['win_rate']:.2f}%"
    )

    print(
        f"Trading P&L     : "
        f"{rf_trading['pnl']:+.2f}%"
    )

    print(
        f"Trading PF      : "
        f"{rf_trading['pf']:.3f}"
    )

    print(
        f"Trading DD      : "
        f"{rf_trading['dd']:+.2f}%"
    )

    print()
    print("LINEAR REGRESSION BASELINE")

    print(
        f"MAE             : "
        f"{linear_mae:.4f}%"
    )

    print(
        f"RMSE            : "
        f"{linear_rmse:.4f}%"
    )

    print(
        f"Direction       : "
        f"{linear_direction:.2f}%"
    )

    print(
        f"Trades          : "
        f"{linear_trading['trades']}"
    )

    print(
        f"Trading win rate: "
        f"{linear_trading['win_rate']:.2f}%"
    )

    print(
        f"Trading P&L     : "
        f"{linear_trading['pnl']:+.2f}%"
    )

    print(
        f"Trading PF      : "
        f"{linear_trading['pf']:.3f}"
    )

    print(
        f"Trading DD      : "
        f"{linear_trading['dd']:+.2f}%"
    )

    return {
        "horizon": horizon,

        "rf_mae": rf_mae,
        "rf_rmse": rf_rmse,
        "rf_direction": rf_direction,
        "rf_trades": rf_trading["trades"],
        "rf_win_rate": rf_trading["win_rate"],
        "rf_pnl": rf_trading["pnl"],
        "rf_pf": rf_trading["pf"],
        "rf_dd": rf_trading["dd"],

        "linear_mae": linear_mae,
        "linear_rmse": linear_rmse,
        "linear_direction": linear_direction,
        "linear_trades": linear_trading["trades"],
        "linear_win_rate": linear_trading["win_rate"],
        "linear_pnl": linear_trading["pnl"],
        "linear_pf": linear_trading["pf"],
        "linear_dd": linear_trading["dd"],
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 80)
    print("HDFCBANK DAILY RETURN REGRESSION TEST")
    print("=" * 80)

    print()
    print(
        "The model predicts future percentage return."
    )

    print(
        "No options data is used."
    )

    base_data = download_data()

    results = []

    for horizon in HORIZONS:

        result = run_horizon(
            base_data,
            horizon,
        )

        results.append(
            result
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    results_df = pd.DataFrame(
        results
    )

    print()
    print("=" * 100)
    print("REGRESSION SUMMARY")
    print("=" * 100)

    print()

    print(
        "RANDOM FOREST"
    )

    print(
        results_df[
            [
                "horizon",
                "rf_mae",
                "rf_rmse",
                "rf_direction",
                "rf_trades",
                "rf_win_rate",
                "rf_pnl",
                "rf_pf",
                "rf_dd",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "LINEAR REGRESSION BASELINE"
    )

    print(
        results_df[
            [
                "horizon",
                "linear_mae",
                "linear_rmse",
                "linear_direction",
                "linear_trades",
                "linear_win_rate",
                "linear_pnl",
                "linear_pf",
                "linear_dd",
            ]
        ].to_string(
            index=False
        )
    )

    # ========================================================
    # SAVE
    # ========================================================

    output_file = (
        PROJECT_ROOT
        / "data"
        / "options"
        / "historical"
        / "hdfcbank_return_regression_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    print()
    print(
        "Results saved to:"
    )

    print(output_file)

    print()
    print("=" * 80)
    print(
        "IMPORTANT: Research experiment only."
    )
    print(
        "A positive result does not guarantee future profitability."
    )
    print("=" * 80)


if __name__ == "__main__":

    main()