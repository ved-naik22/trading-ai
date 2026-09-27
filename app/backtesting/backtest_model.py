import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier


FEATURE_COLUMNS = [
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "ATR_14",
    "ATR_Percent",
    "BB_Width",
    "BB_Position",
    "ROC_10",
    "Return_1D",
    "Return_5D",
    "Return_20D",
    "Volatility_20D",
    "Volume_Ratio",
    "Price_vs_SMA20",
    "Price_vs_SMA50",
    "Price_vs_SMA200",
    "Price_vs_EMA20",
    "EMA9_vs_EMA20",
    "EMA20_vs_EMA50",
    "SMA50_vs_SMA200",
]


TRANSACTION_COST = 0.0005
SLIPPAGE = 0.0005


def prepare_market_data():

    from app.data.market_data import get_historical_data
    from app.analysis.indicators import add_technical_indicators

    data = get_historical_data(
        symbol="HDFCBANK.NS",
        period="5y",
        interval="1d",
    )

    return add_technical_indicators(data)


def chronological_split(data):

    total_rows = len(data)

    train_end = int(total_rows * 0.70)
    validation_end = int(total_rows * 0.85)

    train = data.iloc[:train_end].copy()

    validation = data.iloc[
        train_end:validation_end
    ].copy()

    test = data.iloc[
        validation_end:
    ].copy()

    # Remove final row from train/validation
    # because their next-day return crosses
    # into the following dataset.
    train = train.iloc[:-1].copy()
    validation = validation.iloc[:-1].copy()

    return train, validation, test


def calculate_threshold(training_data):

    next_close = training_data["Close"].shift(-1)

    next_return = (
        next_close /
        training_data["Close"]
    ) - 1

    return float(
        next_return.dropna().abs().quantile(0.75)
    )


def create_target(data, threshold):

    next_close = data["Close"].shift(-1)

    next_return = (
        next_close /
        data["Close"]
    ) - 1

    target = pd.Series(
        0,
        index=data.index,
        dtype="Int64",
    )

    target[next_return > threshold] = 1
    target[next_return < -threshold] = -1

    target[next_return.isna()] = pd.NA

    return target


def calculate_metrics(returns):

    returns = returns.dropna()

    equity = (1 + returns).cumprod()

    total_return = equity.iloc[-1] - 1

    running_max = equity.cummax()

    drawdown = (
        equity / running_max
    ) - 1

    max_drawdown = drawdown.min()

    winning_days = (
        returns > 0
    ).sum()

    losing_days = (
        returns < 0
    ).sum()

    active_days = (
        returns != 0
    ).sum()

    win_rate = (
        winning_days / active_days
        if active_days > 0
        else 0
    )

    gross_profit = returns[
        returns > 0
    ].sum()

    gross_loss = abs(
        returns[
            returns < 0
        ].sum()
    )

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf
    )

    average_return = returns.mean()

    return {
        "total_return": total_return,
        "max_drawdown": max_drawdown,
        "winning_days": int(winning_days),
        "losing_days": int(losing_days),
        "active_days": int(active_days),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "average_return": average_return,
    }


def main():

    print(
        "Preparing market data..."
    )

    data = prepare_market_data()

    print(
        f"Total market rows: {len(data)}"
    )

    train, validation, test = (
        chronological_split(data)
    )

    print(
        f"Training rows:   {len(train)}"
    )

    print(
        f"Validation rows: {len(validation)}"
    )

    print(
        f"Test rows:       {len(test)}"
    )

    threshold = calculate_threshold(
        train
    )

    print(
        f"\nTraining threshold: "
        f"{threshold * 100:.3f}%"
    )

    train_target = create_target(
        train,
        threshold,
    )

    train_dataset = train[
        FEATURE_COLUMNS
    ].copy()

    train_dataset["Target"] = train_target

    train_dataset = (
        train_dataset.dropna()
    )

    print(
        f"\nTraining model using "
        f"{len(train_dataset)} rows..."
    )

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train_dataset[
            FEATURE_COLUMNS
        ],
        train_dataset["Target"],
    )

    print(
        "Model trained."
    )

    print(
        "\nGenerating predictions "
        "for UNSEEN TEST data..."
    )

    test_features = test[
        FEATURE_COLUMNS
    ].copy()

    test_predictions = (
        model.predict(test_features)
    )

    test_returns = (
        test["Close"].shift(-1) /
        test["Close"]
    ) - 1

    results = pd.DataFrame(
        index=test.index
    )

    results["Close"] = test["Close"]

    results["Prediction"] = (
        test_predictions
    )

    results["Next_Day_Return"] = (
        test_returns
    )

    results = results.dropna(
        subset=["Next_Day_Return"]
    )

    results["Position"] = (
        results["Prediction"]
    )

    results["Gross_Strategy_Return"] = (
        results["Position"] *
        results["Next_Day_Return"]
    )

    previous_position = (
        results["Position"].shift(1)
    )

    previous_position.iloc[0] = 0

    position_change = (
        results["Position"] -
        previous_position
    ).abs()

    results["Position_Change"] = (
        position_change
    )

    results["Trading_Cost"] = (
        results["Position_Change"] *
        (
            TRANSACTION_COST +
            SLIPPAGE
        )
    )

    results["Net_Strategy_Return"] = (
        results["Gross_Strategy_Return"] -
        results["Trading_Cost"]
    )

    results["Buy_Hold_Return"] = (
        results["Next_Day_Return"]
    )

    strategy_metrics = calculate_metrics(
        results["Net_Strategy_Return"]
    )

    buy_hold_metrics = calculate_metrics(
        results["Buy_Hold_Return"]
    )

    print(
        "\n"
        + "=" * 60
    )

    print(
        "BACKTEST RESULTS"
    )

    print(
        "=" * 60
    )

    print(
        f"\nTransaction cost per position unit: "
        f"{TRANSACTION_COST * 100:.3f}%"
    )

    print(
        f"Slippage per position unit: "
        f"{SLIPPAGE * 100:.3f}%"
    )

    print(
        "\nSTRATEGY"
    )

    print(
        "-" * 40
    )

    print(
        f"Total return:       "
        f"{strategy_metrics['total_return'] * 100:.2f}%"
    )

    print(
        f"Maximum drawdown:   "
        f"{strategy_metrics['max_drawdown'] * 100:.2f}%"
    )

    print(
        f"Active days:        "
        f"{strategy_metrics['active_days']}"
    )

    print(
        f"Winning days:       "
        f"{strategy_metrics['winning_days']}"
    )

    print(
        f"Losing days:        "
        f"{strategy_metrics['losing_days']}"
    )

    print(
        f"Win rate:           "
        f"{strategy_metrics['win_rate'] * 100:.2f}%"
    )

    print(
        f"Profit factor:      "
        f"{strategy_metrics['profit_factor']:.3f}"
    )

    print(
        f"Average daily return:"
        f" {strategy_metrics['average_return'] * 100:.4f}%"
    )

    print(
        "\nBUY AND HOLD"
    )

    print(
        "-" * 40
    )

    print(
        f"Total return:       "
        f"{buy_hold_metrics['total_return'] * 100:.2f}%"
    )

    print(
        f"Maximum drawdown:   "
        f"{buy_hold_metrics['max_drawdown'] * 100:.2f}%"
    )

    print(
        f"Winning days:       "
        f"{buy_hold_metrics['winning_days']}"
    )

    print(
        f"Losing days:        "
        f"{buy_hold_metrics['losing_days']}"
    )

    print(
        f"Win rate:           "
        f"{buy_hold_metrics['win_rate'] * 100:.2f}%"
    )

    print(
        "\nSIGNAL DISTRIBUTION"
    )

    print(
        "-" * 40
    )

    print(
        "DOWN (-1):",
        int(
            (results["Position"] == -1).sum()
        )
    )

    print(
        "NO TRADE (0):",
        int(
            (results["Position"] == 0).sum()
        )
    )

    print(
        "UP (+1):",
        int(
            (results["Position"] == 1).sum()
        )
    )

    print(
        "\nLast 10 test predictions:"
    )

    print(
        results[
            [
                "Close",
                "Prediction",
                "Next_Day_Return",
                "Net_Strategy_Return",
            ]
        ].tail(10).to_string()
    )


if __name__ == "__main__":
    main()
