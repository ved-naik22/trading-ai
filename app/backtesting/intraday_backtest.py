import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from app.data.live_data import HistoricalDataProvider
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import (
    INTRADAY_FEATURE_COLUMNS,
    create_intraday_model_dataset,
)


SYMBOL = "HDFCBANK.NS"

THRESHOLD = 0.0005

TRANSACTION_COST = 0.0005
SLIPPAGE = 0.0005


def load_data():

    provider = HistoricalDataProvider()

    candles = provider.get_candles(
        symbol=SYMBOL,
        interval="5m",
        limit=5000,
        period="1mo",
    )

    technical_data = add_technical_indicators(
        candles
    )

    dataset = create_intraday_model_dataset(
        technical_data,
        threshold=THRESHOLD,
    )

    return technical_data, dataset


def chronological_split(dataset):

    total_rows = len(dataset)

    train_end = int(total_rows * 0.70)
    validation_end = int(total_rows * 0.85)

    train = dataset.iloc[
        :train_end
    ].copy()

    validation = dataset.iloc[
        train_end:validation_end
    ].copy()

    test = dataset.iloc[
        validation_end:
    ].copy()

    return train, validation, test


def create_model():

    return RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def calculate_trade_return(
    signal,
    entry_price,
    exit_price,
):

    if signal == 1:

        raw_return = (
            exit_price / entry_price
        ) - 1

    elif signal == -1:

        raw_return = (
            entry_price / exit_price
        ) - 1

    else:

        return 0.0

    total_cost = (
        TRANSACTION_COST
        + SLIPPAGE
    )

    net_return = (
        raw_return
        - total_cost
    )

    return net_return


def max_drawdown(equity_curve):

    running_max = equity_curve.cummax()

    drawdown = (
        equity_curve / running_max
    ) - 1

    return drawdown.min()


def main():

    print("=" * 60)
    print("TRADING AI - INTRADAY RANDOM FOREST BACKTEST")
    print("=" * 60)

    print(f"Symbol: {SYMBOL}")
    print("Interval: 5 minutes")
    print(
        f"Target threshold: "
        f"{THRESHOLD:.2%}"
    )

    print(
        f"Transaction cost: "
        f"{TRANSACTION_COST:.2%}"
    )

    print(
        f"Slippage: "
        f"{SLIPPAGE:.2%}"
    )

    print()

    # ---------------------------------------------------------
    # LOAD DATA
    # ---------------------------------------------------------

    technical_data, dataset = load_data()

    train, validation, test = chronological_split(
        dataset
    )

    print("DATASET")
    print("-" * 60)

    print(
        f"Training   : {len(train)} rows"
    )

    print(
        f"Validation : {len(validation)} rows"
    )

    print(
        f"Test       : {len(test)} rows"
    )

    print()

    # ---------------------------------------------------------
    # TRAIN MODEL
    # ---------------------------------------------------------

    X_train = train[
        INTRADAY_FEATURE_COLUMNS
    ]

    y_train = train[
        "Target"
    ].astype(int)

    model = create_model()

    print("Training model...")

    model.fit(
        X_train,
        y_train,
    )

    print("Training complete.")
    print()

    # ---------------------------------------------------------
    # TEST DATA
    # ---------------------------------------------------------

    X_test = test[
        INTRADAY_FEATURE_COLUMNS
    ]

    signals = model.predict(
        X_test
    )

    # ---------------------------------------------------------
    # MATCH TEST TIMESTAMPS
    # ---------------------------------------------------------

    test_timestamps = test.index

    market_test = technical_data.loc[
        technical_data.index.intersection(
            test_timestamps
        )
    ].copy()

    market_test = market_test.loc[
        test_timestamps
    ]

    # ---------------------------------------------------------
    # BUILD TRADES
    # ---------------------------------------------------------

    trades = []

    for i in range(
        len(market_test) - 1
    ):

        signal = int(
            signals[i]
        )

        # NO TRADE
        if signal == 0:
            continue

        entry_time = market_test.index[i]

        exit_time = market_test.index[i + 1]

        entry_price = float(
            market_test.iloc[i]["Close"]
        )

        exit_price = float(
            market_test.iloc[i + 1]["Close"]
        )

        net_return = calculate_trade_return(
            signal,
            entry_price,
            exit_price,
        )

        if signal == 1:
            direction = "BUY"
        else:
            direction = "SELL"

        trades.append(
            {
                "Entry Time": entry_time,
                "Exit Time": exit_time,
                "Direction": direction,
                "Entry Price": entry_price,
                "Exit Price": exit_price,
                "Return": net_return,
            }
        )

    trades_df = pd.DataFrame(
        trades
    )

    # ---------------------------------------------------------
    # NO TRADES
    # ---------------------------------------------------------

    if trades_df.empty:

        print(
            "No BUY or SELL trades "
            "were generated."
        )

        return

    # ---------------------------------------------------------
    # EQUITY CURVE
    # ---------------------------------------------------------

    trades_df[
        "Equity"
    ] = (
        1
        + trades_df["Return"]
    ).cumprod()

    total_return = (
        trades_df["Equity"].iloc[-1]
        - 1
    )

    drawdown = max_drawdown(
        trades_df["Equity"]
    )

    # ---------------------------------------------------------
    # WIN / LOSS
    # ---------------------------------------------------------

    winning_trades = trades_df[
        trades_df["Return"] > 0
    ]

    losing_trades = trades_df[
        trades_df["Return"] < 0
    ]

    win_count = len(
        winning_trades
    )

    loss_count = len(
        losing_trades
    )

    total_trades = len(
        trades_df
    )

    win_rate = (
        win_count
        / total_trades
        if total_trades > 0
        else 0
    )

    gross_profit = (
        winning_trades["Return"].sum()
    )

    gross_loss = abs(
        losing_trades["Return"].sum()
    )

    if gross_loss > 0:

        profit_factor = (
            gross_profit
            / gross_loss
        )

    else:

        profit_factor = float(
            "inf"
        )

    # ---------------------------------------------------------
    # BUY / SELL STATISTICS
    # ---------------------------------------------------------

    buy_trades = trades_df[
        trades_df["Direction"]
        == "BUY"
    ]

    sell_trades = trades_df[
        trades_df["Direction"]
        == "SELL"
    ]

    buy_return = (
        (
            1
            + buy_trades["Return"]
        ).prod()
        - 1
        if not buy_trades.empty
        else 0
    )

    sell_return = (
        (
            1
            + sell_trades["Return"]
        ).prod()
        - 1
        if not sell_trades.empty
        else 0
    )

    # ---------------------------------------------------------
    # RESULTS
    # ---------------------------------------------------------

    print("=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)

    print(
        f"Total trades      : "
        f"{total_trades}"
    )

    print(
        f"Winning trades    : "
        f"{win_count}"
    )

    print(
        f"Losing trades     : "
        f"{loss_count}"
    )

    print(
        f"Win rate          : "
        f"{win_rate:.2%}"
    )

    print(
        f"Total net return  : "
        f"{total_return:.2%}"
    )

    print(
        f"Maximum drawdown  : "
        f"{drawdown:.2%}"
    )

    print(
        f"Profit factor     : "
        f"{profit_factor:.3f}"
    )

    print()

    print("DIRECTION RESULTS")
    print("-" * 60)

    print(
        f"BUY trades        : "
        f"{len(buy_trades)}"
    )

    print(
        f"BUY return        : "
        f"{buy_return:.2%}"
    )

    print(
        f"SELL trades       : "
        f"{len(sell_trades)}"
    )

    print(
        f"SELL return       : "
        f"{sell_return:.2%}"
    )

    print()

    print("SIGNAL DISTRIBUTION")
    print("-" * 60)

    print(
        f"BUY       : "
        f"{sum(signals == 1)}"
    )

    print(
        f"NO TRADE  : "
        f"{sum(signals == 0)}"
    )

    print(
        f"SELL      : "
        f"{sum(signals == -1)}"
    )

    # ---------------------------------------------------------
    # SAMPLE TRADES
    # ---------------------------------------------------------

    print()

    print("FIRST 10 TRADES")
    print("-" * 60)

    display_columns = [
        "Entry Time",
        "Exit Time",
        "Direction",
        "Entry Price",
        "Exit Price",
        "Return",
    ]

    print(
        trades_df[
            display_columns
        ].head(10).to_string(
            index=False
        )
    )

    print()

    print("=" * 60)
    print("INTRADAY BACKTEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()