import yfinance as yf
import pandas as pd


def get_historical_data(
    symbol: str,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download historical OHLCV market data for a stock.

    Example:
        get_historical_data("HDFCBANK.NS", "1y", "1d")
    """

    data = yf.download(
        tickers=symbol,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No market data found for symbol: {symbol}")

    # yfinance can return MultiIndex columns.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns from market data: {missing_columns}"
        )

    data = data[required_columns].copy()

    data.dropna(inplace=True)

    return data


if __name__ == "__main__":
    symbol = "HDFCBANK.NS"

    df = get_historical_data(
        symbol=symbol,
        period="1y",
        interval="1d",
    )

    print("\nDownloaded market data:")
    print(df.head())

    print("\nLast 5 rows:")
    print(df.tail())

    print("\nDataset information:")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")