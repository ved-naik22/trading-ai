from abc import ABC, abstractmethod

import pandas as pd


class LiveDataProvider(ABC):
    """
    Common interface for market-data providers.

    This layer only retrieves market data.
    It does NOT place trades.
    """

    @abstractmethod
    def get_latest_quote(self, symbol: str) -> dict:
        raise NotImplementedError

    @abstractmethod
    def get_candles(
        self,
        symbol: str,
        interval: str = "5m",
        limit: int = 200,
        period: str = "5d",
    ) -> pd.DataFrame:
        raise NotImplementedError


class HistoricalDataProvider(LiveDataProvider):
    """
    Development provider using yfinance historical data.

    This is NOT a real-time market-data provider.
    """

    def get_latest_quote(self, symbol: str) -> dict:
        from app.data.market_data import get_historical_data

        data = get_historical_data(
            symbol=symbol,
            period="5d",
            interval="1d",
        )

        if data.empty:
            raise ValueError(
                f"No market data found for {symbol}."
            )

        latest = data.iloc[-1]

        return {
            "symbol": symbol,
            "timestamp": data.index[-1],
            "open": float(latest["Open"]),
            "high": float(latest["High"]),
            "low": float(latest["Low"]),
            "close": float(latest["Close"]),
            "volume": float(latest["Volume"]),
        }

    def get_candles(
        self,
        symbol: str,
        interval: str = "5m",
        limit: int = 200,
        period: str = "5d",
    ) -> pd.DataFrame:

        from app.data.market_data import get_historical_data

        data = get_historical_data(
            symbol=symbol,
            period=period,
            interval=interval,
        )

        if data.empty:
            raise ValueError(
                f"No candle data found for {symbol}."
            )

        return data.tail(limit).copy()


if __name__ == "__main__":
    provider = HistoricalDataProvider()

    symbol = "HDFCBANK.NS"

    print("=" * 60)
    print("TRADING AI - DATA PROVIDER TEST")
    print("=" * 60)
    print(f"Symbol: {symbol}")
    print("Provider: HistoricalDataProvider")
    print("Purpose: Development test only")
    print()

    candles = provider.get_candles(
        symbol=symbol,
        interval="5m",
        limit=10,
        period="5d",
    )

    print("Latest candles:")
    print(candles)

    print()
    print("Columns:")
    print(list(candles.columns))

    print()
    print(f"Number of candles: {len(candles)}")