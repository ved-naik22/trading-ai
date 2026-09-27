import yfinance as yf


def test_period(period):
    symbol = "HDFCBANK.NS"

    print(f"\nPeriod: {period}")

    try:
        data = yf.download(
            symbol,
            period=period,
            interval="5m",
            auto_adjust=False,
            progress=False,
        )

        if data.empty:
            print("Rows: 0")
            return

        if isinstance(data.columns, __import__("pandas").MultiIndex):
            data.columns = data.columns.get_level_values(0)

        print(f"Rows: {len(data)}")
        print(f"Start: {data.index[0]}")
        print(f"End:   {data.index[-1]}")

    except Exception as error:
        print(f"ERROR: {error}")


def main():
    print("=" * 60)
    print("TRADING AI - 5-MINUTE HISTORY TEST")
    print("=" * 60)

    periods = [
        "1d",
        "5d",
        "7d",
        "10d",
        "1mo",
        "3mo",
    ]

    for period in periods:
        test_period(period)

    print()
    print("=" * 60)
    print("HISTORY TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()