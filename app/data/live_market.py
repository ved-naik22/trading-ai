import os

from dotenv import load_dotenv
from growwapi import GrowwAPI


load_dotenv()

ACCESS_TOKEN = os.getenv("GROWW_ACCESS_TOKEN")

if not ACCESS_TOKEN:
    raise RuntimeError(
        "GROWW_ACCESS_TOKEN was not found in the .env file."
    )


def get_live_quote(trading_symbol: str):
    """
    Fetch a read-only live quote from Groww.

    This function does NOT place, modify, or cancel orders.
    """

    groww = GrowwAPI(ACCESS_TOKEN)

    response = groww.get_quote(
        exchange=groww.EXCHANGE_NSE,
        segment=groww.SEGMENT_CASH,
        trading_symbol=trading_symbol,
    )

    return response


if __name__ == "__main__":
    symbol = "HDFCBANK"

    print("=" * 50)
    print("TRADING AI - LIVE MARKET TEST")
    print("=" * 50)
    print(f"Instrument: NSE {symbol}")
    print("Mode: READ ONLY")
    print()

    quote = get_live_quote(symbol)

    print("Live quote response:")
    print(quote)