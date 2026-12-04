from pathlib import Path
from datetime import datetime

import pandas as pd

from app.options.option_chain_parser import load_option_chain


CSV_PATH = Path("data/options/hdfcbank_chain.csv")

UNDERLYING = "HDFCBANK"

# Current underlying price from our HDFCBANK model.
# We will make this automatic later.
UNDERLYING_PRICE = 712.10

EXPIRY = "27-Oct-2026"

AI_DIRECTION = "SELL"

# Only consider strikes within this distance from the underlying.
STRIKE_RANGE_PERCENT = 8.0


def calculate_moneyness(strike, underlying_price, option_type):
    """
    Determine whether an option is ITM, ATM or OTM.
    """

    difference_percent = (
        (strike - underlying_price)
        / underlying_price
        * 100
    )

    if abs(difference_percent) <= 1.0:
        return "ATM"

    if option_type == "PE":

        if strike > underlying_price:
            return "ITM"

        return "OTM"

    if option_type == "CE":

        if strike < underlying_price:
            return "ITM"

        return "OTM"

    return "UNKNOWN"


def calculate_spread_percentage(bid, ask, ltp):
    """
    Calculate bid/ask spread as percentage of LTP.
    """

    if (
        pd.isna(bid)
        or pd.isna(ask)
        or pd.isna(ltp)
        or ltp <= 0
    ):
        return None

    spread = ask - bid

    return (spread / ltp) * 100


def calculate_score(row, option_type):

    if option_type == "PE":

        ltp = row.get("PUTS_LTP")
        volume = row.get("PUTS_VOLUME")
        oi = row.get("PUTS_OI")
        chng_oi = row.get("PUTS_CHNG_OI")
        iv = row.get("PUTS_IV")
        bid = row.get("PUTS_BID")
        ask = row.get("PUTS_ASK")

    else:

        ltp = row.get("CALLS_LTP")
        volume = row.get("CALLS_VOLUME")
        oi = row.get("CALLS_OI")
        chng_oi = row.get("CALLS_CHNG_OI")
        iv = row.get("CALLS_IV")
        bid = row.get("CALLS_BID")
        ask = row.get("CALLS_ASK")

    if pd.isna(ltp) or ltp <= 0:
        return -999

    strike = row["STRIKE"]

    score = 0

    # ---------------------------------------------------------
    # 1. DISTANCE FROM ATM
    # ---------------------------------------------------------

    distance_percent = (
        abs(strike - UNDERLYING_PRICE)
        / UNDERLYING_PRICE
        * 100
    )

    if distance_percent <= 1:
        score += 30

    elif distance_percent <= 2:
        score += 20

    elif distance_percent <= 4:
        score += 10

    elif distance_percent <= 6:
        score += 5

    # ---------------------------------------------------------
    # 2. VOLUME
    # ---------------------------------------------------------

    if pd.notna(volume):

        if volume >= 5000:
            score += 20

        elif volume >= 2000:
            score += 15

        elif volume >= 500:
            score += 10

        elif volume > 0:
            score += 5

    # ---------------------------------------------------------
    # 3. OPEN INTEREST
    # ---------------------------------------------------------

    if pd.notna(oi):

        if oi >= 10000:
            score += 15

        elif oi >= 5000:
            score += 10

        elif oi >= 1000:
            score += 5

    # ---------------------------------------------------------
    # 4. POSITIVE OI CHANGE
    # ---------------------------------------------------------

    if pd.notna(chng_oi):

        if chng_oi > 0:
            score += 10

        elif chng_oi < 0:
            score -= 5

    # ---------------------------------------------------------
    # 5. IV
    # ---------------------------------------------------------

    if pd.notna(iv):

        if iv < 30:
            score += 10

        elif iv < 50:
            score += 5

        elif iv > 80:
            score -= 10

    # ---------------------------------------------------------
    # 6. BID/ASK LIQUIDITY
    # ---------------------------------------------------------

    spread_percent = calculate_spread_percentage(
        bid,
        ask,
        ltp
    )

    if spread_percent is not None:

        if spread_percent <= 1:
            score += 10

        elif spread_percent <= 3:
            score += 5

        elif spread_percent > 8:
            score -= 10

    return score


def main():

    print("=" * 80)
    print("HDFCBANK OPTION SELECTION ENGINE")
    print("=" * 80)

    print(f"CSV              : {CSV_PATH}")
    print(f"Underlying       : {UNDERLYING}")
    print(f"Underlying price : ₹{UNDERLYING_PRICE:.2f}")
    print(f"AI direction     : {AI_DIRECTION}")
    print(f"Expiry           : {EXPIRY}")

    if not CSV_PATH.exists():

        print()
        print("ERROR: Option-chain CSV not found.")
        return

    try:

        data = load_option_chain(
            CSV_PATH
        )

    except Exception as error:

        print()
        print("ERROR while reading option chain:")
        print(error)
        return

    print()
    print(f"Loaded strikes: {len(data)}")

    # ---------------------------------------------------------
    # DIRECTION → OPTION TYPE
    # ---------------------------------------------------------

    if AI_DIRECTION == "BUY":

        option_type = "CE"

    elif AI_DIRECTION == "SELL":

        option_type = "PE"

    else:

        print()
        print("NO TRADE")
        print("AI direction is NO TRADE.")
        return

    print(
        f"Option direction: {option_type}"
    )

    # ---------------------------------------------------------
    # STRIKE FILTER
    # ---------------------------------------------------------

    lower = (
        UNDERLYING_PRICE
        * (1 - STRIKE_RANGE_PERCENT / 100)
    )

    upper = (
        UNDERLYING_PRICE
        * (1 + STRIKE_RANGE_PERCENT / 100)
    )

    candidates = data[
        (data["STRIKE"] >= lower)
        &
        (data["STRIKE"] <= upper)
    ].copy()

    # ---------------------------------------------------------
    # EXPIRY FILTER
    # ---------------------------------------------------------

    # The current NSE CSV contains multiple expiries.
    # The CSV has already been downloaded for the selected
    # option-chain view, so we keep the strike rows here.

    # ---------------------------------------------------------
    # CALCULATE METRICS
    # ---------------------------------------------------------

    candidates["MONEYNESS"] = candidates[
        "STRIKE"
    ].apply(
        lambda strike:
        calculate_moneyness(
            strike,
            UNDERLYING_PRICE,
            option_type
        )
    )

    candidates["SCORE"] = candidates.apply(
        lambda row:
        calculate_score(
            row,
            option_type
        ),
        axis=1
    )

    candidates = candidates[
        candidates["SCORE"] > -999
    ]

    candidates = candidates.sort_values(
        [
            "SCORE",
            "STRIKE"
        ],
        ascending=[
            False,
            True
        ]
    )

    print()
    print("=" * 80)
    print("OPTION CANDIDATES")
    print("=" * 80)

    if candidates.empty:

        print("No usable option contracts found.")
        return

    if option_type == "PE":

        display_columns = [
            "STRIKE",
            "MONEYNESS",
            "PUTS_LTP",
            "PUTS_IV",
            "PUTS_VOLUME",
            "PUTS_CHNG_OI",
            "PUTS_OI",
            "PUTS_BID",
            "PUTS_ASK",
            "SCORE",
        ]

    else:

        display_columns = [
            "STRIKE",
            "MONEYNESS",
            "CALLS_LTP",
            "CALLS_IV",
            "CALLS_VOLUME",
            "CALLS_CHNG_OI",
            "CALLS_OI",
            "CALLS_BID",
            "CALLS_ASK",
            "SCORE",
        ]

    display_columns = [
        column
        for column in display_columns
        if column in candidates.columns
    ]

    print(
        candidates[
            display_columns
        ]
        .head(10)
        .to_string(index=False)
    )

    # ---------------------------------------------------------
    # BEST PAPER CANDIDATE
    # ---------------------------------------------------------

    best = candidates.iloc[0]

    print()
    print("=" * 80)
    print("PAPER-TEST CANDIDATE")
    print("=" * 80)

    print(
        f"Underlying       : {UNDERLYING}"
    )

    print(
        f"Direction        : {AI_DIRECTION}"
    )

    print(
        f"Option type      : {option_type}"
    )

    print(
        f"Expiry           : {EXPIRY}"
    )

    print(
        f"Strike           : {best['STRIKE']:.0f}"
    )

    print(
        f"Moneyness        : {best['MONEYNESS']}"
    )

    if option_type == "PE":

        print(
            f"Premium          : ₹{best['PUTS_LTP']:.2f}"
        )

        print(
            f"IV               : {best['PUTS_IV']:.2f}"
        )

        print(
            f"Volume           : {best['PUTS_VOLUME']:.0f}"
        )

        print(
            f"OI change        : {best['PUTS_CHNG_OI']:.0f}"
        )

        print(
            f"OI               : {best['PUTS_OI']:.0f}"
        )

        print(
            f"Bid              : ₹{best['PUTS_BID']:.2f}"
        )

        print(
            f"Ask              : ₹{best['PUTS_ASK']:.2f}"
        )

    else:

        print(
            f"Premium          : ₹{best['CALLS_LTP']:.2f}"
        )

        print(
            f"IV               : {best['CALLS_IV']:.2f}"
        )

        print(
            f"Volume           : {best['CALLS_VOLUME']:.0f}"
        )

        print(
            f"OI change        : {best['CALLS_CHNG_OI']:.0f}"
        )

        print(
            f"OI               : {best['CALLS_OI']:.0f}"
        )

        print(
            f"Bid              : ₹{best['CALLS_BID']:.2f}"
        )

        print(
            f"Ask              : ₹{best['CALLS_ASK']:.2f}"
        )

    print(
        f"Score            : {best['SCORE']:.0f}"
    )

    print()
    print("=" * 80)
    print("PAPER TEST ONLY")
    print("=" * 80)
    print(
        "The option-selection score is a research heuristic."
    )
    print(
        "It has NOT been validated for live trading."
    )
    print("=" * 80)


if __name__ == "__main__":
    main()