from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

HISTORICAL_DIR = Path(
    "data/options/historical"
)


# ============================================================
# LOAD ONE NSE CSV
# ============================================================

def load_option_csv(file_path):
    """
    Load and clean one NSE historical contract CSV.

    Expected NSE columns:

        Symbol
        Date
        Expiry
        Option type
        Strike Price
        Open
        High
        Low
        Close
        LTP
        Settle Price
        No. of contracts
        Turnover
        Premium Turnover
        Open Int
        Change in OI
        Underlying Value
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    # --------------------------------------------------------
    # Clean column names
    # --------------------------------------------------------

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = [
        "Symbol",
        "Date",
        "Expiry",
        "Option type",
        "Strike Price",
        "Open",
        "High",
        "Low",
        "Close",
        "LTP",
        "Settle Price",
        "No. of contracts",
        "Open Int",
        "Change in OI",
        "Underlying Value",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file_path.name} is missing columns: "
            f"{missing_columns}"
        )

    # --------------------------------------------------------
    # Convert dates
    # --------------------------------------------------------

    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce",
    )

    df["Expiry"] = pd.to_datetime(
        df["Expiry"],
        dayfirst=True,
        errors="coerce",
    )

    # --------------------------------------------------------
    # Convert numeric columns
    # --------------------------------------------------------

    numeric_columns = [
        "Strike Price",
        "Open",
        "High",
        "Low",
        "Close",
        "LTP",
        "Settle Price",
        "No. of contracts",
        "Open Int",
        "Change in OI",
        "Underlying Value",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # --------------------------------------------------------
    # Remove invalid rows
    # --------------------------------------------------------

    df = df.dropna(
        subset=[
            "Date",
            "Expiry",
            "Strike Price",
            "Open",
            "High",
            "Low",
            "Close",
            "Underlying Value",
        ]
    )

    # --------------------------------------------------------
    # Normalize text
    # --------------------------------------------------------

    df["Symbol"] = (
        df["Symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["Option type"] = (
        df["Option type"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    df = (
        df.sort_values("Date")
        .reset_index(drop=True)
    )

    return df


# ============================================================
# DISCOVER ALL HDFCBANK CONTRACTS
# ============================================================

def discover_hdfcbank_contracts():
    """
    Discover all HDFCBANK CE/PE historical contracts.

    Duplicate contracts are automatically removed.

    Unique contract key:

        Symbol + Expiry + Option Type + Strike

    If duplicate files contain the same contract, the file
    with more rows is preferred.
    """

    contract_map = {}

    # --------------------------------------------------------
    # Find every CSV
    # --------------------------------------------------------

    csv_files = sorted(
        HISTORICAL_DIR.glob("*.csv")
    )

    if not csv_files:

        print(
            f"No CSV files found in "
            f"{HISTORICAL_DIR}"
        )

        return []

    # --------------------------------------------------------
    # Read every file
    # --------------------------------------------------------

    for file_path in csv_files:

        # Ignore generated backtest files.
        if (
            "backtest_results"
            in file_path.name.lower()
        ):
            continue

        try:

            df = load_option_csv(
                file_path
            )

        except Exception as error:

            print()
            print(
                f"Skipping: {file_path.name}"
            )

            print(
                f"Reason: {error}"
            )

            continue

        if df.empty:
            continue

        # ----------------------------------------------------
        # Only HDFCBANK
        # ----------------------------------------------------

        symbol = str(
            df["Symbol"].iloc[0]
        ).upper()

        if symbol != "HDFCBANK":
            continue

        # ----------------------------------------------------
        # Contract information
        # ----------------------------------------------------

        option_type = str(
            df["Option type"].iloc[0]
        ).upper()

        strike = float(
            df["Strike Price"].iloc[0]
        )

        expiry = df[
            "Expiry"
        ].iloc[0]

        # ----------------------------------------------------
        # Unique contract key
        # ----------------------------------------------------

        contract_key = (
            symbol,
            expiry,
            option_type,
            strike,
        )

        contract = {
            "file": file_path,
            "symbol": symbol,
            "option_type": option_type,
            "strike": strike,
            "expiry": expiry,
            "rows": len(df),
        }

        # ----------------------------------------------------
        # First occurrence
        # ----------------------------------------------------

        if contract_key not in contract_map:

            contract_map[
                contract_key
            ] = contract

            continue

        # ----------------------------------------------------
        # Duplicate found
        # ----------------------------------------------------

        existing = contract_map[
            contract_key
        ]

        print()
        print(
            "Duplicate contract found:"
        )

        print(
            f"Contract : "
            f"{option_type} "
            f"{strike:.0f} "
            f"{expiry.strftime('%d-%b-%Y')}"
        )

        # Prefer file containing more rows.
        if (
            contract["rows"]
            > existing["rows"]
        ):

            print(
                f"Keeping  : "
                f"{contract['file'].name}"
            )

            print(
                f"Ignoring : "
                f"{existing['file'].name}"
            )

            contract_map[
                contract_key
            ] = contract

        else:

            print(
                f"Keeping  : "
                f"{existing['file'].name}"
            )

            print(
                f"Ignoring : "
                f"{contract['file'].name}"
            )

    return list(
        contract_map.values()
    )


# ============================================================
# LOAD ALL UNIQUE CONTRACT DATA
# ============================================================

def load_all_hdfcbank_contracts():
    """
    Load every unique HDFCBANK historical contract.

    Returns:

        list of dictionaries

    Each dictionary contains:

        contract information
        DataFrame
    """

    contracts = (
        discover_hdfcbank_contracts()
    )

    loaded_contracts = []

    for contract in contracts:

        df = load_option_csv(
            contract["file"]
        )

        contract_data = {
            **contract,
            "data": df,
        }

        loaded_contracts.append(
            contract_data
        )

    return loaded_contracts


# ============================================================
# PRINT CONTRACT INVENTORY
# ============================================================

def print_contract_inventory(
    contracts
):
    """
    Display all discovered unique
    HDFCBANK option contracts.
    """

    print()
    print("=" * 90)
    print(
        "HDFCBANK HISTORICAL OPTION CONTRACTS"
    )
    print("=" * 90)

    if not contracts:

        print(
            "No HDFCBANK contracts found."
        )

        print("=" * 90)

        return

    # --------------------------------------------------------
    # Sort:
    #
    # CE first
    # PE second
    # Within each type, strike ascending.
    # --------------------------------------------------------

    contracts = sorted(
        contracts,
        key=lambda item: (
            item["option_type"],
            item["strike"],
        ),
    )

    print(
        f"{'TYPE':<8}"
        f"{'STRIKE':>10}"
        f"{'EXPIRY':>16}"
        f"{'ROWS':>8}"
        f"  FILE"
    )

    print("-" * 90)

    for contract in contracts:

        expiry_text = (
            contract["expiry"]
            .strftime("%d-%b-%Y")
        )

        print(
            f"{contract['option_type']:<8}"
            f"{contract['strike']:>10.0f}"
            f"{expiry_text:>16}"
            f"{contract['rows']:>8}"
            f"  {contract['file'].name}"
        )

    print("-" * 90)

    print(
        f"Total contracts discovered: "
        f"{len(contracts)}"
    )

    print("=" * 90)


# ============================================================
# SINGLE CONTRACT SUMMARY
# ============================================================

def print_data_summary(df):
    """
    Print a summary of one historical
    option contract.
    """

    print()
    print("=" * 70)
    print(
        "HISTORICAL OPTION DATA"
    )
    print("=" * 70)

    print(
        f"Rows              : "
        f"{len(df)}"
    )

    if not df.empty:

        print(
            f"Symbol            : "
            f"{df['Symbol'].iloc[0]}"
        )

        print(
            f"Option type       : "
            f"{df['Option type'].iloc[0]}"
        )

        print(
            f"Strike            : "
            f"{df['Strike Price'].iloc[0]:.2f}"
        )

        print(
            f"Expiry            : "
            f"{df['Expiry'].iloc[0].strftime('%d-%b-%Y')}"
        )

        print(
            f"First date        : "
            f"{df['Date'].min().strftime('%d-%b-%Y')}"
        )

        print(
            f"Last date         : "
            f"{df['Date'].max().strftime('%d-%b-%Y')}"
        )

        print(
            f"Starting underlying: "
            f"₹{df['Underlying Value'].iloc[0]:.2f}"
        )

        print(
            f"Latest underlying : "
            f"₹{df['Underlying Value'].iloc[-1]:.2f}"
        )

        print(
            f"Starting option   : "
            f"₹{df['Open'].iloc[0]:.2f}"
        )

        print(
            f"Latest option     : "
            f"₹{df['Close'].iloc[-1]:.2f}"
        )

    print("=" * 70)


# ============================================================
# MAIN TEST
# ============================================================

def main():

    contracts = (
        discover_hdfcbank_contracts()
    )

    print_contract_inventory(
        contracts
    )


if __name__ == "__main__":
    main()