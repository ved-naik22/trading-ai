import csv
import pandas as pd


def find_header_row(csv_path):
    with open(
        csv_path,
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline=""
    ) as file:

        reader = csv.reader(file)

        for row_number, row in enumerate(reader):

            row_text = " ".join(
                str(value).strip().upper()
                for value in row
            )

            if "STRIKE" in row_text:
                return row_number

    raise ValueError(
        "Could not find STRIKE column."
    )


def load_option_chain(csv_path):

    header_row = find_header_row(csv_path)

    print(
        f"Detected NSE table header at CSV line: "
        f"{header_row + 1}"
    )

    data = pd.read_csv(
        csv_path,
        skiprows=header_row,
        header=0,
        engine="python"
    )

    data.columns = [
        str(column).strip().upper()
        for column in data.columns
    ]

    # ---------------------------------------------------------
    # NSE COLUMN MAPPING
    # ---------------------------------------------------------

    rename_map = {
        "OI": "CALLS_OI",
        "CHNG IN OI": "CALLS_CHNG_OI",
        "VOLUME": "CALLS_VOLUME",
        "IV": "CALLS_IV",
        "LTP": "CALLS_LTP",
        "CHNG": "CALLS_CHNG",
        "BID QTY": "CALLS_BID_QTY",
        "BID": "CALLS_BID",
        "ASK": "CALLS_ASK",
        "ASK QTY": "CALLS_ASK_QTY",

        "BID QTY.1": "PUTS_BID_QTY",
        "BID.1": "PUTS_BID",
        "ASK.1": "PUTS_ASK",
        "ASK QTY.1": "PUTS_ASK_QTY",
        "CHNG.1": "PUTS_CHNG",
        "LTP.1": "PUTS_LTP",
        "IV.1": "PUTS_IV",
        "VOLUME.1": "PUTS_VOLUME",
        "CHNG IN OI.1": "PUTS_CHNG_OI",
        "OI.1": "PUTS_OI",
    }

    data = data.rename(
        columns=rename_map
    )

    # ---------------------------------------------------------
    # REMOVE UNNAMED COLUMNS
    # ---------------------------------------------------------

    data = data[
        [
            column
            for column in data.columns
            if not column.startswith("UNNAMED")
        ]
    ]

    # ---------------------------------------------------------
    # CONVERT NUMERIC DATA
    # ---------------------------------------------------------

    for column in data.columns:

        if column == "STRIKE":
            continue

        data[column] = (
            data[column]
            .astype(str)
            .str.replace(",", "", regex=False)
            .replace("-", pd.NA)
        )

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data["STRIKE"] = pd.to_numeric(
        data["STRIKE"],
        errors="coerce"
    )

    # Remove rows without strike
    data = data.dropna(
        subset=["STRIKE"]
    )

    # Remove duplicate strikes
    data = data.drop_duplicates(
        subset=["STRIKE"]
    )

    # ---------------------------------------------------------
    # DERIVED VALUES
    # ---------------------------------------------------------

    data["CALL_SPREAD"] = (
        data["CALLS_ASK"]
        - data["CALLS_BID"]
    )

    data["PUT_SPREAD"] = (
        data["PUTS_ASK"]
        - data["PUTS_BID"]
    )

    data["TOTAL_OI"] = (
        data["CALLS_OI"].fillna(0)
        + data["PUTS_OI"].fillna(0)
    )

    data["PCR_OI"] = (
        data["PUTS_OI"]
        / data["CALLS_OI"].replace(0, pd.NA)
    )

    data["PCR_VOLUME"] = (
        data["PUTS_VOLUME"]
        / data["CALLS_VOLUME"].replace(0, pd.NA)
    )

    return data.sort_values(
        "STRIKE"
    ).reset_index(
        drop=True
    )