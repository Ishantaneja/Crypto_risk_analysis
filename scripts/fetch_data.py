from pathlib import Path
from binance.client import Client
import pandas as pd
import time


client = Client()


# Current script directory
SCRIPT_DIR = Path(__file__).resolve().parent

# Project root (parent of scripts folder)
PROJECT_DIR = SCRIPT_DIR.parent

# data/raw folder
DATA_DIR = PROJECT_DIR / "data" / "raw"

# Create folder if it doesn't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

print(f"Project Directory : {PROJECT_DIR}")
print(f"Saving files to   : {DATA_DIR}")



symbols = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT"
]


for symbol in symbols:

    print(f"\nDownloading {symbol}...")

    try:

        klines = client.get_historical_klines(
            symbol=symbol,
            interval=Client.KLINE_INTERVAL_1DAY,
            start_str="1 Jan, 2017"
        )

        columns = [
            "Open Time",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "Close Time",
            "Quote Asset Volume",
            "Number of Trades",
            "Taker Buy Base Volume",
            "Taker Buy Quote Volume",
            "Ignore"
        ]

        df = pd.DataFrame(klines, columns=columns)

        df["Date"] = pd.to_datetime(df["Open Time"], unit="ms")

        df = df[
            [
                "Date",
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "Quote Asset Volume",
                "Number of Trades"
            ]
        ]

        numeric_cols = [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "Quote Asset Volume"
        ]

        df[numeric_cols] = df[numeric_cols].astype(float)
        df["Number of Trades"] = df["Number of Trades"].astype(int)

        # Absolute file path
        file_path = DATA_DIR / f"{symbol}.csv"

        # Save CSV
        df.to_csv(file_path, index=False)

        print(f"Saved: {file_path}")
        print(f"Rows : {len(df)}")

        # Verify the file exists
        print(f"File Exists : {file_path.exists()}")
        print(f"File Size   : {file_path.stat().st_size:,} bytes")

        time.sleep(1)

    except Exception as e:
        print(f"Error downloading {symbol}")
        print(e)

print("\nDownload Complete!")