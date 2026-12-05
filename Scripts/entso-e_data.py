import os
import pandas as pd
from pathlib import Path
from entsoe import EntsoePandasClient   # python entsoe library that parses xml to pandas

# settings
ZONE = "NO_3"
START = "2025-01-01-13:00:00"           # yyyy-mm-dd
END = "2025-12-31-23:45:00"             # set to 23:45 to not go beyond 00:00

# Requires a personal ENTSO-E API key to function.
client = EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"])
start = pd.Timestamp(START, tz="Europe/Oslo")
end = pd.Timestamp(END, tz="Europe/Oslo")


prices = client.query_day_ahead_prices(ZONE, start=start, end=end)
prices = prices[~prices.index.duplicated()]                 # drop any duplicate timestamps

df = prices.to_frame("price")                               # eur/mwh
df.index.name = "time"

print(df.head())
print(f"{len(df)} rows, {df.index.min()} to {df.index.max()}")

name = f"spot_prices"
path = Path(__file__).parent.parent / "Data" / name
df.to_pickle(path.with_suffix(".pkl"))
df.to_csv(path.with_suffix(".csv"))
print(f"Saved {name}.pkl and {name}.csv")