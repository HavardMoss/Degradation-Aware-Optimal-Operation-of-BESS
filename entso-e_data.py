import pandas as pd
from entsoe import EntsoePandasClient # python entsoe library that parses xml to pandas

# settings
ZONE = "NO_3"
START = "2025-06-01"        # yyy-mm-dd
END = "2026-01-01"

client = EntsoePandasClient(api_key="REMOVED")
start = pd.Timestamp(START, tz="Europe/Oslo")
end = pd.Timestamp(END, tz="Europe/Oslo")


prices = client.query_day_ahead_prices(ZONE, start=start, end=end)
prices = prices[~prices.index.duplicated()]           # safety: drop any duplicate timestamps

df = prices.to_frame("price") #eur/mwh
df.index.name = "time"

print(df.head())
print(f"{len(df)} rows, {df.index.min()} to {df.index.max()}")

name = f"spot_prices"
df.to_pickle(f"{name}.pkl")                    # reload with pd.read_pickle(...)
df.tz_localize(None).to_excel(f"{name}.xlsx")  # Excel can't store timezones
print(f"Saved {name}.pkl and {name}.xlsx")