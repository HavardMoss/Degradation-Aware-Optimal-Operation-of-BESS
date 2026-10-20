# api key: REMOVED

# import requests

# url = "https://web-api.tp.entsoe.eu/api?documentType=A25&businessType=B10&contract_MarketAgreement.Type=A07&out_Domain=10YDOM-CZ-D2---O&in_Domain=10YDOM-CZ-D2---O&periodStart=202308242200&periodEnd=202308252200"

# payload={}
# headers = {}

# response = requests.request("GET", url, headers=headers, data=payload)

# print(response.text)

# import os
import requests
import xml.etree.ElementTree as ET
import pandas as pd
from entsoe import EntsoeRawClient

API_KEY = "REMOVED" # os.environ["ENTSOE_API_KEY"]   # keep the key out of the code

ZONES = {
    "NO1": "10YNO-1--------2",
    "NO2": "10YNO-2--------T",
    "NO3": "10YNO-3--------J",
    "NO4": "10YNO-4--------9",
    "NO5": "10Y1001A1001A48H",
}

zone = "NO3"

params = {
    "securityToken": API_KEY,
    "documentType": "A44",               # day-ahead prices
    "in_Domain":  ZONES[zone],  
    "out_Domain": ZONES[zone],
    "periodStart": "202610122200",       # UTC, yyyyMMddHHmm (= 13 Oct 00:00 Oslo time)
    "periodEnd":   "202610132200",
}

response = requests.get("https://web-api.tp.entsoe.eu/api", params=params, timeout=30)
response.raise_for_status()
print(response.text)

def parse_prices(xml_text):
    """Turn an ENTSO-E A44 XML response into a DataFrame (timestamp_utc, price_eur_mwh)."""
    root = ET.fromstring(xml_text)
    ns = root.tag.split("}")[0] + "}"          # namespace version varies, so read it from the file
 
    rows = []
    for ts in root.iter(f"{ns}TimeSeries"):
        curve_type = ts.findtext(f"{ns}curveType", default="A01")
        for period in ts.iter(f"{ns}Period"):
            start = pd.Timestamp(period.findtext(f"{ns}timeInterval/{ns}start"))
            end = pd.Timestamp(period.findtext(f"{ns}timeInterval/{ns}end"))
            step = pd.Timedelta(period.findtext(f"{ns}resolution"))  # 'PT15M' / 'PT60M'
 
            points = {
                int(p.findtext(f"{ns}position")): float(p.findtext(f"{ns}price.amount"))
                for p in period.iter(f"{ns}Point")
            }
            n_steps = int((end - start) / step)
            last_price = None
            for pos in range(1, n_steps + 1):
                if pos in points:
                    last_price = points[pos]
                elif curve_type != "A03" or last_price is None:
                    continue          # truly missing value
                # A03 curves omit points where the price is unchanged -> repeat last price
                rows.append((start + (pos - 1) * step, last_price))
 
    df = pd.DataFrame(rows, columns=["timestamp_utc", "price_eur_mwh"])
    df = df.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")
    df["timestamp_local"] = df["timestamp_utc"].dt.tz_convert("Europe/Oslo")
    return df[["timestamp_utc", "timestamp_local", "price_eur_mwh"]]

if __name__ == "__main__":
    df = parse_prices(response.text)
    df.insert(2, "Zone", zone)
    df.to_csv(f"spot_prices_{zone}.csv", index=False)
    print(df.head())
    print(f"Saved {len(df)} rows to spot_prices_{zone}.csv")
