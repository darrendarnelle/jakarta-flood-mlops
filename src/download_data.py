from pathlib import Path
import time
import pandas as pd
import requests

url = "https://data.petabencana.id/floods/timeseries"
start_ts = pd.Timestamp("2023-01-01 00:00:00", tz="Asia/Jakarta")
end_ts = pd.Timestamp("2025-12-31 23:00:00", tz="Asia/Jakarta")
months = pd.date_range(start=start_ts.replace(day=1), end=end_ts.replace(day=1), freq="MS")

rows = []
for month in months:
    s = max(start_ts, month)
    e = min(end_ts, month + pd.offsets.MonthBegin(1) - pd.Timedelta(hours=1))
    r = requests.get(
        url,
        params={"start": s.strftime("%Y-%m-%dT%H:%M:%S%z"), "end": e.strftime("%Y-%m-%dT%H:%M:%S%z")},
        headers={"User-Agent": "Jakarta-Flood-MLOps-Student-Project"},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json().get("result", [])
    rows.extend(data)
    print(f"{month.strftime('%Y-%m')}: {len(data)} rows")
    time.sleep(0.2)

df = pd.DataFrame(rows)
df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
df["count"] = pd.to_numeric(df["count"], errors="coerce")
df = df.dropna(subset=["ts"]).drop_duplicates(subset=["ts"]).sort_values("ts")
df["timestamp_jakarta"] = df["ts"].dt.tz_convert("Asia/Jakarta")

out = Path("data/raw/petabencana_flood_timeseries.csv")
df[["ts", "timestamp_jakarta", "count"]].to_csv(out, index=False)
print("DONE -> Saved rows:", len(df), "at", out.resolve())
