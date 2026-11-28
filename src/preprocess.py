from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

NUMERIC_WEATHER_COLS = [
    "Tn",
    "Tx",
    "Tavg",
    "RH_avg",
    "RR",
    "ss",
    "ff_x",
    "ddd_x",
    "ff_avg",
]
CATEGORICAL_COLS = ["ddd_car", "station_name", "region_name"]
TARGET_COL = "flood"


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Parse date and derive time features
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["day"] = out["date"].dt.day
    out["dayofweek"] = out["date"].dt.dayofweek

    # Clean numeric weather columns and BMKG missing-data sentinel codes
    for col in NUMERIC_WEATHER_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out[col] = out[col].replace([8888, 9999, 8888.0, 9999.0], np.nan)
            out[col] = out[col].fillna(out[col].median())

    # Clean categorical columns
    for col in CATEGORICAL_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("UNKNOWN").astype(str).str.strip()

    # Encode categoricals and drop raw date string
    encoded = pd.get_dummies(
        out.drop(columns=["date"]),
        columns=[c for c in CATEGORICAL_COLS if c in out.columns],
        drop_first=False,
        dtype=int,
    )
    return encoded


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_path = root / "data" / "raw" / "data_finish.csv"
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    processed = preprocess_dataframe(df)

    train_df, test_df = train_test_split(
        processed,
        test_size=0.2,
        random_state=42,
        stratify=processed[TARGET_COL],
    )

    processed.to_csv(processed_dir / "processed_flood.csv", index=False)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    print(f"Processed shape: {processed.shape}")
    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    print("Target distribution (train):\n", train_df[TARGET_COL].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()
