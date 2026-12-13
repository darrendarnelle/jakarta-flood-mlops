
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent

SOURCE_PATH = ROOT_DIR / "data" / "raw" / "data_finish.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "monitoring"

REFERENCE_PATH = OUTPUT_DIR / "reference.csv"
CURRENT_PATH = OUTPUT_DIR / "current_simulated.csv"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load original dataset
    df = pd.read_csv(SOURCE_PATH)

    # Save original data as reference
    df.to_csv(REFERENCE_PATH, index=False)

    # Create simulated current data
    current = df.copy()

    # Simulate rainfall distribution drift
    if "RR" in current.columns:
        current["RR"] = (
            pd.to_numeric(current["RR"], errors="coerce") * 1.8 + 2.0
        )

    # Simulate humidity distribution drift
    if "RH_avg" in current.columns:
        current["RH_avg"] = (
            pd.to_numeric(current["RH_avg"], errors="coerce") + 8
        ).clip(upper=100)

    # Save simulated data
    current.to_csv(CURRENT_PATH, index=False)

    print("DATA SIMULATION COMPLETED")
    print(f"Original dataset : {len(df)} rows")
    print(f"Reference saved  : {REFERENCE_PATH}")
    print(f"Current saved    : {CURRENT_PATH}")
    print("Modified features: RR and RH_avg")
    print("Target flood     : unchanged")


if __name__ == "__main__":
    main()
