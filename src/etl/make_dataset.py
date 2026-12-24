"""Validate the hourly observations and retain genuine gaps in the series."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/city_timeseries.csv"
PROCESSED = ROOT / "data/processed/clean_timeseries.csv"
READINGS = ["traffic_flow", "avg_speed_kmh", "temp_c", "humidity", "pm25", "rain_mm"]


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one record per city and local hour, with no silent imputation."""
    columns = ["city", "date", "hour", *READINGS]
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("No observations to process.")
    df = frame[columns].copy()
    df["city"] = df["city"].astype("string").str.strip()
    if df["city"].isna().any() or df["city"].eq("").any():
        raise ValueError("Each observation needs a city.")
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
    if df["date"].isna().any() or (df["date"] != df["date"].dt.normalize()).any():
        raise ValueError("Expected a calendar date and a separate hour.")
    for field in ["hour", *READINGS]:
        df[field] = pd.to_numeric(df[field], errors="raise")
        if not np.isfinite(df[field].to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"{field} contains missing or infinite values.")
        if field != "temp_c" and df[field].lt(0).any():
            raise ValueError(f"{field} cannot be negative.")
    if df["hour"].gt(23).any() or (df["hour"] % 1 != 0).any():
        raise ValueError("hour must be an integer between 0 and 23.")
    if df["humidity"].gt(100).any():
        raise ValueError("humidity cannot exceed 100%.")
    df["hour"] = df["hour"].astype(int)
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"], unit="h")
    if df.duplicated(["city", "timestamp"]).any():
        raise ValueError("Duplicate city and hour. Resolve conflicts before training.")
    return df.sort_values(["city", "timestamp"]).reset_index(drop=True)


def main():
    frame = clean(pd.read_csv(RAW))
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PROCESSED, index=False)
    print(f"Wrote {len(frame)} observations to {PROCESSED}")


if __name__ == "__main__":
    main()
