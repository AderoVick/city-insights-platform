"""Use only observations available by the forecast origin."""
import pandas as pd

from src.etl.make_dataset import PROCESSED, RAW, ROOT, clean

FEAT = ROOT / "data/processed/features.csv"
FEATURES = [
    "traffic_flow", "avg_speed_kmh", "temp_c", "humidity", "rain_mm",
    "pm25", "pm25_lag1", "pm25_lag2", "flow_lag1", "speed_lag1", "is_rush",
]


def build_features(cleaned: pd.DataFrame, *, training: bool = True) -> pd.DataFrame:
    """Require consecutive t-2, t-1, t observations, and t+1 for training."""
    df = cleaned.sort_values(["city", "timestamp"]).copy()
    group = df.groupby("city", sort=False)
    one_hour = pd.Timedelta(1, unit="h")
    # Sorted, unique observations make a two-hour span exactly three consecutive hours.
    eligible = df["timestamp"] - group["timestamp"].shift(2) == 2 * one_hour
    df["pm25_lag1"] = group["pm25"].shift(1)
    df["pm25_lag2"] = group["pm25"].shift(2)
    df["flow_lag1"] = group["traffic_flow"].shift(1)
    df["speed_lag1"] = group["avg_speed_kmh"].shift(1)
    df["is_rush"] = (df["hour"].between(7, 9) | df["hour"].between(16, 19)).astype(int)
    df["target_time"] = df["timestamp"] + one_hour
    if training:
        eligible &= group["timestamp"].shift(-1) == df["target_time"]
        df["pm25_next"] = group["pm25"].shift(-1)
    return df.loc[eligible].reset_index(drop=True)


def main():
    frame = clean(pd.read_csv(PROCESSED if PROCESSED.exists() else RAW))
    features = build_features(frame)
    FEAT.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEAT, index=False)
    print(f"Wrote {len(features)} forecast origins to {FEAT}")


if __name__ == "__main__":
    main()
