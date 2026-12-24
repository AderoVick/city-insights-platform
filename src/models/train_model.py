"""Fit a fixed model and evaluate one-step forecasts against the latest reading."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.etl.make_dataset import PROCESSED, RAW, ROOT, clean
from src.features.build_features import FEAT, FEATURES, build_features

MODEL_PATH = ROOT / "models/model.pkl"
HOLDOUT = ROOT / "web/holdout.csv"
HOLDOUT_HOURS = 72


def chronological_split(features, hours=HOLDOUT_HOURS):
    """All cities share a cutoff based on target time, never shuffled rows."""
    if hours < 1 or features.empty:
        raise ValueError("Provide a positive horizon and at least one feature row.")
    cutoff = features["target_time"].max() - pd.Timedelta(hours - 1, unit="h")
    earlier = features["target_time"].lt(cutoff)
    train, test = features[earlier], features[~earlier]
    if train.empty or test.empty:
        raise ValueError("Not enough history for the requested holdout.")
    return train, test


def fit(features, hours=HOLDOUT_HOURS):
    train, test = chronological_split(features, hours)
    model = RandomForestRegressor(n_estimators=120, min_samples_leaf=3, random_state=42)
    model.fit(train[FEATURES], train["pm25_next"])
    scored = test[["city", "target_time", "pm25_next"]].rename(
        columns={"target_time": "timestamp", "pm25_next": "actual"}
    )
    scored["forecast"] = model.predict(test[FEATURES])
    scored["persistence"] = test["pm25"]
    return model, scored.reset_index(drop=True)


def metrics(scored):
    """Mean absolute error in the same units as the target."""
    return {
        method: float((scored["actual"] - scored[method]).abs().mean())
        for method in ["forecast", "persistence"]
    }


def main():
    observations = clean(pd.read_csv(RAW))
    features = build_features(observations)
    model, scored = fit(features)
    for path in [PROCESSED, FEAT, MODEL_PATH, HOLDOUT]:
        path.parent.mkdir(exist_ok=True, parents=True)
    observations.to_csv(PROCESSED, index=False)
    features.to_csv(FEAT, index=False)
    scored.to_csv(
        HOLDOUT, index=False, date_format="%Y-%m-%dT%H:%M:%S",
        float_format="%.6f", lineterminator="\n",
    )
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"Train {len(features) - len(scored)} | test {len(scored)}")
    print(f"First test target {scored['timestamp'].min()}")
    for method, mae in metrics(scored).items():
        print(f"{method} MAE {mae:.4f}")
    print(f"Model saved to {MODEL_PATH}")
    print(f"Scores saved to {HOLDOUT}")


if __name__ == "__main__":
    main()
