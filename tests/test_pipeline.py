import pandas as pd
import pytest

from src.etl.make_dataset import RAW, clean
from src.features.build_features import FEATURES, build_features
from src.models import train_model as training


@pytest.fixture
def observations():
    return pd.read_csv(RAW)


def test_cleaning_orders_records_and_keeps_cold_readings(observations):
    raw = observations.iloc[:6].copy()
    raw.loc[0, "temp_c"] = -2.5
    cleaned = clean(raw.iloc[::-1])
    assert cleaned["timestamp"].is_monotonic_increasing
    assert cleaned.temp_c.iloc[0] == -2.5


@pytest.mark.parametrize("field,value", [
    ("city", "  "), ("hour", 24), ("hour", 1.5), ("pm25", -0.1),
    ("date", "2025-02-30"), ("humidity", 101), ("rain_mm", float("inf")),
    ("traffic_flow", None),
])
def test_invalid_reading_rejected(observations, field, value):
    frame = observations.iloc[:2].astype(object)
    frame.loc[0, field] = value
    with pytest.raises(ValueError):
        clean(frame)


def test_no_duplicate_city_hours(observations):
    with pytest.raises(ValueError, match="Duplicate"):
        clean(observations.iloc[[0, 0]])


def test_history_stays_in_city_and_excludes_gaps(observations):
    frame = clean(observations)
    left = frame[frame.city == "Nairobi"].iloc[:8].copy()
    left = left[left.hour != 3]
    right = frame[frame.city == "Mombasa"].iloc[:4]
    examples = build_features(pd.concat([left, right]))
    assert list(zip(examples.city, examples.hour)) == [("Mombasa", 2), ("Nairobi", 6)]
    assert examples.iloc[1].pm25_lag2 == left[left.hour == 4].pm25.iloc[0]
    assert examples.iloc[1].pm25_next == left[left.hour == 7].pm25.iloc[0]
    latest = build_features(left, training=False)
    assert latest.hour.tolist() == [2, 6, 7]
    assert "pm25_next" not in latest.columns


def test_holdout_and_no_future_input(observations):
    complete = clean(observations)
    features = build_features(complete)
    train, test = training.chronological_split(features)
    assert train.target_time.max() < test.target_time.min()
    assert len(train) == 1044
    assert test.groupby("city").size().tolist() == [72] * 4
    assert test.target_time.min() == pd.Timestamp("2025-01-12")
    assert test.target_time.max() == pd.Timestamp("2025-01-14 23:00:00")
    # Changing future observations must not change training or the first forecast inputs.
    complete.loc[complete.timestamp >= test.target_time.min(), "pm25"] = 999
    changed_train, changed_test = training.chronological_split(build_features(complete))
    pd.testing.assert_frame_equal(train, changed_train)
    initial = test.target_time == test.target_time.min()
    pd.testing.assert_frame_equal(test.loc[initial, FEATURES], changed_test.loc[initial, FEATURES])
    assert (changed_test["pm25_next"] == 999).all()


def test_pipeline_writes_reproducible_test_export(observations, tmp_path, monkeypatch):
    for attr, name in [
        ("PROCESSED", "clean.csv"), ("FEAT", "features.csv"),
        ("MODEL_PATH", "model.pkl"), ("HOLDOUT", "holdout.csv"),
    ]:
        monkeypatch.setattr(training, attr, tmp_path / name)
    training.main()
    scored = pd.read_csv(training.HOLDOUT)
    assert list(scored) == ["city", "timestamp", "actual", "forecast", "persistence"]
    assert len(scored) == 288
    assert scored["timestamp"].iloc[0] == "2025-01-12T00:00:00"
    assert not scored.isna().any().any()
    _, test = training.chronological_split(build_features(clean(observations)))
    assert scored.persistence.tolist() == test.pm25.tolist()
    assert scored.actual.tolist() == test.pm25_next.tolist()
    assert training.metrics(scored)["forecast"] < training.metrics(scored)["persistence"]
    assert training.MODEL_PATH.exists()
