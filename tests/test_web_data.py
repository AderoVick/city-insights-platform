"""The public chart must describe the raw readings in this checkout."""
import pandas as pd

from src.etl.make_dataset import RAW, ROOT, clean


def test_web_predictions_match_the_actual_and_previous_hours():
    raw = clean(pd.read_csv(RAW)).sort_values(["city", "timestamp"])
    raw["previous"] = raw.groupby("city")["pm25"].shift()
    holdout = pd.read_csv(ROOT / "web" / "holdout.csv", parse_dates=["timestamp"])
    assert len(holdout) == 288
    assert holdout.groupby("city").size().to_dict() == dict.fromkeys(raw.city.unique(), 72)
    joined = holdout.merge(raw, on=["city", "timestamp"], validate="one_to_one")
    assert len(joined) == len(holdout)
    assert (joined["actual"] == joined["pm25"]).all()
    assert (joined["previous"] == joined["persistence"]).all()
    assert joined["forecast"].between(0, raw.pm25.max()).all()
