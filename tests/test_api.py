import joblib
from httpx import ASGITransport, AsyncClient
import pandas as pd
import pytest

from src.api import app as api
from src.etl.make_dataset import RAW, clean
from src.features.build_features import FEATURES, build_features
from src.models.train_model import fit

pytestmark = pytest.mark.anyio

SAMPLE = {
    "traffic_flow": 219, "avg_speed_kmh": 45, "temp_c": 19.3, "humidity": 61,
    "rain_mm": 0.9, "pm25": 12.2, "pm25_lag1": 12.6, "pm25_lag2": 10.6,
    "flow_lag1": 209, "speed_lag1": 43, "is_rush": 0,
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "model.pkl")
    transport = ASGITransport(app=api.app)
    async with AsyncClient(transport=transport, base_url="http://test") as test_client:
        yield test_client
    api._load.cache_clear()


async def test_missing_model_then_training(client):
    assert (await client.get("/health")).json() == {"status": "untrained", "model_loaded": False}
    assert (await client.post("/predict", json=SAMPLE)).status_code == 503
    model, _ = fit(build_features(clean(pd.read_csv(RAW))))
    joblib.dump(model, api.MODEL_PATH)
    assert (await client.get("/health")).json() == {"status": "ok", "model_loaded": True}
    response = await client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    result = response.json()
    assert result["pm25_next"] == pytest.approx(model.predict(pd.DataFrame([SAMPLE])[FEATURES])[0])
    assert result["persistence"] == SAMPLE["pm25"]
    assert result["synthetic"] is True


@pytest.mark.parametrize("changes", [
    {"humidity": 101}, {"rain_mm": -3}, {"is_rush": 2},
    {"pm25_next": 8}, {"traffic_flow": "10"}, {"pm25": None}, {"pm25": 1e100},
])
async def test_reject_malformed_input(client, changes):
    assert (await client.post("/predict", json={**SAMPLE, **changes})).status_code == 422


async def test_corrupt_model_is_not_a_forecast(client):
    api.MODEL_PATH.write_bytes(b"not a model")
    assert (await client.post("/predict", json=SAMPLE)).status_code == 503
