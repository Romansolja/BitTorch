from datetime import datetime, timedelta, timezone

import pytest
import torch
from fastapi.testclient import TestClient

import main
from app.database import PricePrediction
from app.features import FEATURE_CANDIDATES, make_features
from app.main import app
from app.services import prediction, price_updater
from app.services.yf_client import closed_bars

HEADERS = {"X-API-Key": "test-key"}


def _today():
    return datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def _slice(df, start=None, end=None, period=None, **_):
    """Mimic yfinance date handling: end is exclusive."""
    if period:
        return df.tail(int(period.rstrip("d")))
    return df[(df.index >= start) & (df.index < end)]


@pytest.fixture
def client(make_ohlcv, tmp_path, monkeypatch, db):
    """API running a model trained on fake data that ends 60 days ago."""
    df = make_ohlcv(500)
    feat = make_features(closed_bars(df).iloc[:-60].reset_index())
    feat = feat.dropna(subset=FEATURE_CANDIDATES + ["target_ret_next"]).reset_index(drop=True)
    main.train_production(
        feat, FEATURE_CANDIDATES, main.TrainConfig(epochs=1), torch.device("cpu"), str(tmp_path)
    )

    for const, name in [
        ("MODEL_PATH", "production_model.pth"),
        ("SCALER_PATH", "feature_scaler.pkl"),
        ("METADATA_PATH", "metadata.json"),
        ("RIDGE_PATH", "ridge_baseline.pkl"),
    ]:
        monkeypatch.setattr(prediction, const, tmp_path / name)
    for module in (prediction, price_updater):
        monkeypatch.setattr(module, "yf_download", lambda symbol, **kw: _slice(df, **kw))

    with TestClient(app) as c:
        yield c


def test_open_day_is_not_scored(db, make_ohlcv, monkeypatch):
    df = make_ohlcv(10)
    monkeypatch.setattr(price_updater, "yf_download", lambda symbol, **kw: _slice(df, **kw))
    for days_ago in (0, 1):
        db.add(PricePrediction(
            prediction_date=_today() - timedelta(days=days_ago),
            current_price=100.0,
            predicted_direction="up",
        ))
    db.commit()

    assert price_updater.price_updater.update_actual_prices(db)["updated"] == 1

    closed, still_open = db.query(PricePrediction).order_by(PricePrediction.prediction_date).all()
    assert closed.actual_price == pytest.approx(df["Close"].iloc[-2])
    assert still_open.actual_price is None


def test_predict_uses_all_agreement_windows(client, monkeypatch):
    seen = []
    service = prediction.prediction_service
    original = service._compute_agreement
    monkeypatch.setattr(service, "_compute_agreement", lambda X: seen.append(len(X)) or original(X))

    res = client.get("/predict/next-day", headers=HEADERS)

    assert res.status_code == 200
    assert res.json()["saved"] is True
    assert seen[0] - service.seq_len >= 5


def test_backfill_skips_the_open_day(client):
    end = _today().date()
    body = {"start_date": str(end - timedelta(days=9)), "end_date": str(end)}
    res = client.post("/predictions/backfill?include_daily=true", json=body, headers=HEADERS)

    assert res.status_code == 200
    # Yesterday has no closed next day yet, and today has no closed bar
    assert res.json()["daily_results"][-1]["target_date"] == str(end - timedelta(days=1))
    assert res.json()["skipped"]["no_next_day_actual"] == 1
    assert res.json()["skipped"]["missing_market_day"] == 1


def test_backfill_rejects_training_dates(client):
    end = _today().date()
    body = {"start_date": str(end - timedelta(days=90)), "end_date": str(end)}

    assert client.post("/predictions/backfill", json=body, headers=HEADERS).status_code == 400


def test_api_key_required(client):
    assert client.get("/predict/next-day").status_code == 401
