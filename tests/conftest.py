import os
import tempfile

# Set before app.config loads, so tests never touch the real DB or .env
os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["API_KEY"] = "test-key"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd
import pytest

from app.database import Base, SessionLocal, engine


@pytest.fixture
def db():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture
def make_ohlcv():
    """Fake yfinance frame whose last bar is today's unfinished one."""

    def build(n=500, ma=0.0, seed=0):
        rng = np.random.default_rng(seed)
        e = rng.normal(0, 0.02, n)
        close = 100 * np.exp(np.cumsum(e + ma * np.r_[0, e[:-1]]))
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        return pd.DataFrame(
            {
                "Close": close,
                "High": close * (1 + rng.uniform(0, 0.02, n)),
                "Low": close * (1 - rng.uniform(0, 0.02, n)),
                "Volume": rng.uniform(1e9, 2e9, n),
            },
            index=pd.date_range(end=today, periods=n, name="Date"),
        )

    return build
