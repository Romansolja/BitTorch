import logging
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from app.config import YFINANCE_HTTP_TIMEOUT
from app.features import flatten_multiindex

logger = logging.getLogger(__name__)


class UpstreamDataError(Exception):
    """Any yfinance download failure. Routes map it to 503."""


def closed_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Drop today's bar: its close is a live price until UTC midnight."""
    return df[df.index.date < datetime.now(timezone.utc).date()]


def download(symbol: str, **kwargs) -> pd.DataFrame:
    """yf.download with a timeout and flat columns. Raises UpstreamDataError on failure."""
    if "session" in kwargs:
        logger.warning(
            "yf_client.download() ignores caller-provided session kwarg; "
            "yfinance manages its own curl_cffi session."
        )
        kwargs.pop("session")

    kwargs.setdefault("progress", False)
    kwargs.setdefault("auto_adjust", True)
    kwargs.setdefault("timeout", YFINANCE_HTTP_TIMEOUT)

    try:
        df = yf.download(symbol, **kwargs)
    except Exception as e:
        logger.warning("yfinance download failed for %s: %s", symbol, e)
        raise UpstreamDataError(f"yfinance download failed for {symbol}: {e}") from e

    # yfinance returns an empty frame on rate limits instead of raising
    if df.empty:
        logger.warning("yfinance download returned no rows for %s", symbol)
        raise UpstreamDataError(f"yfinance download returned no rows for {symbol}")

    return flatten_multiindex(df)
