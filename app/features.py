import numpy as np
import pandas as pd

# Shared by training and serving so the two can't drift apart.
FEATURE_CANDIDATES = [
    "ret_1", "ret_2", "ret_3",
    "vol_7", "vol_14",
    "mom_7", "mom_14",
    "rsi_14",
    "ma10_dist", "ma30_dist",
    "hl_range",
    "vol_chg",
]


def flatten_multiindex(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns from yfinance."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the feature table. Every window is backward-looking."""
    out = flatten_multiindex(df.copy())

    if "Date" in out.columns:
        out["date"] = pd.to_datetime(out["Date"]).dt.date

    out["log_close"] = np.log(out["Close"])
    out["ret1"] = out["log_close"].diff()

    # Target = tomorrow's return
    out["target_ret_next"] = out["ret1"].shift(-1)

    # Lagged returns
    out["ret_1"] = out["ret1"]
    out["ret_2"] = out["ret1"].shift(1)
    out["ret_3"] = out["ret1"].shift(2)

    # Volatility
    out["vol_7"] = out["ret1"].rolling(7).std()
    out["vol_14"] = out["ret1"].rolling(14).std()

    # Momentum
    out["mom_7"] = out["log_close"].diff(7)
    out["mom_14"] = out["log_close"].diff(14)

    out["rsi_14"] = rsi(out["Close"], 14)

    # MA distance
    ma_10 = out["Close"].rolling(10).mean()
    ma_30 = out["Close"].rolling(30).mean()
    out["ma10_dist"] = (out["Close"] - ma_10) / (ma_10 + 1e-12)
    out["ma30_dist"] = (out["Close"] - ma_30) / (ma_30 + 1e-12)

    # Range proxy
    if {"High", "Low"}.issubset(out.columns):
        out["hl_range"] = (out["High"] - out["Low"]) / (out["Close"] + 1e-12)

    # Volume change (may be spotty)
    if "Volume" in out.columns:
        out["vol_chg"] = np.log((out["Volume"] + 1.0) / (out["Volume"].shift(1) + 1.0))

    return out
