import numpy as np
import pandas as pd

FEATURES = [
    "ret_1d_z",
    "ret_5d_z",
    "ret_20d_z",
    "vol_20d_z",
    "ma_ratio_z",
    "rsi_14_z",
]


def _rolling_z(series: pd.Series, window: int = 60) -> pd.Series:
    mean = series.rolling(window).mean()
    std = series.rolling(window).std().replace(0.0, np.nan)
    return ((series - mean) / std).clip(-5.0, 5.0)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"].astype(float)
    ret = close.pct_change()

    ret_1d = ret
    ret_5d = close.pct_change(5)
    ret_20d = close.pct_change(20)
    vol_20d = ret.rolling(20).std()

    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    # Keep raw ma_ratio untouched for market.py's MA 5/20 benchmark
    out["ma_ratio"] = (ma5 / ma20) - 1.0

    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(100.0)

    out["ret_1d_z"] = _rolling_z(ret_1d)
    out["ret_5d_z"] = _rolling_z(ret_5d)
    out["ret_20d_z"] = _rolling_z(ret_20d)
    out["vol_20d_z"] = _rolling_z(vol_20d)
    out["ma_ratio_z"] = _rolling_z(out["ma_ratio"])
    out["rsi_14_z"] = _rolling_z(rsi)

    return out.dropna()
