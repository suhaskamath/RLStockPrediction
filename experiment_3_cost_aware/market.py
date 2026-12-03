"""Daily data, causal state construction and a binary-position, next-open simulator."""
from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_1_baseline.src.data import FEATURES, add_features

CAPITAL = 10_000.0
TRAIN_START, TRAIN_END, VAL_END = "2005-01-01", "2017-12-31", "2019-12-31"
PERIODS = {"2020-24": ("2020-01-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}
TICKERS = ("SPY", "AAPL", "MSFT", "AMZN", "TSLA")
BASE_FEE = 0.001


def midnight(day):
    return int(datetime.combine(date.fromisoformat(day), datetime.min.time(), timezone.utc).timestamp())


def quotes(ticker, start, end_exclusive, cache):
    """Fetch once. Adjust all OHLC using the vendor's adjusted-close / close ratio."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{ticker}_{start}_{end_exclusive}.csv"
    if not path.exists():
        params = urlencode(dict(period1=midnight(start), period2=midnight(end_exclusive),
                                interval="1d", events="history", includeAdjustedClose="true"))
        endpoint = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker, safe='')}?{params}"
        req = Request(endpoint, headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=35) as response:
                    chart = json.load(response)["chart"]
                break
            except (HTTPError, URLError, TimeoutError) as error:
                if attempt == 2:
                    raise RuntimeError(f"Could not download {ticker}. Expected cache file: {path}") from error
                time.sleep(1 + attempt)
        if chart.get("error") or not chart.get("result"):
            raise ValueError(f"No daily quotes for {ticker}: {chart.get('error')}")
        result = chart["result"][0]
        idx = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
        daily = pd.DataFrame(result["indicators"]["quote"][0], index=idx.tz_localize(None).normalize())
        adjustment = np.asarray(result["indicators"]["adjclose"][0]["adjclose"], float) / daily["close"]
        raw = daily[["open", "high", "low", "close"]].mul(adjustment, axis=0)
        raw["volume"] = daily["volume"]
        raw.columns = ["Open", "High", "Low", "Close", "Volume"]
        raw.index.name = "Date"
        validate(raw, ticker)
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".csv", delete=False, mode="w") as f:
            raw.to_csv(f)
        Path(f.name).replace(path)
    raw = pd.read_csv(path, index_col="Date", parse_dates=True)
    validate(raw, ticker)
    return raw


def validate(raw, ticker):
    if raw.empty or not raw.index.is_monotonic_increasing or not raw.index.is_unique:
        raise ValueError(f"Invalid or unordered price history for {ticker}")
    if not np.isfinite(raw.to_numpy()).all() or (raw <= 0).any().any():
        raise ValueError(f"Incomplete or nonpositive OHLCV observation for {ticker}")


def fingerprint(raw):
    return hashlib.sha256(raw.to_csv(float_format="%.12g").encode()).hexdigest()


@dataclass
class Period:
    days: pd.DatetimeIndex
    x: np.ndarray
    next_x: np.ndarray
    gap: np.ndarray
    intraday: np.ndarray
    trend: np.ndarray


def period(frame, start, end):
    # Split on the date the return is earned. The first signal uses the prior close.
    dates = frame.index[1:]
    keep = (dates >= start) & (dates <= end)
    if not keep.any():
        raise ValueError(f"No history in {start} through {end}")
    x = frame[FEATURES].to_numpy(dtype=np.float32)
    close = frame["Close"].to_numpy()
    opening = frame["Open"].to_numpy()[1:]
    return Period(dates[keep], x[:-1][keep], x[1:][keep],
                  np.log(opening / close[:-1])[keep], np.log(close[1:] / opening)[keep],
                  frame["ma_ratio"].to_numpy()[:-1][keep] > 0)


def log_fees(cost):
    if not 0 <= cost < 1:
        raise ValueError("Per-side cost must be in [0, 1).")
    return np.array([[0.0, -np.log1p(cost)], [np.log1p(-cost), 0.0]])


def run_policy(market, target_by_position, cost):
    """Start in cash. Mark to the last close, with no forced sale at the boundary."""
    choices = np.asarray(target_by_position)
    if choices.shape != (len(market.days), 2) or not np.isin(choices, [0, 1]).all():
        raise ValueError("Expected a cash/stock target for each date and each current position.")
    old = np.empty(len(choices), dtype=np.int8)
    new = np.empty_like(old)
    position = 0
    for i, row in enumerate(choices):
        old[i] = position
        position = row[position]
        new[i] = position
    trade = new - old
    log_growth = old * market.gap + new * market.intraday + log_fees(cost)[old, new]
    equity = CAPITAL * np.exp(np.cumsum(log_growth))
    at_open = np.r_[CAPITAL, equity[:-1]] * np.exp(old * market.gap)
    notional = np.where(trade == 1, at_open / (1 + cost), np.where(trade == -1, at_open, 0))
    return pd.DataFrame({"net_return": np.expm1(log_growth), "equity": equity, "position": new,
                         "trade": trade, "fee_usd": cost * notional,
                         "turnover": notional / at_open}, index=market.days.rename("date"))


def baselines(market, seed):
    n = len(market.days)
    if seed is None:
        return {"Buy and hold": np.ones((n, 2), dtype=np.int8),
                "MA 5/20": np.repeat(market.trend[:, None], 2, axis=1).astype(np.int8)}
    # Uniform hold / buy / sell as in the report. A redundant order is a hold.
    action = np.random.default_rng(seed).integers(0, 3, n)
    return {"Random": np.column_stack([action == 1, action != 2]).astype(np.int8)}


def sharpe(returns):
    r = np.asarray(returns)
    sd = r.std(ddof=1) if r.size > 1 else 0.0
    return float(np.sqrt(252) * r.mean() / sd) if sd > 1e-12 else 0.0


def metrics(path):
    equity = np.r_[CAPITAL, path.equity.values]
    return dict(total_return=equity[-1] / CAPITAL - 1, sharpe=sharpe(path.net_return),
                ann_vol=path.net_return.std(ddof=1) * np.sqrt(252),
                max_drawdown=float(np.min(equity / np.maximum.accumulate(equity) - 1)),
                trades=int(path.trade.ne(0).sum()), fees_usd=path.fee_usd.sum(),
                turnover=path.turnover.sum(), exposure=path.position.mean())
