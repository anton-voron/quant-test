import json
import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

from config import DATA_DIR

logger = logging.getLogger(__name__)

PRICE_DIR = DATA_DIR / "prices"
MISSING_PATH = PRICE_DIR / "_missing.json"

REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
MAX_ABS_DAILY_RETURN = 10.0


def _cache_path(ticker: str) -> Path:
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    return PRICE_DIR / f"{ticker}.parquet"


def _load_cache(ticker: str) -> pd.DataFrame:
    p = _cache_path(ticker)
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame(columns=REQUIRED_COLS)


def _load_missing() -> set:
    if MISSING_PATH.exists():
        return set(json.loads(MISSING_PATH.read_text()))
    return set()


def _save_missing(missing: set) -> None:
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    MISSING_PATH.write_text(json.dumps(sorted(missing)))


def _has_bad_ticks(df: pd.DataFrame) -> bool:
    return bool((df["close"].pct_change().abs() > MAX_ABS_DAILY_RETURN).any())


def _normalize_download(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    df = df.rename(columns={"adj close": "close"})
    df = df[[c for c in REQUIRED_COLS if c in df.columns]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.dropna(how="all")


def download_batch(
    tickers: list, start: str, end: str = None, batch_size: int = 40, pause: float = 1.0
) -> dict:
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    results = {}
    batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]
    for batch in tqdm(batches, desc="downloading price batches"):
        try:
            data = yf.download(
                batch,
                start=start,
                end=end,
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as exc:
            logger.warning("batch download failed %s: %s", batch, exc)
            continue

        for t in batch:
            try:
                sub = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                sub = _normalize_download(sub)
                if not sub.empty:
                    results[t] = sub
            except Exception:
                continue
        time.sleep(pause)
    return results


def get_prices(
    tickers: list,
    start: str,
    end: str = None,
    use_cache: bool = True,
    refresh: bool = False,
    batch_size: int = 40,
) -> dict:
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    if refresh:
        known_missing = _load_missing()
        to_fetch = [t for t in tickers if t not in known_missing]
        out = download_batch(to_fetch, start, end, batch_size=batch_size) if to_fetch else {}
        for t, df in out.items():
            df.to_parquet(_cache_path(t))
        newly_missing = set(to_fetch) - set(out.keys())
        if newly_missing:
            _save_missing(known_missing | newly_missing)
    else:
        out = {}
        if use_cache:
            for t in tickers:
                if _cache_path(t).exists():
                    out[t] = _load_cache(t)

    out = {t: df.loc[(df.index >= start_ts) & (df.index <= end_ts)] for t, df in out.items()}
    min_rows = 60
    out = {t: df for t, df in out.items() if len(df) >= min_rows}

    bad_ticks = [t for t, df in out.items() if _has_bad_ticks(df)]
    if bad_ticks:
        logger.warning(
            "dropping %d ticker(s) with implausible >%.0f%% single-day moves (bad vendor data): %s",
            len(bad_ticks),
            MAX_ABS_DAILY_RETURN * 100,
            bad_ticks,
        )
        out = {t: df for t, df in out.items() if t not in bad_ticks}

    return out


def get_benchmark(
    ticker: str, start: str, end: str = None, use_cache: bool = True, refresh: bool = False
) -> pd.DataFrame:
    return get_prices([ticker], start, end, use_cache=use_cache, refresh=refresh).get(
        ticker, pd.DataFrame()
    )
