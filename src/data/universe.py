import io
import json
import logging

import pandas as pd
import requests

from config import DATA_DIR

logger = logging.getLogger(__name__)

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; quant-test)"}


def _fetch_wiki_tables():
    resp = requests.get(WIKI_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return pd.read_html(io.StringIO(resp.text))


def _to_yf_symbol(sym: str) -> str:
    return sym.strip().replace(".", "-").replace("\n", "")


def fetch_current_constituents(use_cache: bool = True) -> pd.DataFrame:
    cache_path = DATA_DIR / "sp500_current.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    tables = _fetch_wiki_tables()
    current = tables[0].copy()
    current.columns = [str(c).strip() for c in current.columns]
    current = current.rename(
        columns={
            "Symbol": "ticker",
            "Security": "name",
            "GICS Sector": "sector",
            "Date added": "date_added",
        }
    )
    current["ticker"] = current["ticker"].map(_to_yf_symbol)
    current["date_added"] = pd.to_datetime(current["date_added"], errors="coerce")
    current = current[["ticker", "name", "sector", "date_added"]]
    current.to_parquet(cache_path)
    return current


def fetch_historical_changes(use_cache: bool = True) -> pd.DataFrame:
    cache_path = DATA_DIR / "sp500_changes.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    tables = _fetch_wiki_tables()
    changes = tables[1].copy()
    rename_map = {
        ("Effective Date", "Effective Date"): "date",
        ("Added", "Ticker"): "added_ticker",
        ("Added", "Security"): "added_name",
        ("Removed", "Ticker"): "removed_ticker",
        ("Removed", "Security"): "removed_name",
        ("Reason", "Reason"): "reason",
    }
    changes.columns = [
        rename_map.get(col, "_".join(str(x) for x in col)) for col in changes.columns
    ]
    keep = [c for c in ["date", "added_ticker", "removed_ticker", "reason"] if c in changes.columns]
    changes = changes[keep]
    changes["date"] = pd.to_datetime(changes["date"], errors="coerce")
    for c in ("added_ticker", "removed_ticker"):
        if c in changes.columns:
            changes[c] = changes[c].apply(
                lambda x: _to_yf_symbol(x) if isinstance(x, str) and x.strip() else None
            )
    changes = changes.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    changes.to_parquet(cache_path)
    return changes


def all_known_tickers(current: pd.DataFrame, changes: pd.DataFrame) -> list:
    tickers = set(current["ticker"].tolist())
    tickers |= set(changes["added_ticker"].dropna().tolist())
    tickers |= set(changes["removed_ticker"].dropna().tolist())
    return sorted(tickers)


def reconstruct_membership_breakpoints(current: pd.DataFrame, changes: pd.DataFrame):
    membership = set(current["ticker"].tolist())
    breakpoints = [(pd.Timestamp.today().normalize(), frozenset(membership))]

    for row in changes.sort_values("date", ascending=False).itertuples():
        added = getattr(row, "added_ticker", None)
        removed = getattr(row, "removed_ticker", None)
        if isinstance(added, str) and added in membership:
            membership.discard(added)
        if isinstance(removed, str):
            membership.add(removed)
        breakpoints.append((row.date, frozenset(membership)))

    breakpoints.sort(key=lambda x: x[0])
    return breakpoints


def membership_on_date(breakpoints, date) -> frozenset:
    date = pd.Timestamp(date)
    active = breakpoints[0][1]
    for bp_date, members in breakpoints:
        if bp_date <= date:
            active = members
        else:
            break
    return active


def build_monthly_membership_panel(breakpoints, start: str, end: str = None) -> pd.DataFrame:
    all_tickers = sorted(set().union(*[m for _, m in breakpoints]))
    months = pd.date_range(start, end or pd.Timestamp.today(), freq="MS")
    panel = pd.DataFrame(False, index=months, columns=all_tickers)
    for dt in months:
        members = membership_on_date(breakpoints, dt)
        panel.loc[dt, list(members)] = True
    return panel


def daily_membership_mask(panel: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    return panel.reindex(index, method="ffill").fillna(False)


def survivorship_bias_summary(current: pd.DataFrame, panel: pd.DataFrame) -> dict:
    current_set = set(current["ticker"].tolist())
    ever_set = set(panel.columns.tolist())
    delisted_or_removed = ever_set - current_set
    first_month_count = int(panel.iloc[0].sum())
    last_month_count = int(panel.iloc[-1].sum())
    avg_monthly_count = float(panel.sum(axis=1).mean())
    return {
        "n_tickers_current_list": len(current_set),
        "n_tickers_ever_in_universe": len(ever_set),
        "n_tickers_removed_or_delisted": len(delisted_or_removed),
        "pct_universe_survivorship_gap": round(100 * len(delisted_or_removed) / len(ever_set), 2),
        "members_first_period": first_month_count,
        "members_last_period": last_month_count,
        "avg_members_per_month": round(avg_monthly_count, 1),
    }


def load_universe(start: str, end: str = None, use_cache: bool = True):
    current = fetch_current_constituents(use_cache=use_cache)
    changes = fetch_historical_changes(use_cache=use_cache)
    breakpoints = reconstruct_membership_breakpoints(current, changes)
    panel = build_monthly_membership_panel(breakpoints, start, end)
    bias = survivorship_bias_summary(current, panel)
    tickers = all_known_tickers(current, changes)
    return {
        "current": current,
        "changes": changes,
        "breakpoints": breakpoints,
        "monthly_panel": panel,
        "survivorship_bias": bias,
        "all_tickers": tickers,
    }


if __name__ == "__main__":
    info = load_universe("2008-01-01")
    print(json.dumps(info["survivorship_bias"], indent=2))
    print(f"Total tickers ever in universe: {len(info['all_tickers'])}")
