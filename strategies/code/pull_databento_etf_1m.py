#!/usr/bin/env python3
"""Pull $0.00 Databento EQUS.MINI ohlcv-1m bars (2023-03-28..2026-12-08) for 24 liquid US ETFs.

Strict E1.2 Compliance:
  - Always calls metadata.get_cost() BEFORE downloading.
  - Aborts immediately if estimated cost > --max-cost-usd (default $0.00) or forbidden ID touched.
  - Saves raw .dbn.zst + SHA-256 receipt under gitignored work/databento/.
  - Also parses into a fast compressed NPZ (open/high/low/close/vol at key intraday checkpoints:
    09:35, 10:00, 12:00, 15:15, 15:30, 15:50, 15:55, 16:00 ET + intraday realized vol)
    strictly under gitignored work/data_clean/etf_intraday_checkpoints_v1.npz.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import databento as db
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.module1_ingestion import sha256_file  # noqa: E402
from execution.venue_setup_check import load_work_env  # noqa: E402
from strategies.code.databento_pull_plan import assert_not_forbidden_databento_target  # noqa: E402

ET_TZ = ZoneInfo("America/New_York")
RAW_DBN = ROOT / "work/databento/etf_24_1m_equs.dbn.zst"
RECEIPT_JSON = ROOT / "work/databento/etf_24_1m_equs.receipt.json"
OUT_NPZ = ROOT / "work/data_clean/etf_intraday_checkpoints_v1.npz"

ETF_24 = [
    # Broad Equity Indices
    "SPY", "QQQ", "IWM", "DIA",
    # US Sector & Thematic ETFs
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "SMH", "IGV", "IBB", "KRE",
    # Fixed Income, Credit, Commodities, International
    "TLT", "IEF", "HYG", "LQD", "GLD", "SLV", "USO", "EEM",
]

# Key ET minute-of-day checkpoints (HH*60 + MM) for zero-lookahead intraday/overnight signals
CHECKPOINTS = {
    "p_0931": 9 * 60 + 31,
    "p_0935": 9 * 60 + 35,
    "p_1000": 10 * 60 + 0,
    "p_1030": 10 * 60 + 30,
    "p_1200": 12 * 60 + 0,
    "p_1515": 15 * 60 + 15,
    "p_1530": 15 * 60 + 30,
    "p_1550": 15 * 60 + 50,
    "p_1555": 15 * 60 + 55,
    "p_1559": 15 * 60 + 59,
}


def download_etf_1m(max_cost_usd: float = 0.0) -> None:
    load_work_env()
    key = os.environ.get("DATABENTO_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DATABENTO_API_KEY missing in environment or work/.env")
    client = db.Historical(key=key)

    dataset = "EQUS.MINI"
    schema = "ohlcv-1m"
    start = "2023-03-28"
    end = "2026-12-08"
    assert_not_forbidden_databento_target(dataset)

    cost = float(
        client.metadata.get_cost(
            dataset=dataset,
            schema=schema,
            symbols=ETF_24,
            stype_in="raw_symbol",
            start=start,
            end=end,
        )
    )
    print(f"[E1.2] Estimated cost for {len(ETF_24)} ETFs {dataset} {schema} ({start}..{end}): ${cost:.4f}")
    if cost > max_cost_usd + 1e-9:
        raise RuntimeError(f"Aborted: cost ${cost:.4f} exceeds cap ${max_cost_usd:.4f}")

    RAW_DBN.parent.mkdir(parents=True, exist_ok=True)
    client.timeseries.get_range(
        dataset=dataset,
        schema=schema,
        symbols=ETF_24,
        stype_in="raw_symbol",
        start=start,
        end=end,
        path=str(RAW_DBN),
    )
    digest = sha256_file(RAW_DBN)
    receipt = {
        "filename": RAW_DBN.name,
        "dataset": dataset,
        "schema": schema,
        "symbols": ETF_24,
        "start": start,
        "end": end,
        "estimated_cost_usd": cost,
        "bytes": RAW_DBN.stat().st_size,
        "sha256": digest,
        "pulled_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    RECEIPT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Downloaded {RAW_DBN.name} ({RAW_DBN.stat().st_size / 1e6:.1f} MB) | sha256={digest[:16]}...")


def build_checkpoints() -> None:
    if not RAW_DBN.exists():
        raise FileNotFoundError(f"Missing {RAW_DBN}; run --download first.")
    print(f"Parsing {RAW_DBN.name} into ET intraday checkpoint panel ...")
    store = db.DBNStore.from_file(str(RAW_DBN))
    df = store.to_df().reset_index()
    ts_col = "ts_event" if "ts_event" in df.columns else df.columns[0]
    if "symbol" not in df.columns or df["symbol"].isna().all():
        # Map via symbology if needed
        raise RuntimeError("Symbol column missing in ETF 1m DBN!")

    ts_et = pd.to_datetime(df[ts_col], utc=True).dt.tz_convert(ET_TZ)
    df["date"] = ts_et.dt.strftime("%Y-%m-%d")
    df["hm"] = ts_et.dt.hour * 60 + ts_et.dt.minute
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    # Keep RTH bars 09:30..16:00 ET
    df = df[(df["hm"] >= 570) & (df["hm"] <= 960) & (df["close"] > 0.0)].copy()

    dates = sorted(df["date"].unique().tolist())
    # Drop any half-day or sparse day with < 20 ETFs
    d_cnt = df.groupby("date")["symbol"].nunique()
    dates = sorted(d_cnt[d_cnt >= 20].index.tolist())
    syms = sorted([s for s in ETF_24 if s in set(df["symbol"].unique())])

    T, N = len(dates), len(syms)
    d_map = {d: i for i, d in enumerate(dates)}
    s_map = {s: j for j, s in enumerate(syms)}

    df = df[df["date"].isin(d_map) & df["symbol"].isin(s_map)].copy()
    df = df.sort_values(["symbol", "date", "hm"])

    arrays: dict[str, np.ndarray] = {k: np.full((T, N), np.nan, dtype=np.float64) for k in CHECKPOINTS}
    rth_rv = np.full((T, N), np.nan, dtype=np.float64)
    rth_dvol = np.full((T, N), np.nan, dtype=np.float64)

    # Extract exact last close <= checkpoint minute (no lookahead!) + daily RTH realized vol
    for (sym, d_str), grp in df.groupby(["symbol", "date"], sort=False):
        i = d_map[d_str]
        j = s_map[sym]
        hm_v = grp["hm"].to_numpy()
        cl_v = grp["close"].to_numpy()
        vo_v = grp["volume"].to_numpy()

        for cname, target_hm in CHECKPOINTS.items():
            # Last bar at or before target_hm (strictly causal!)
            pos = int(np.searchsorted(hm_v, target_hm, side="right")) - 1
            if pos >= 0 and (target_hm - hm_v[pos]) <= 15:
                arrays[cname][i, j] = cl_v[pos]

        # Realized intraday 5-min volatility proxy (using every 5th 1-min bar)
        if len(cl_v) >= 30:
            sub = cl_v[::5]
            lr = np.diff(np.log(sub))
            rth_rv[i, j] = float(np.sqrt(np.sum(lr * lr)))
        rth_dvol[i, j] = float(np.sum(cl_v * vo_v))

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        dates=np.array(dates, dtype="U10"),
        symbols=np.array(syms, dtype="U10"),
        rth_rv=rth_rv,
        rth_dvol=rth_dvol,
        **arrays,
    )
    cov_1555 = float(np.isfinite(arrays["p_1555"]).mean() * 100.0)
    cov_0935 = float(np.isfinite(arrays["p_0935"]).mean() * 100.0)
    print(f"Built {OUT_NPZ.name}: T={T} days ({dates[0]}..{dates[-1]}) x N={N} ETFs | 09:35 cov={cov_0935:.1f}%, 15:55 cov={cov_1555:.1f}%")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--build", action="store_true")
    p.add_argument("--max-cost-usd", type=float, default=0.0)
    args = p.parse_args()
    if args.download:
        download_etf_1m(max_cost_usd=args.max_cost_usd)
    if args.build:
        build_checkpoints()


if __name__ == "__main__":
    main()
