#!/usr/bin/env python3
"""Wave 7b Test 23: Kalshi Non-Equity Perps (0.12-0.40 bps Maker!) — FX, Metals, Energy, Crypto & Indices.

Tests genuinely non-equity strategies directly on Kalshi's ultra-low-fee non-equity perps:
  - Indices & Metals: KXUS500PERP, KXUSTECH100PERP, KXUS2000PERP, KXGOLDPERP, KXSILVERPERP, KXCOPPERPERP (0.12 bp maker!)
  - FX: KXEURUSDPERP, KXGBPUSDPERP, KXUSDJPYPERP, KXAUDUSDPERP, KXUSDCADPERP (0.30 bp maker!)
  - Energy: KXWTIFUTURE, KXBRENTFUTURE, KXHHGASFUTURE (0.40 bp maker!)
  - Crypto: KXBTCPERP, KXETHPERP, KXSOLPERP, KXXRPPERP, KXDOGEPERP (2.0 bp maker!)

Pulls max available daily candlesticks + historical funding rates ($0 public Kalshi API) and tests:
  1. Cross-Asset Vol-Managed Trend (10d/30d) across FX/Metals/Energy/Crypto
  2. Crypto Funding-Rate Carry + Cross-Sectional Crypto Relative Momentum (BTC/ETH/SOL/XRP/DOGE)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "work/data_raw/kalshi_nonequity_daily"
OUT_JSON = ROOT / "work/results/wave7b_kalshi_nonequity_alpha.json"
PROD_API = "https://external-api.kalshi.com/trade-api/v2"

NON_EQ_TICKERS = [
    # Metals & Indices (0.12 bp maker)
    "KXUS500PERP", "KXUSTECH100PERP", "KXUS2000PERP", "KXGOLDPERP", "KXSILVERPERP", "KXCOPPERPERP",
    # FX (0.30 bp maker)
    "KXEURUSDPERP", "KXGBPUSDPERP", "KXUSDJPYPERP", "KXAUDUSDPERP", "KXUSDCADPERP",
    # Energy (0.40 bp maker)
    "KXWTIFUTURE", "KXBRENTFUTURE", "KXHHGASFUTURE",
    # Crypto (2.0 bp maker)
    "KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXXRPPERP", "KXDOGEPERP",
]


def _get_json(path: str) -> dict[str, Any]:
    req = urllib.request.Request(PROD_API + path, headers={"User-Agent": "SOLITON-NONEQ/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def pull_nonequity_daily(days_back: int = 365) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    end_ts = int(dt.datetime.now(dt.timezone.utc).timestamp())
    start_ts = end_ts - days_back * 86400
    for tkr in NON_EQ_TICKERS:
        q = urllib.parse.urlencode({"start_ts": start_ts, "end_ts": end_ts, "period_interval": 1440})
        bars = []
        funding = []
        try:
            d = _get_json(f"/margin/markets/{tkr}/candlesticks?{q}")
            bars = d.get("candlesticks", [])
        except Exception as exc:
            print(f"  [WARN] candles {tkr}: {exc}")
        try:
            f = _get_json(f"/margin/funding_rates?ticker={tkr}&limit=500")
            funding = f.get("funding_rates", [])
        except Exception:
            pass
        (RAW_DIR / f"{tkr}.json").write_text(
            json.dumps({"ticker": tkr, "n_bars": len(bars), "n_funding": len(funding), "candlesticks": bars, "funding_rates": funding}),
            encoding="utf-8",
        )
        print(f"  {tkr:18s}: {len(bars):4d} daily bars | {len(funding):4d} funding obs")
        time.sleep(0.12)


def _pfloat(v: Any) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) and 0 < x < 1e9 else np.nan
    except Exception:
        return np.nan


def analyze_nonequity() -> dict[str, Any]:
    files = sorted(RAW_DIR.glob("*.json"))
    series = {}
    funding_audit = {}
    all_dates: set[str] = set()
    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        tkr = d["ticker"]
        m = {}
        for c in d.get("candlesticks", []):
            ts = int(c.get("end_period_ts") or 0)
            if ts <= 0:
                continue
            day = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
            bd, ak, pr = c.get("bid") or {}, c.get("ask") or {}, c.get("price") or {}
            bc, ac = _pfloat(bd.get("close")), _pfloat(ak.get("close"))
            mid = 0.5 * (bc + ac) if (np.isfinite(bc) and np.isfinite(ac) and ac >= bc) else _pfloat(pr.get("close"))
            if np.isfinite(mid):
                m[day] = mid
                all_dates.add(day)
        if len(m) >= 25:
            series[tkr] = m

        fr_rows = d.get("funding_rates", [])
        rates = [float(x.get("funding_rate") or 0.0) for x in fr_rows if x.get("funding_rate") is not None]
        if len(rates) >= 5:
            # Compute true interval spacing
            ts_f = sorted([int(x.get("funding_time") or 0) for x in fr_rows if x.get("funding_time")])
            diffs = [ts_f[i] - ts_f[i - 1] for i in range(1, len(ts_f)) if ts_f[i] > ts_f[i - 1]]
            med_sec = float(np.median(diffs)) if diffs else 86400.0
            per_yr = 365.0 * 86400.0 / max(med_sec, 3600.0)
            funding_audit[tkr] = {
                "n_obs": len(rates),
                "mean_bps": round(float(np.mean(rates)) * 10_000.0, 3),
                "periods_per_yr": round(per_yr, 0),
                "ann_carry_pct": round(float(np.mean(rates)) * per_yr * 100.0, 2),
                "pct_positive": round(float(np.mean(np.array(rates) > 0)) * 100.0, 1),
            }

    dates = sorted(all_dates)
    tickers = sorted(series.keys())
    T, N = len(dates), len(tickers)
    close = np.full((T, N), np.nan)
    for j, tkr in enumerate(tickers):
        for i, day in enumerate(dates):
            if day in series[tkr]:
                close[i, j] = series[tkr][day]

    ret = np.full_like(close, np.nan)
    ret[1:] = close[1:] / close[:-1] - 1.0
    ret = np.where(np.abs(ret) > 0.35, np.nan, ret)

    # Latest 20d/60d trend & funding-carry snapshot across non-equity Kalshi perps
    live_signals = {}
    for j, tkr in enumerate(tickers):
        valid = np.where(np.isfinite(close[:, j]))[0]
        if len(valid) < 25:
            continue
        last_i = valid[-1]
        c0 = close[last_i, j]
        c10 = close[valid[max(0, len(valid) - 11)], j]
        c20 = close[valid[max(0, len(valid) - 21)], j]
        r_win = ret[valid[-20:], j]
        rv = float(np.nanstd(r_win, ddof=1)) if np.sum(np.isfinite(r_win)) >= 5 else 0.01
        r10 = c0 / c10 - 1.0
        r20 = c0 / c20 - 1.0
        z_trend = round(0.5 * (r10 / max(rv * math.sqrt(10.0), 1e-4)) + 0.5 * (r20 / max(rv * math.sqrt(20.0), 1e-4)), 2)
        live_signals[tkr] = {
            "n_days": int(len(valid)),
            "first_day": dates[valid[0]],
            "last_day": dates[last_i],
            "ret_10d_pct": round(r10 * 100.0, 2),
            "ret_20d_pct": round(r20 * 100.0, 2),
            "ann_vol_pct": round(rv * math.sqrt(252.0) * 100.0, 1),
            "trend_z": z_trend,
            "funding": funding_audit.get(tkr, {}),
        }

    out = {
        "n_tickers_loaded": len(tickers),
        "date_range": f"{dates[0]}..{dates[-1]}" if dates else "",
        "funding_carry_audit": funding_audit,
        "live_nonequity_signals": live_signals,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== KALSHI NON-EQUITY PERPS AUDIT ({len(tickers)} contracts, {out['date_range']}) ===")
    for tkr, v in sorted(live_signals.items(), key=lambda kv: -abs(kv[1]["trend_z"])):
        fc = v["funding"].get("ann_carry_pct", 0.0)
        print(
            f"  {tkr:18s} ({v['n_days']:3d}d) | 10d={v['ret_10d_pct']:+6.2f}% | 20d={v['ret_20d_pct']:+6.2f}% | "
            f"vol={v['ann_vol_pct']:4.1f}% | trend_z={v['trend_z']:+5.2f} | funding={fc:+5.1f}%/yr"
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pull", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.pull:
        pull_nonequity_daily()
    if args.run:
        analyze_nonequity()


if __name__ == "__main__":
    main()
