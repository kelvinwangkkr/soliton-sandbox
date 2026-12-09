#!/usr/bin/env python3
"""Wave 4b Stress Test: 60-Day Hourly Cross-Sectional Alpha Across Top 25 Liquid Kalshi Single-Stock Perps.

Rigorously tests whether the Wave 4 7-day Semi/Tech 180m/120m Peer Momentum winner (+13.1 OOS SR)
survives when scaled to:
  - 60 full days of real Kalshi Perpetuals hourly candlesticks (public $0 API)
  - Top 25 most liquid single-stock perps (by 24h notional volume)
  - Strict chronological 60% IS -> 40% untouched OOS
  - Bitwise zero-leakage perturbation audit (E3.1)
  - Realistic fee tiers: 5 bps (Tier 0 maker), 2 bps (mid-tier), 12 bps (taker), plus 2x stress (10 bps).

Two-stage CLI:
  --pull : Downloads 60-day 60-min candlesticks ($0 public API) into work/data_raw/kalshi_mm_60d/
  --run  : Runs local IS->OOS backtests & writes work/results/kalshi_intraday_60d_results.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCAN_PATH = ROOT / "work/results/kalshi_perps_live_scan.json"
OUT_DIR = ROOT / "work/data_raw/kalshi_mm_60d"
OUT_JSON = ROOT / "work/results/kalshi_intraday_60d_results.json"
PROD_API = "https://external-api.kalshi.com/trade-api/v2"


def _get_json(path: str) -> dict[str, Any]:
    req = urllib.request.Request(PROD_API + path, headers={"User-Agent": "SOLITON-ALPHA/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _pfloat(v: Any, default: float = np.nan) -> float:
    if v is None or v == "":
        return default
    try:
        x = float(v)
        return x if np.isfinite(x) and 0 < x < 1e9 else default
    except (TypeError, ValueError):
        return default


def pull_60d_hourly(top_n: int = 25, days_back: int = 60) -> list[str]:
    if not SCAN_PATH.exists():
        raise FileNotFoundError(f"Missing {SCAN_PATH}")
    scan = json.loads(SCAN_PATH.read_text(encoding="utf-8"))
    eq_mkts = [m for m in scan.get("markets", []) if str(m.get("asset_class", "")).lower() == "equities"]
    eq_mkts.sort(key=lambda m: float(m.get("vol_24h_usd") or 0.0), reverse=True)
    # Include top N liquid equities plus core semi/tech names
    selected = [m["ticker"] for m in eq_mkts[:top_n]]
    for must_have in ("KXNVDAPERP", "KXAMDPERP", "KXMUPERP", "KXMETAPERP", "KXTSLAPERP", "KXPLTRPERP", "KXMSFTPERP", "KXAAPLPERP"):
        if must_have not in selected and any(m["ticker"] == must_have for m in eq_mkts):
            selected.append(must_have)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    end_ts = int(dt.datetime.now(dt.timezone.utc).timestamp())
    start_ts = end_ts - days_back * 86400
    chunk_sec = 20 * 86400

    pulled = []
    for tkr in selected:
        all_c: dict[int, dict[str, Any]] = {}
        cur = start_ts
        while cur < end_ts:
            nxt = min(cur + chunk_sec, end_ts)
            q = urllib.parse.urlencode({"start_ts": cur, "end_ts": nxt, "period_interval": 60})
            try:
                d = _get_json(f"/margin/markets/{tkr}/candlesticks?{q}")
                for c in d.get("candlesticks", []):
                    ts = int(c.get("end_period_ts") or c.get("ts") or 0)
                    if ts > 0:
                        all_c[ts] = c
            except urllib.error.HTTPError as e:
                print(f"  [WARN] {tkr} HTTP {e.code}")
                break
            cur = nxt
            time.sleep(0.10)
        bars = [all_c[k] for k in sorted(all_c.keys())]
        (OUT_DIR / f"{tkr}.json").write_text(
            json.dumps({"ticker": tkr, "period_interval_min": 60, "n_bars": len(bars), "candlesticks": bars}),
            encoding="utf-8",
        )
        print(f"  {tkr}: {len(bars)} hourly bars saved")
        if len(bars) >= 100:
            pulled.append(tkr)
    return pulled


def load_hourly_panel() -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(OUT_DIR.glob("KX*PERP.json"))
    if not files:
        raise FileNotFoundError(f"No hourly files in {OUT_DIR}; run --pull first.")
    raw_series: dict[str, dict[int, tuple[float, float]]] = {}
    all_ts: set[int] = set()
    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        tkr = d["ticker"]
        m: dict[int, tuple[float, float]] = {}
        for c in d.get("candlesticks", []):
            ts = int(c.get("end_period_ts") or 0)
            pr = c.get("price") or {}
            bd = c.get("bid") or {}
            ak = c.get("ask") or {}
            bc, ac = _pfloat(bd.get("close")), _pfloat(ak.get("close"))
            mid = 0.5 * (bc + ac) if (np.isfinite(bc) and np.isfinite(ac) and ac >= bc) else np.nan
            cl = _pfloat(pr.get("close"), mid)
            vol = _pfloat(c.get("volume"), 0.0)
            if not np.isfinite(vol):
                vol = 0.0
            if ts > 0 and np.isfinite(cl):
                m[ts] = (cl, vol)
                all_ts.add(ts)
        if len(m) >= 120:
            raw_series[tkr] = m

    tickers = sorted(raw_series.keys())
    ts_sorted = np.array(sorted(all_ts), dtype=np.int64)
    T, N = len(ts_sorted), len(tickers)
    close = np.full((T, N), np.nan, dtype=np.float64)
    vol = np.zeros((T, N), dtype=np.float64)
    ts_map = {int(ts): i for i, ts in enumerate(ts_sorted)}

    for j, tkr in enumerate(tickers):
        for ts, (cl, v) in raw_series[tkr].items():
            i = ts_map[ts]
            close[i, j] = cl
            vol[i, j] = v

    # Forward-fill small gaps only up to 4 hours; track genuine tradable bars
    active = np.isfinite(close)
    for j in range(N):
        last = np.nan
        gap = 0
        for i in range(T):
            if np.isfinite(close[i, j]):
                last = close[i, j]
                gap = 0
            elif np.isfinite(last) and gap < 4:
                close[i, j] = last
                gap += 1

    # Filter timestamps where at least 8 stocks have valid prices
    valid_t = np.sum(np.isfinite(close), axis=1) >= 8
    ts_sorted = ts_sorted[valid_t]
    close = close[valid_t]
    vol = vol[valid_t]
    active = active[valid_t]

    ret = np.full_like(close, np.nan)
    ret[1:] = close[1:] / close[:-1] - 1.0
    # Guard against stale-quote spike glitches (>25% in 1h)
    ret = np.where(np.abs(ret) > 0.25, np.nan, ret)
    return ts_sorted, tickers, close, ret, vol


def sim_xs_hourly(
    close: np.ndarray,
    ret: np.ndarray,
    *,
    start_i: int,
    end_i: int,
    lookback_h: int,
    rebal_h: int,
    sign: float,
    top_k: int,
    fee_bps: float,
    vol_norm: bool = True,
    gross_lev: float = 1.0,
) -> dict[str, Any]:
    """Strict causal cross-sectional L/S hourly simulator.
    Signal computed strictly at <= t using close[t] / close[t - lookback_h] - 1.
    Applied to return ret[t+1] (zero lookahead).
    """
    T, N = close.shape
    w = np.zeros(N, dtype=np.float64)
    fee_r = fee_bps / 10_000.0
    pnl_list = []
    n_rebals = 0
    total_to = 0.0

    for t in range(start_i, end_i - 1):
        # Decide rebalance strictly at bar t
        if (t - start_i) % rebal_h == 0 and t >= lookback_h + 24:
            past = close[t - lookback_h]
            cur = close[t]
            valid = np.isfinite(past) & np.isfinite(cur) & (past > 0) & (cur > 0)
            if int(np.sum(valid)) >= max(6, 2 * top_k):
                sig = np.where(valid, sign * (cur / past - 1.0), np.nan)
                if vol_norm:
                    rv = np.nanstd(ret[t - 24 : t + 1], axis=0)
                    rv = np.where(np.isfinite(rv) & (rv > 1e-4), rv, np.nan)
                    sig = sig / rv
                fin = np.where(np.isfinite(sig))[0]
                if len(fin) >= 2 * top_k:
                    order = fin[np.argsort(sig[fin])]
                    shorts = order[:top_k]
                    longs = order[-top_k:]
                    w_new = np.zeros(N, dtype=np.float64)
                    w_new[longs] = 0.5 * gross_lev / top_k
                    w_new[shorts] = -0.5 * gross_lev / top_k
                    to = float(np.sum(np.abs(w_new - w)))
                    w = w_new
                    total_to += to
                    n_rebals += 1
                    cost = to * fee_r
                else:
                    cost = 0.0
            else:
                cost = 0.0
        else:
            cost = 0.0

        r_next = np.where(np.isfinite(ret[t + 1]), ret[t + 1], 0.0)
        bar_pnl = float(np.dot(w, r_next)) - cost
        pnl_list.append(bar_pnl)

    r_arr = np.array(pnl_list, dtype=np.float64)
    eq = np.cumprod(1.0 + r_arr)
    tot_ret = float(eq[-1] - 1.0) if len(eq) else 0.0
    sd = float(np.std(r_arr, ddof=1)) if len(r_arr) > 2 else 0.0
    # Annualize using actual active hourly bars (~6,500 trading-ish hours/yr on 24/5 Kalshi equities)
    ann_factor = math.sqrt(24.0 * 252.0)
    sr = (float(np.mean(r_arr)) / sd * ann_factor) if sd > 1e-10 else 0.0
    peak = np.maximum.accumulate(eq) if len(eq) else np.array([1.0])
    mdd = float(np.min(eq / np.maximum(peak, 1e-9) - 1.0)) if len(eq) else 0.0
    return {
        "sharpe": round(sr, 2),
        "ret_pct": round(tot_ret * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "n_bars": len(r_arr),
        "n_rebals": n_rebals,
        "total_turnover": round(total_to, 2),
    }


def run_backtest() -> dict[str, Any]:
    ts, tickers, close, ret, vol = load_hourly_panel()
    T, N = close.shape
    split = int(T * 0.60)
    t0 = dt.datetime.fromtimestamp(int(ts[0]), tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    tsplit = dt.datetime.fromtimestamp(int(ts[split]), tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    t1 = dt.datetime.fromtimestamp(int(ts[-1]), tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    print(f"Loaded 60d hourly Kalshi panel: T={T} bars ({t0} .. {t1}) x N={N} equities | IS/OOS split @ {tsplit}")

    # Grid search strictly on IS (start=max(48, lookback+24) .. split), evaluate frozen winner on OOS (split .. T)
    grid = []
    for lb in (3, 6, 12, 24, 48, 72):
        for reb in (2, 4, 8, 12, 24):
            for sign, mode in ((1.0, "Momentum"), (-1.0, "Reversal")):
                for top_k in (3, 5):
                    for vn in (True, False):
                        is_res = sim_xs_hourly(
                            close, ret, start_i=max(48, lb + 24), end_i=split,
                            lookback_h=lb, rebal_h=reb, sign=sign, top_k=top_k, fee_bps=5.0, vol_norm=vn
                        )
                        grid.append({
                            "mode": mode, "lookback_h": lb, "rebal_h": reb, "top_k": top_k, "vol_norm": vn,
                            "is_5bp": is_res,
                        })

    grid.sort(key=lambda x: x["is_5bp"]["sharpe"], reverse=True)
    best = grid[0]
    sign_val = 1.0 if best["mode"] == "Momentum" else -1.0

    # Evaluate top IS config UNTOUCHED on OOS across fee tiers
    oos_by_fee = {}
    for fb in (0.0, 2.0, 5.0, 10.0, 12.0):
        oos_by_fee[f"{int(fb)}bp"] = sim_xs_hourly(
            close, ret, start_i=split, end_i=T,
            lookback_h=best["lookback_h"], rebal_h=best["rebal_h"],
            sign=sign_val, top_k=best["top_k"], fee_bps=fb, vol_norm=best["vol_norm"],
        )

    # Also test the exact Wave-4 Semi/Tech 4-stock subset (NVDA/AMD/MU/META) over 60d!
    semi_names = ["KXNVDAPERP", "KXAMDPERP", "KXMUPERP", "KXMETAPERP"]
    semi_idx = [tickers.index(t) for t in semi_names if t in tickers]
    semi_res = {}
    if len(semi_idx) >= 4:
        c_s, r_s = close[:, semi_idx], ret[:, semi_idx]
        semi_res = {
            "tickers": [tickers[i] for i in semi_idx],
            "is_3h_2h_5bp": sim_xs_hourly(c_s, r_s, start_i=48, end_i=split, lookback_h=3, rebal_h=2, sign=1.0, top_k=1, fee_bps=5.0, vol_norm=False),
            "oos_3h_2h_5bp": sim_xs_hourly(c_s, r_s, start_i=split, end_i=T, lookback_h=3, rebal_h=2, sign=1.0, top_k=1, fee_bps=5.0, vol_norm=False),
            "oos_3h_2h_2bp": sim_xs_hourly(c_s, r_s, start_i=split, end_i=T, lookback_h=3, rebal_h=2, sign=1.0, top_k=1, fee_bps=2.0, vol_norm=False),
        }

    # E3.1 Bitwise zero-leakage check: perturb close/ret strictly after split + 10 and confirm IS identical
    close_p = close.copy()
    ret_p = ret.copy()
    close_p[split + 10 :] *= 1.37
    ret_p[split + 10 :] = -0.11
    is_check = sim_xs_hourly(
        close_p, ret_p, start_i=max(48, best["lookback_h"] + 24), end_i=split,
        lookback_h=best["lookback_h"], rebal_h=best["rebal_h"],
        sign=sign_val, top_k=best["top_k"], fee_bps=5.0, vol_norm=best["vol_norm"],
    )
    leakage_free = (is_check == best["is_5bp"])

    # Also summarize top 5 IS configs evaluated on OOS (for honest multiple-testing transparency)
    top5 = []
    for cand in grid[:5]:
        sv = 1.0 if cand["mode"] == "Momentum" else -1.0
        o5 = sim_xs_hourly(
            close, ret, start_i=split, end_i=T,
            lookback_h=cand["lookback_h"], rebal_h=cand["rebal_h"],
            sign=sv, top_k=cand["top_k"], fee_bps=5.0, vol_norm=cand["vol_norm"],
        )
        o2 = sim_xs_hourly(
            close, ret, start_i=split, end_i=T,
            lookback_h=cand["lookback_h"], rebal_h=cand["rebal_h"],
            sign=sv, top_k=cand["top_k"], fee_bps=2.0, vol_norm=cand["vol_norm"],
        )
        top5.append({
            "cfg": f"{cand['mode']} lb={cand['lookback_h']}h reb={cand['rebal_h']}h k={cand['top_k']} vn={cand['vol_norm']}",
            "is_5bp_sr": cand["is_5bp"]["sharpe"],
            "is_5bp_ret_pct": cand["is_5bp"]["ret_pct"],
            "oos_5bp_sr": o5["sharpe"],
            "oos_5bp_ret_pct": o5["ret_pct"],
            "oos_5bp_mdd_pct": o5["mdd_pct"],
            "oos_2bp_sr": o2["sharpe"],
            "oos_2bp_ret_pct": o2["ret_pct"],
        })

    out = {
        "n_bars": T,
        "n_tickers": N,
        "tickers": tickers,
        "date_start_utc": t0,
        "split_utc": tsplit,
        "date_end_utc": t1,
        "leakage_free_e31": leakage_free,
        "best_is_config": best,
        "oos_by_fee": oos_by_fee,
        "top5_is_to_oos": top5,
        "semi_4stock_60d_check": semi_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pull", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.pull:
        pull_60d_hourly()
    if args.run:
        run_backtest()


if __name__ == "__main__":
    main()
