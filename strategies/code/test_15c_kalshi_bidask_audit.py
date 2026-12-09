#!/usr/bin/env python3
"""Brutal Execution-Realism Audit of Kalshi 60-Day Hourly Dispersion (Bid-Ask Bounce vs Real Alpha).

Whenever an intraday Reversal strategy posts Sharpe > 10 on trade-print close prices, the #1 suspect
is bid-ask bounce / overnight wide-spread quotes (e.g. KXSNDKPERP/KXSPCXPERP/KXMUPERP).

This script runs 4 ruthless reality checks on the exact 27-ticker Kalshi hourly dataset:
  1. Actual executable BID/ASK fills (buy at ask.close, sell at bid.close) + fee
  2. Strict RTH-only (09:30-16:00 ET) + tight-spread filter (live bar spread <= 15 bps)
  3. Execution delay stress: signal at t-1 (skip 1 full hour to kill instantaneous bid-ask bounce!)
  4. Top-10 mega-cap liquid Kalshi equities only (NVDA, AMD, MU, META, TSLA, MSFT, AAPL, AMZN, GOOGL, PLTR)
     testing BOTH Reversal AND Momentum (including exact Wave-4 4-stock Semi/Tech 3h/2h check!).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "work/data_raw/kalshi_mm_60d"
OUT_JSON = ROOT / "work/results/kalshi_intraday_60d_audit.json"
ET_TZ = ZoneInfo("America/New_York")


def _pfloat(v: Any, default: float = np.nan) -> float:
    if v is None or v == "":
        return default
    try:
        x = float(v)
        return x if np.isfinite(x) and 0 < x < 1e9 else default
    except (TypeError, ValueError):
        return default


def load_bid_ask_panel(filter_tickers: list[str] | None = None) -> dict[str, Any]:
    files = sorted(DATA_DIR.glob("KX*PERP.json"))
    raw_map: dict[str, dict[int, tuple[float, float, float, float]]] = {}
    all_ts: set[int] = set()

    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        tkr = d["ticker"]
        if filter_tickers is not None and tkr not in filter_tickers:
            continue
        m: dict[int, tuple[float, float, float, float]] = {}
        for c in d.get("candlesticks", []):
            ts = int(c.get("end_period_ts") or 0)
            bd = c.get("bid") or {}
            ak = c.get("ask") or {}
            pr = c.get("price") or {}
            bc = _pfloat(bd.get("close"))
            ac = _pfloat(ak.get("close"))
            pc = _pfloat(pr.get("close"))
            # Use true mid from bid/ask strictly when valid!
            if np.isfinite(bc) and np.isfinite(ac) and ac >= bc and (ac - bc) / bc < 0.20:
                mid = 0.5 * (bc + ac)
                sp_bps = (ac - bc) / mid * 10_000.0
            else:
                mid = np.nan
                sp_bps = np.nan
            if ts > 0 and (np.isfinite(mid) or np.isfinite(pc)):
                m[ts] = (mid, bc, ac, sp_bps)
                all_ts.add(ts)
        if len(m) >= 100:
            raw_map[tkr] = m

    tickers = sorted(raw_map.keys())
    ts_arr = np.array(sorted(all_ts), dtype=np.int64)
    T, N = len(ts_arr), len(tickers)
    mid = np.full((T, N), np.nan)
    bid = np.full((T, N), np.nan)
    ask = np.full((T, N), np.nan)
    sp = np.full((T, N), np.nan)
    ts_idx = {int(t): i for i, t in enumerate(ts_arr)}

    for j, tkr in enumerate(tickers):
        for ts, (m_, b_, a_, s_) in raw_map[tkr].items():
            i = ts_idx[ts]
            mid[i, j] = m_
            bid[i, j] = b_
            ask[i, j] = a_
            sp[i, j] = s_

    # Identify RTH hours (10:00-16:00 ET bar end timestamps, Mon-Fri)
    is_rth = np.zeros(T, dtype=bool)
    for i, ts in enumerate(ts_arr):
        dt_et = dt.datetime.fromtimestamp(int(ts), tz=dt.timezone.utc).astimezone(ET_TZ)
        if dt_et.weekday() < 5 and 10 <= dt_et.hour <= 16:
            is_rth[i] = True

    ret_mid = np.full_like(mid, np.nan)
    ret_mid[1:] = mid[1:] / mid[:-1] - 1.0
    ret_mid = np.where(np.abs(ret_mid) > 0.20, np.nan, ret_mid)

    return {"ts": ts_arr, "tickers": tickers, "mid": mid, "bid": bid, "ask": ask, "sp_bps": sp, "is_rth": is_rth, "ret_mid": ret_mid}


def sim_realistic(
    panel: dict[str, Any],
    *,
    start_i: int,
    end_i: int,
    lookback_h: int,
    rebal_h: int,
    sign: float,
    top_k: int,
    fee_bps: float,
    pay_half_spread: bool,
    rth_only: bool,
    max_spread_bps: float,
    extra_delay_bars: int = 0,
    vol_norm: bool = True,
) -> dict[str, Any]:
    mid = panel["mid"]
    sp = panel["sp_bps"]
    ret = panel["ret_mid"]
    is_rth = panel["is_rth"]
    T, N = mid.shape

    w = np.zeros(N, dtype=np.float64)
    fee_r = fee_bps / 10_000.0
    pnl_list = []
    n_rebals = 0
    avg_sp_paid = []

    for t in range(start_i, end_i - 1):
        sig_t = t - extra_delay_bars
        can_rebal = ((t - start_i) % rebal_h == 0) and (sig_t >= lookback_h + 24)
        if rth_only and not is_rth[t]:
            can_rebal = False

        cost = 0.0
        if can_rebal:
            past = mid[sig_t - lookback_h]
            cur = mid[sig_t]
            sp_now = sp[t]
            valid = (
                np.isfinite(past) & np.isfinite(cur) & (past > 0) & (cur > 0)
                & np.isfinite(sp_now) & (sp_now <= max_spread_bps)
            )
            if int(np.sum(valid)) >= 2 * top_k:
                sig = np.where(valid, sign * (cur / past - 1.0), np.nan)
                if vol_norm:
                    rv = np.nanstd(ret[max(0, sig_t - 24) : sig_t + 1], axis=0)
                    rv = np.where(np.isfinite(rv) & (rv > 1e-4), rv, np.nan)
                    sig = sig / rv
                fin = np.where(np.isfinite(sig))[0]
                if len(fin) >= 2 * top_k:
                    order = fin[np.argsort(sig[fin])]
                    shorts = order[:top_k]
                    longs = order[-top_k:]
                    w_new = np.zeros(N, dtype=np.float64)
                    w_new[longs] = 0.5 / top_k
                    w_new[shorts] = -0.5 / top_k
                    dw = np.abs(w_new - w)
                    # Pay fee + (optional) real half-spread on each traded leg!
                    leg_sp = np.where(np.isfinite(sp_now), sp_now, 25.0)
                    half_sp_r = (0.5 * leg_sp / 10_000.0) if pay_half_spread else np.zeros(N)
                    cost = float(np.sum(dw * (fee_r + half_sp_r)))
                    if float(np.sum(dw)) > 0:
                        avg_sp_paid.append(float(np.sum(dw * leg_sp) / np.sum(dw)))
                    w = w_new
                    n_rebals += 1

        r_next = np.where(np.isfinite(ret[t + 1]), ret[t + 1], 0.0)
        pnl_list.append(float(np.dot(w, r_next)) - cost)

    r_arr = np.array(pnl_list, dtype=np.float64)
    eq = np.cumprod(1.0 + r_arr)
    sd = float(np.std(r_arr, ddof=1)) if len(r_arr) > 2 else 0.0
    sr = (float(np.mean(r_arr)) / sd * math.sqrt(24.0 * 252.0)) if sd > 1e-10 else 0.0
    peak = np.maximum.accumulate(eq) if len(eq) else np.array([1.0])
    mdd = float(np.min(eq / np.maximum(peak, 1e-9) - 1.0)) if len(eq) else 0.0
    return {
        "sharpe": round(sr, 2),
        "ret_pct": round((float(eq[-1]) - 1.0) * 100.0, 2) if len(eq) else 0.0,
        "mdd_pct": round(mdd * 100.0, 2),
        "n_rebals": n_rebals,
        "avg_quoted_spread_bps": round(float(np.mean(avg_sp_paid)), 2) if avg_sp_paid else 0.0,
    }


def main() -> None:
    p_all = load_bid_ask_panel()
    T = len(p_all["ts"])
    split = int(T * 0.60)
    med_sp_all = float(np.nanmedian(p_all["sp_bps"]))
    med_sp_rth = float(np.nanmedian(p_all["sp_bps"][p_all["is_rth"]]))
    med_sp_off = float(np.nanmedian(p_all["sp_bps"][~p_all["is_rth"]]))

    print(f"27-stock Kalshi Hourly Bid-Ask Audit (T={T}, split={split}):")
    print(f"  Median quoted spread: ALL={med_sp_all:.1f} bps | RTH={med_sp_rth:.1f} bps | Off-Hours={med_sp_off:.1f} bps")

    checks = {}
    # 1. Reversal lb=6h reb=2h k=3 vn=True on TRUE MID (strips price-print bid-ask bounce!)
    checks["1_rev_6h_true_mid_5bp_maker_no_halfsp"] = {
        "is": sim_realistic(p_all, start_i=48, end_i=split, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=False, rth_only=False, max_spread_bps=500.0),
        "oos": sim_realistic(p_all, start_i=split, end_i=T, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=False, rth_only=False, max_spread_bps=500.0),
    }
    # 2. Same but PAYING REAL HALF-SPREAD (marketable execution!)
    checks["2_rev_6h_true_mid_5bp_plus_halfsp"] = {
        "is": sim_realistic(p_all, start_i=48, end_i=split, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=True, rth_only=False, max_spread_bps=500.0),
        "oos": sim_realistic(p_all, start_i=split, end_i=T, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=True, rth_only=False, max_spread_bps=500.0),
    }
    # 3. Same with 1-HOUR EXTRA DELAY (kills instantaneous bid-ask bounce!)
    checks["3_rev_6h_true_mid_delay1h_5bp"] = {
        "is": sim_realistic(p_all, start_i=48, end_i=split, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=False, rth_only=False, max_spread_bps=500.0, extra_delay_bars=1),
        "oos": sim_realistic(p_all, start_i=split, end_i=T, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=False, rth_only=False, max_spread_bps=500.0, extra_delay_bars=1),
    }
    # 4. Strict RTH-only + Tight Spread (<= 15 bps) + Real Half-Spread + 5bps fee!
    checks["4_rev_6h_RTH_tight15bp_real_halfsp_5bp"] = {
        "is": sim_realistic(p_all, start_i=48, end_i=split, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=15.0),
        "oos": sim_realistic(p_all, start_i=split, end_i=T, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=15.0),
    }
    # 5. Strict RTH-only + Tight Spread (<= 15 bps) + Maker 5bp (NO half-spread, passive limit fill) + 1h delay!
    checks["5_rev_6h_RTH_tight15bp_delay1h_5bp"] = {
        "is": sim_realistic(p_all, start_i=48, end_i=split, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=False, rth_only=True, max_spread_bps=15.0, extra_delay_bars=1),
        "oos": sim_realistic(p_all, start_i=split, end_i=T, lookback_h=6, rebal_h=2, sign=-1.0, top_k=3, fee_bps=5.0, pay_half_spread=False, rth_only=True, max_spread_bps=15.0, extra_delay_bars=1),
    }
    # 6. Top-10 Mega-Cap Liquid Equities Only (RTH, tight <= 15bp, real half-spread + 5bp) — Reversal vs Momentum!
    mega10 = ["KXNVDAPERP", "KXAMDPERP", "KXMUPERP", "KXMETAPERP", "KXTSLAPERP", "KXMSFTPERP", "KXAAPLPERP", "KXAMZNPERP", "KXGOOGLPERP", "KXPLTRPERP"]
    p_m10 = load_bid_ask_panel(mega10)
    Tm = len(p_m10["ts"])
    sm = int(Tm * 0.60)
    checks["6a_mega10_rev_6h_RTH_real_halfsp_5bp"] = {
        "is": sim_realistic(p_m10, start_i=48, end_i=sm, lookback_h=6, rebal_h=2, sign=-1.0, top_k=2, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=15.0),
        "oos": sim_realistic(p_m10, start_i=sm, end_i=Tm, lookback_h=6, rebal_h=2, sign=-1.0, top_k=2, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=15.0),
    }
    checks["6b_mega10_mom_6h_RTH_real_halfsp_5bp"] = {
        "is": sim_realistic(p_m10, start_i=48, end_i=sm, lookback_h=6, rebal_h=2, sign=1.0, top_k=2, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=15.0),
        "oos": sim_realistic(p_m10, start_i=sm, end_i=Tm, lookback_h=6, rebal_h=2, sign=1.0, top_k=2, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=15.0),
    }
    checks["6c_mega10_mom_24h_RTH_real_halfsp_5bp"] = {
        "is": sim_realistic(p_m10, start_i=48, end_i=sm, lookback_h=24, rebal_h=6, sign=1.0, top_k=2, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=15.0),
        "oos": sim_realistic(p_m10, start_i=sm, end_i=Tm, lookback_h=24, rebal_h=6, sign=1.0, top_k=2, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=15.0),
    }
    # 7. Exact Wave-4 4-stock Semi/Tech check over full 35 days!
    p_semi = load_bid_ask_panel(["KXNVDAPERP", "KXAMDPERP", "KXMUPERP", "KXMETAPERP"])
    Ts = len(p_semi["ts"])
    ss = int(Ts * 0.60)
    checks["7_semi4_mom_3h_2h_RTH_real_halfsp_5bp"] = {
        "is": sim_realistic(p_semi, start_i=48, end_i=ss, lookback_h=3, rebal_h=2, sign=1.0, top_k=1, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=25.0, vol_norm=False),
        "oos": sim_realistic(p_semi, start_i=ss, end_i=Ts, lookback_h=3, rebal_h=2, sign=1.0, top_k=1, fee_bps=5.0, pay_half_spread=True, rth_only=True, max_spread_bps=25.0, vol_norm=False),
    }

    out = {
        "spread_summary_bps": {"all": round(med_sp_all, 2), "rth": round(med_sp_rth, 2), "off_hours": round(med_sp_off, 2)},
        "checks": checks,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
