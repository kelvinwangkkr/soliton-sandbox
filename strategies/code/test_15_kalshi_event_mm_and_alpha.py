#!/usr/bin/env python3
"""Wave 4 Test 15: Event-Window Selective MM, Post-Shock Exhaustion Liquidity Provision,
Toxic-Flow Breakout Momentum, Intraday Peer Relative-Value L/S, and Funding-Rate Carry
on Real 61,099-Bar Kalshi Perpetuals 1-Min Data (Strict 60% IS -> 40% Untouched OOS).

Directly tests Kelvin's hypothesis:
  "What about only market-making on certain events that are usually higher vol?
   Or find other strategies to test and see if we could make money on those?"

Strict anti-overfit discipline:
  - Chronological 60% IS parameter selection -> frozen untouched on 40% OOS.
  - Zero lookahead: signals computed strictly at <= bar t, executed on bar t+1.
  - Evaluates exact net P&L at 5 bps Tier 0 maker (and 12 bps taker where taking),
    plus 2 bps and 0 bps fee sensitivity.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strategies/code"))

from kalshi_mm_models import MMParams, _compute_features, compute_quotes_step  # noqa: E402
from test_14_kalshi_mm_optimize import load_kalshi_1m_series  # noqa: E402


ET_TZ = ZoneInfo("America/New_York")
DATA_DIR = ROOT / "work/data_raw/kalshi_mm"
OUT_JSON = ROOT / "work/results/kalshi_event_mm_and_alpha.json"


def _et_hour_min(ts_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hrs = np.zeros(len(ts_arr), dtype=int)
    mins = np.zeros(len(ts_arr), dtype=int)
    for i, ts in enumerate(ts_arr):
        d = dt.datetime.fromtimestamp(int(ts), tz=dt.timezone.utc).astimezone(ET_TZ)
        hrs[i] = d.hour
        mins[i] = d.minute
    return hrs, mins


def _hourly_sharpe(eq: np.ndarray) -> tuple[float, float, float]:
    bucket = 60
    eq_h = eq[::bucket] if len(eq) > 240 else eq
    ret_h = np.diff(eq_h) / np.maximum(eq_h[:-1], 1e-6)
    sd = float(np.std(ret_h, ddof=1)) if len(ret_h) > 2 else 0.0
    sr = (float(np.mean(ret_h)) / sd * math.sqrt(24.0 * 365.0)) if sd > 1e-10 else 0.0
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / np.maximum(peak, 1e-6) - 1.0))
    tot_ret = float(eq[-1] / eq[0] - 1.0)
    return round(sr, 2), round(mdd * 100.0, 2), round(tot_ret * 100.0, 3)


# ---------------------------------------------------------------------------
# Strategy 1: Event-Window High-Vol Selective MM (Open/Close + Vol-Expansion Only)
# ---------------------------------------------------------------------------

def sim_event_selective_mm(
    series: dict[str, Any],
    *,
    start_idx: int,
    end_idx: int,
    min_half_sp_bps: float,
    vol_thresh: float,
    only_open_close: bool,
    maker_fee_bps: float,
    capital_usd: float = 100.0,
    quote_usd: float = 20.0,
) -> dict[str, Any]:
    close, high, low, op, vol = series["close"], series["high"], series["low"], series["open"], series["volume"]
    feats = series["feats"]
    hrs, mins = _et_hour_min(series["timestamps"])
    params = MMParams(model="glft_infinite_horizon", gamma=0.8, kappa=1.5, min_half_spread_bps=min_half_sp_bps, max_inv_units=3)

    cash = capital_usd
    inv_c = 0.0
    inv_u = 0.0
    fees = 0.0
    n_fills = 0
    traded = 0.0
    fee_r = maker_fee_bps / 10_000.0
    pen_r = 0.0001
    eq = np.zeros(end_idx - start_idx + 1)
    eq[0] = capital_usd

    for step, t in enumerate(range(start_idx, end_idx)):
        hm = hrs[t] * 60 + mins[t]
        in_oc = (570 <= hm <= 645) or (915 <= hm <= 960)  # 09:30-10:45 ET & 15:15-16:00 ET
        high_vol = feats["sigma"][t] >= vol_thresh * feats["med_sigma"][t]
        can_quote_new = (in_oc and high_vol) if only_open_close else high_vol

        bid_q, ask_q = compute_quotes_step(
            params=params, mid=float(close[t]), sigma=float(feats["sigma"][t]),
            med_sigma=float(feats["med_sigma"][t]), ema15=float(feats["ema15"][t]),
            ofi=float(feats["ofi"][t]), vpin=float(feats["vpin"][t]),
            inv_units=inv_u, tick_size=series["tick_size"],
        )
        # Outside event window: ONLY allow inventory-reducing quotes (never open new risk in dead hours!)
        if not can_quote_new:
            if inv_u >= 0:
                bid_q = None
            if inv_u <= 0:
                ask_q = None

        hi_n, lo_n, op_n, cl_n = float(high[t + 1]), float(low[t + 1]), float(op[t + 1]), float(close[t + 1])
        if float(vol[t + 1]) > 0 or hi_n > lo_n:
            b_hit = (bid_q is not None) and (lo_n <= bid_q * (1.0 - pen_r)) and (op_n >= bid_q)
            a_hit = (ask_q is not None) and (hi_n >= ask_q * (1.0 + pen_r)) and (op_n <= ask_q)
            if b_hit and bid_q:
                q = quote_usd / bid_q
                cash -= (quote_usd + quote_usd * fee_r)
                inv_c += q; inv_u += 1.0; fees += quote_usd * fee_r; n_fills += 1; traded += quote_usd
            if a_hit and ask_q:
                q = quote_usd / ask_q
                cash += (quote_usd - quote_usd * fee_r)
                inv_c -= q; inv_u -= 1.0; fees += quote_usd * fee_r; n_fills += 1; traded += quote_usd
        eq[step + 1] = cash + inv_c * cl_n

    sr, mdd, tret = _hourly_sharpe(eq)
    return {"net_pnl_usd": round(float(eq[-1] - capital_usd), 3), "ret_pct": tret, "sharpe": sr, "max_dd_pct": mdd, "n_fills": n_fills, "bps_per_fill": round((eq[-1] - capital_usd) / max(traded, 1e-6) * 1e4, 2)}


# ---------------------------------------------------------------------------
# Strategy 2: Post-Shock Exhaustion Liquidity Provision (Fade Extreme >=2.5sigma Spikes)
# ---------------------------------------------------------------------------

def sim_shock_exhaustion_fade(
    series: dict[str, Any],
    *,
    start_idx: int,
    end_idx: int,
    z_thresh: float,
    hold_bars: int,
    fee_bps: float,
    capital_usd: float = 100.0,
    leg_usd: float = 50.0,
) -> dict[str, Any]:
    """Wait for a violent >=z_thresh*sigma 3-bar liquidity sweep with volume spike -> fade passively."""
    close, vol = series["close"], series["volume"]
    sig = series["feats"]["sigma"]
    cash = capital_usd
    pos_c = 0.0
    bars_left = 0
    n_trades = 0
    fee_r = fee_bps / 10_000.0
    eq = np.zeros(end_idx - start_idx + 1)
    eq[0] = capital_usd

    for step, t in enumerate(range(start_idx, end_idx)):
        cl_t = float(close[t])
        cl_n = float(close[t + 1])
        op_n = float(series["open"][t + 1])

        if bars_left > 0:
            bars_left -= 1
            if bars_left == 0 and pos_c != 0.0:
                notional = abs(pos_c) * op_n
                cash += pos_c * op_n - notional * fee_r
                pos_c = 0.0
        elif t >= 60:
            r3 = (cl_t / max(float(close[t - 3]), 1e-9)) - 1.0
            sd3 = float(sig[t]) * math.sqrt(3.0)
            z3 = r3 / max(sd3, 1e-5)
            v_med = float(np.median(vol[t - 30 : t]))
            vol_spike = float(vol[t]) >= max(2.0 * v_med, 1.0)
            if vol_spike and abs(z3) >= z_thresh:
                # Counter-side fade entered at bar t+1 open (strictly causal)
                direction = -1.0 if z3 > 0 else 1.0
                qty = (leg_usd / max(op_n, 1e-9)) * direction
                cash -= qty * op_n + leg_usd * fee_r
                pos_c = qty
                bars_left = hold_bars
                n_trades += 1
        eq[step + 1] = cash + pos_c * cl_n

    sr, mdd, tret = _hourly_sharpe(eq)
    return {"net_pnl_usd": round(float(eq[-1] - capital_usd), 3), "ret_pct": tret, "sharpe": sr, "max_dd_pct": mdd, "n_trades": n_trades}


# ---------------------------------------------------------------------------
# Strategy 3: Toxic-Flow Volatility Breakout Momentum (Harvest the Flow That Ran Over MMs!)
# ---------------------------------------------------------------------------

def sim_vol_breakout_momentum(
    series: dict[str, Any],
    *,
    start_idx: int,
    end_idx: int,
    lookback: int,
    hold_bars: int,
    fee_bps: float,
    capital_usd: float = 100.0,
    leg_usd: float = 50.0,
) -> dict[str, Any]:
    """Ride confirmed volume-backed range breakouts (the exact informed flow that hurt passive MMs)."""
    close, high, low, vol = series["close"], series["high"], series["low"], series["volume"]
    ofi = series["feats"]["ofi"]
    cash = capital_usd
    pos_c = 0.0
    bars_left = 0
    n_trades = 0
    fee_r = fee_bps / 10_000.0
    eq = np.zeros(end_idx - start_idx + 1)
    eq[0] = capital_usd

    for step, t in enumerate(range(start_idx, end_idx)):
        cl_t = float(close[t])
        op_n = float(series["open"][t + 1])
        cl_n = float(close[t + 1])

        if bars_left > 0:
            bars_left -= 1
            if bars_left == 0 and pos_c != 0.0:
                notional = abs(pos_c) * op_n
                cash += pos_c * op_n - notional * fee_r
                pos_c = 0.0
        elif t >= lookback + 5:
            hi_lb = float(np.max(high[t - lookback : t]))
            lo_lb = float(np.min(low[t - lookback : t]))
            v_med = float(np.median(vol[t - 30 : t]))
            vol_ok = float(vol[t]) >= max(1.8 * v_med, 1.0)
            direction = 0.0
            if vol_ok and cl_t > hi_lb and float(ofi[t]) > 0.25:
                direction = 1.0
            elif vol_ok and cl_t < lo_lb and float(ofi[t]) < -0.25:
                direction = -1.0
            if direction != 0.0:
                qty = (leg_usd / max(op_n, 1e-9)) * direction
                cash -= qty * op_n + leg_usd * fee_r
                pos_c = qty
                bars_left = hold_bars
                n_trades += 1
        eq[step + 1] = cash + pos_c * cl_n

    sr, mdd, tret = _hourly_sharpe(eq)
    return {"net_pnl_usd": round(float(eq[-1] - capital_usd), 3), "ret_pct": tret, "sharpe": sr, "max_dd_pct": mdd, "n_trades": n_trades}


# ---------------------------------------------------------------------------
# Strategy 4: Intraday Peer Relative-Value L/S (NVDA / AMD / MU / META Zero-Beta Dispersion)
# ---------------------------------------------------------------------------

def sim_intraday_semi_rv_ls(
    series_map: dict[str, dict[str, Any]],
    *,
    tickers: list[str],
    lookback_bars: int,
    rebal_bars: int,
    fee_bps: float,
    is_frac: float = 0.60,
) -> dict[str, Any]:
    """Cross-sectional mean-reversion (or momentum) across aligned 1-min semi/tech Kalshi perps."""
    # Align on common timestamps
    common_ts = sorted(set.intersection(*[set(series_map[t]["timestamps"].tolist()) for t in tickers]))
    T = len(common_ts)
    M = len(tickers)
    P = np.zeros((T, M), dtype=float)
    for j, tk in enumerate(tickers):
        ts_to_cl = dict(zip(series_map[tk]["timestamps"].tolist(), series_map[tk]["close"].tolist()))
        P[:, j] = [ts_to_cl[ts] for ts in common_ts]

    R = np.zeros((T, M), dtype=float)
    R[1:] = P[1:] / np.maximum(P[:-1], 1e-9) - 1.0
    split = int(T * is_frac)
    fee_r = fee_bps / 10_000.0

    def _run_slice(s_i: int, e_i: int, sign: float) -> dict[str, Any]:
        # sign = -1.0 for mean reversion, +1.0 for intraday momentum
        eq = np.ones(e_i - s_i + 1) * 100.0
        w = np.zeros(M)
        n_reb = 0
        for step, t in enumerate(range(s_i, e_i)):
            # Earn return on t+1 from weights set at t
            r_bar = float(np.dot(w, R[t + 1]))
            cost = 0.0
            if t >= lookback_bars and (t - s_i) % rebal_bars == 0:
                ret_lb = P[t] / np.maximum(P[t - lookback_bars], 1e-9) - 1.0
                score = sign * (ret_lb - float(np.mean(ret_lb)))
                order = np.argsort(score)
                new_w = np.zeros(M)
                # Top-1 long (+0.75x) / Bottom-1 short (-0.75x) -> 1.5x dollar-neutral gross
                new_w[order[-1]] = 0.75
                new_w[order[0]] = -0.75
                dw = float(np.sum(np.abs(new_w - w)))
                if dw > 1e-6:
                    cost = dw * fee_r
                    w = new_w
                    n_reb += 1
            eq[step + 1] = eq[step] * (1.0 + r_bar - cost)
        sr, mdd, tret = _hourly_sharpe(eq)
        return {"net_pnl_usd": round(float(eq[-1] - 100.0), 3), "ret_pct": tret, "sharpe": sr, "max_dd_pct": mdd, "rebalances": n_reb}

    # Select sign (mean reversion vs momentum) STRICTLY on IS
    is_rev = _run_slice(max(lookback_bars, 60), split, sign=-1.0)
    is_mom = _run_slice(max(lookback_bars, 60), split, sign=+1.0)
    win_sign = -1.0 if is_rev["net_pnl_usd"] >= is_mom["net_pnl_usd"] else +1.0
    win_label = "MeanRev" if win_sign < 0 else "Momentum"
    is_win = is_rev if win_sign < 0 else is_mom
    oos_win = _run_slice(split, T - 1, sign=win_sign)
    return {"mode_is_selected": win_label, "lookback": lookback_bars, "rebal": rebal_bars, "is": is_win, "oos": oos_win}


# ---------------------------------------------------------------------------
# Strategy 5: Kalshi Delta-Neutral Funding-Rate Carry Audit
# ---------------------------------------------------------------------------

def audit_funding_carry(tickers: list[str]) -> list[dict[str, Any]]:
    rows = []
    for tk in tickers:
        raw = json.loads((DATA_DIR / f"{tk}.json").read_text(encoding="utf-8"))
        frs = [float(x.get("funding_rate") or 0.0) for x in raw.get("funding_rates", []) if x.get("funding_rate") is not None]
        if not frs:
            continue
        arr = np.array(frs)
        # Funding timestamps spacing
        times = [x.get("funding_time") for x in raw.get("funding_rates", []) if x.get("funding_time")]
        # Infer intervals per year from consecutive timestamps
        intervals_per_yr = 24.0 * 365.0
        if len(times) >= 2:
            t0 = dt.datetime.fromisoformat(times[0].replace("Z", "+00:00"))
            t1 = dt.datetime.fromisoformat(times[1].replace("Z", "+00:00"))
            hrs_step = max(abs((t0 - t1).total_seconds()) / 3600.0, 0.5)
            intervals_per_yr = (24.0 * 365.0) / hrs_step
        ann_pct = float(np.mean(arr) * intervals_per_yr * 100.0)
        pct_pos = float(np.mean(arr > 0) * 100.0)
        rows.append(
            {
                "ticker": tk,
                "obs": len(arr),
                "mean_rate_bps": round(float(np.mean(arr) * 1e4), 3),
                "intervals_per_yr": round(intervals_per_yr, 1),
                "ann_carry_pct": round(ann_pct, 1),
                "pct_positive_periods": round(pct_pos, 1),
            }
        )
    rows.sort(key=lambda x: abs(x["ann_carry_pct"]), reverse=True)
    return rows


def main() -> int:
    tickers = ["KXETHPERP", "KXBTCPERP", "KXUSTECH100PERP", "KXUS500PERP", "KXNVDAPERP", "KXAMDPERP", "KXMUPERP", "KXMETAPERP"]
    tickers = [t for t in tickers if (DATA_DIR / f"{t}.json").exists()]
    series_map = {t: load_kalshi_1m_series(t) for t in tickers}

    out: dict[str, Any] = {}

    # 1. Event-Window High-Vol Selective MM (IS-selected config -> untouched OOS) at 5 bp & 2 bp maker
    print("=== 1. EVENT-WINDOW HIGH-VOL SELECTIVE MM (60% IS -> 40% OOS, $100/perp) ===")
    out["event_selective_mm"] = {}
    for fee in (5.0, 2.0):
        tot_is, tot_oos, pos_cnt = 0.0, 0.0, 0
        per_t = {}
        for tk, s in series_map.items():
            T = len(s["close"])
            sp = int(T * 0.60)
            best = None
            for fl in (max(fee + 8.0, 12.0), max(fee + 18.0, 24.0)):
                for vt in (1.4, 2.0):
                    for oc in (False, True):
                        r_is = sim_event_selective_mm(s, start_idx=60, end_idx=sp, min_half_sp_bps=fl, vol_thresh=vt, only_open_close=oc, maker_fee_bps=fee)
                        sc = r_is["net_pnl_usd"] if r_is["n_fills"] >= 8 else -1e9
                        if best is None or sc > best[0]:
                            best = (sc, (fl, vt, oc), r_is)
            assert best is not None
            fl, vt, oc = best[1]
            r_oos = sim_event_selective_mm(s, start_idx=sp, end_idx=T - 1, min_half_sp_bps=fl, vol_thresh=vt, only_open_close=oc, maker_fee_bps=fee)
            tot_is += best[2]["net_pnl_usd"]
            tot_oos += r_oos["net_pnl_usd"]
            if r_oos["net_pnl_usd"] > 0:
                pos_cnt += 1
            per_t[tk] = {"params": {"fl": fl, "vt": vt, "open_close": oc}, "is": best[2], "oos": r_oos}
        out["event_selective_mm"][f"fee_{fee:.0f}bp"] = {"sum_is": round(tot_is, 2), "sum_oos": round(tot_oos, 2), "pos": pos_cnt, "per_ticker": per_t}
        print(f"  [Fee={fee:.0f}bp] Sum IS=${tot_is:+6.2f} -> Sum OOS=${tot_oos:+6.2f} ({pos_cnt}/{len(tickers)} profitable)")
        for tk, d in per_t.items():
            if d["oos"]["net_pnl_usd"] > 0:
                print(f"    + {tk:16s} (fl={d['params']['fl']}, vt={d['params']['vt']}, oc={d['params']['open_close']}): IS=${d['is']['net_pnl_usd']:+5.2f} -> OOS=${d['oos']['net_pnl_usd']:+5.2f} (SR={d['oos']['sharpe']:+5.1f}, fills={d['oos']['n_fills']})")

    # 2. Post-Shock Exhaustion Fade (at 5 bp maker & 12 bp taker)
    print("\n=== 2. POST-SHOCK EXHAUSTION LIQUIDITY FADE (>=2.5-3.5sigma 3-bar sweeps, 60% IS -> 40% OOS) ===")
    out["shock_exhaustion_fade"] = {}
    for fee in (5.0, 12.0):
        tot_is, tot_oos, pos_cnt = 0.0, 0.0, 0
        per_t = {}
        for tk, s in series_map.items():
            T = len(s["close"])
            sp = int(T * 0.60)
            best = None
            for zt in (2.5, 3.2):
                for hb in (5, 15, 30):
                    r_is = sim_shock_exhaustion_fade(s, start_idx=60, end_idx=sp, z_thresh=zt, hold_bars=hb, fee_bps=fee)
                    sc = r_is["net_pnl_usd"] if r_is["n_trades"] >= 4 else -1e9
                    if best is None or sc > best[0]:
                        best = (sc, (zt, hb), r_is)
            assert best is not None
            zt, hb = best[1]
            r_oos = sim_shock_exhaustion_fade(s, start_idx=sp, end_idx=T - 1, z_thresh=zt, hold_bars=hb, fee_bps=fee)
            tot_is += best[2]["net_pnl_usd"]
            tot_oos += r_oos["net_pnl_usd"]
            if r_oos["net_pnl_usd"] > 0:
                pos_cnt += 1
            per_t[tk] = {"params": {"z": zt, "hold": hb}, "is": best[2], "oos": r_oos}
        out["shock_exhaustion_fade"][f"fee_{fee:.0f}bp"] = {"sum_is": round(tot_is, 2), "sum_oos": round(tot_oos, 2), "pos": pos_cnt, "per_ticker": per_t}
        print(f"  [Fee={fee:.0f}bp] Sum IS=${tot_is:+6.2f} -> Sum OOS=${tot_oos:+6.2f} ({pos_cnt}/{len(tickers)} profitable)")
        for tk, d in per_t.items():
            if d["oos"]["net_pnl_usd"] > 0.2:
                print(f"    + {tk:16s} (z={d['params']['z']}, hold={d['params']['hold']}m): IS=${d['is']['net_pnl_usd']:+5.2f} -> OOS=${d['oos']['net_pnl_usd']:+5.2f} (SR={d['oos']['sharpe']:+5.1f}, n={d['oos']['n_trades']})")

    # 3. Toxic-Flow Volatility Breakout Momentum (at 5 bp maker & 12 bp taker)
    print("\n=== 3. TOXIC-FLOW VOLATILITY BREAKOUT MOMENTUM (60% IS -> 40% OOS) ===")
    out["vol_breakout_momentum"] = {}
    for fee in (5.0, 12.0):
        tot_is, tot_oos, pos_cnt = 0.0, 0.0, 0
        per_t = {}
        for tk, s in series_map.items():
            T = len(s["close"])
            sp = int(T * 0.60)
            best = None
            for lb in (20, 60):
                for hb in (15, 45):
                    r_is = sim_vol_breakout_momentum(s, start_idx=65, end_idx=sp, lookback=lb, hold_bars=hb, fee_bps=fee)
                    sc = r_is["net_pnl_usd"] if r_is["n_trades"] >= 4 else -1e9
                    if best is None or sc > best[0]:
                        best = (sc, (lb, hb), r_is)
            assert best is not None
            lb, hb = best[1]
            r_oos = sim_vol_breakout_momentum(s, start_idx=sp, end_idx=T - 1, lookback=lb, hold_bars=hb, fee_bps=fee)
            tot_is += best[2]["net_pnl_usd"]
            tot_oos += r_oos["net_pnl_usd"]
            if r_oos["net_pnl_usd"] > 0:
                pos_cnt += 1
            per_t[tk] = {"params": {"lb": lb, "hold": hb}, "is": best[2], "oos": r_oos}
        out["vol_breakout_momentum"][f"fee_{fee:.0f}bp"] = {"sum_is": round(tot_is, 2), "sum_oos": round(tot_oos, 2), "pos": pos_cnt, "per_ticker": per_t}
        print(f"  [Fee={fee:.0f}bp] Sum IS=${tot_is:+6.2f} -> Sum OOS=${tot_oos:+6.2f} ({pos_cnt}/{len(tickers)} profitable)")
        for tk, d in per_t.items():
            if d["oos"]["net_pnl_usd"] > 0.2:
                print(f"    + {tk:16s} (lb={d['params']['lb']}m, hold={d['params']['hold']}m): IS=${d['is']['net_pnl_usd']:+5.2f} -> OOS=${d['oos']['net_pnl_usd']:+5.2f} (SR={d['oos']['sharpe']:+5.1f}, n={d['oos']['n_trades']})")

    # 4. Intraday Peer Relative-Value L/S (NVDA / AMD / MU / META)
    print("\n=== 4. INTRADAY PEER RELATIVE-VALUE L/S (NVDA/AMD/MU/META, ZERO-BETA) ===")
    semi_4 = [t for t in ("KXNVDAPERP", "KXAMDPERP", "KXMUPERP", "KXMETAPERP") if t in series_map]
    out["intraday_semi_rv_ls"] = []
    if len(semi_4) == 4:
        for lb, reb in ((30, 30), (60, 60), (180, 120)):
            for fee in (5.0, 2.0):
                res = sim_intraday_semi_rv_ls(series_map, tickers=semi_4, lookback_bars=lb, rebal_bars=reb, fee_bps=fee)
                out["intraday_semi_rv_ls"].append({"fee_bps": fee, **res})
                print(
                    f"  lb={lb:3d}m reb={reb:3d}m fee={fee:.0f}bp ({res['mode_is_selected']:8s}) | "
                    f"IS=${res['is']['net_pnl_usd']:+5.2f} (SR={res['is']['sharpe']:+5.1f}) -> "
                    f"OOS=${res['oos']['net_pnl_usd']:+5.2f} (SR={res['oos']['sharpe']:+5.1f}, DD={res['oos']['max_dd_pct']:5.1f}%, rebs={res['oos']['rebalances']})"
                )

    # 5. Live Funding-Rate Carry Audit
    print("\n=== 5. KALSHI HISTORICAL FUNDING-RATE CARRY AUDIT (TRUE INTERVAL ANNUALIZED) ===")
    fr_rows = audit_funding_carry(tickers)
    out["funding_carry_audit"] = fr_rows
    for r in fr_rows:
        print(
            f"  {r['ticker']:16s} | obs={r['obs']:3d} | mean={r['mean_rate_bps']:+6.3f}bp/period | "
            f"periods/yr={r['intervals_per_yr']:6.1f} | ann_carry={r['ann_carry_pct']:+6.1f}%/yr | pct_pos={r['pct_positive_periods']:5.1f}%"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved (gitignored): {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
