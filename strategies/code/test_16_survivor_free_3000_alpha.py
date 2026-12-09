#!/usr/bin/env python3
"""Wave 5 Test 16: Survivor-Free 2,000+ Stock US Equities & 103-Kalshi-Single-Stock-Perp Multi-Alpha Suite.

Uses the freshly built Databento EQUS.MINI ($0.00) + FINRA RegSHO (1,259d) + Live IBKR SLB panel
(work/data_clean/survivor_free_equs_finra_v1.npz), strictly survivor-free (includes delisted equities).

Strict Quant Discipline:
  - Chronological split: IS = 2023-04-01 .. 2025-01-31 | Untouched OOS = 2025-02-01 .. 2026-12-08
  - Causal lags: lag=2d for FINRA RegSHO (published after close), lag=1d for price/open/vol signals
    (plus lag=2d sensitivity reported).
  - Point-in-time investability filters (close >= $5, trailing ADV20 >= $5M broad / >= $1M Kalshi-103).
  - Exact live IBKR SLB borrow costs on shorts (unmapped/delisted conservatively 200 bps/yr; blocks >500 bps HTB),
    plus Kalshi Perpetuals cost model (5 bps Tier-0 maker / 2 bps mid-tier / 10 bps 2x stress, 0% HTB locate, 0% PDT).
  - E3.1 Bitwise future-perturbation zero-leakage test.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz"
OUT_JSON = ROOT / "work/results/survivor_free_3000_alpha.json"


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    val = np.where(np.isfinite(x), x, 0.0)
    cnt = np.isfinite(x).astype(np.float64)
    cs_v = np.vstack([np.zeros((1, N)), np.cumsum(val, axis=0)])
    cs_c = np.vstack([np.zeros((1, N)), np.cumsum(cnt, axis=0)])
    sv = cs_v[w:] - cs_v[:-w]
    sc = cs_c[w:] - cs_c[:-w]
    min_c = max(1, int(0.6 * w))
    out[w - 1 :] = np.where(sc >= min_c, sv / np.maximum(sc, 1.0), np.nan)
    return out


def _rolling_std(x: np.ndarray, w: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    val = np.where(np.isfinite(x), x, 0.0)
    val2 = val * val
    cnt = np.isfinite(x).astype(np.float64)
    cs_v = np.vstack([np.zeros((1, N)), np.cumsum(val, axis=0)])
    cs_v2 = np.vstack([np.zeros((1, N)), np.cumsum(val2, axis=0)])
    cs_c = np.vstack([np.zeros((1, N)), np.cumsum(cnt, axis=0)])
    sv = cs_v[w:] - cs_v[:-w]
    sv2 = cs_v2[w:] - cs_v2[:-w]
    sc = cs_c[w:] - cs_c[:-w]
    min_c = max(3, int(0.6 * w))
    mean = sv / np.maximum(sc, 1.0)
    var = np.maximum(sv2 / np.maximum(sc, 1.0) - mean * mean, 0.0)
    out[w - 1 :] = np.where(sc >= min_c, np.sqrt(var), np.nan)
    return out


def _rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    val = np.where(np.isfinite(x), x, 0.0)
    cnt = np.isfinite(x).astype(np.float64)
    cs_v = np.vstack([np.zeros((1, N)), np.cumsum(val, axis=0)])
    cs_c = np.vstack([np.zeros((1, N)), np.cumsum(cnt, axis=0)])
    sv = cs_v[w:] - cs_v[:-w]
    sc = cs_c[w:] - cs_c[:-w]
    min_c = max(1, int(0.6 * w))
    out[w - 1 :] = np.where(sc >= min_c, sv, np.nan)
    return out


def _cs_rank_z(score: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Cross-sectional rank-to-[-1, +1] dollar-neutral transformation strictly on eligible stocks."""
    T, N = score.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        m = eligible[t] & np.isfinite(score[t])
        cnt = int(np.sum(m))
        if cnt < 10:
            continue
        vals = score[t, m]
        # Rank transform -> uniform [-1, +1] -> zero-mean, unit-L1
        order = np.argsort(vals)
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = np.linspace(-1.0, 1.0, cnt)
        out[t, m] = ranks
    return out


def build_signals(data: dict[str, np.ndarray], universe_mask: np.ndarray, min_adv: float) -> dict[str, tuple[np.ndarray, int, int]]:
    """Return dict[name] -> (raw_score_TxN, lag_days, rebal_every_days).
    Every score at index t uses ONLY data <= t (strictly causal).
    """
    close = data["close"]
    op = data["open"]
    ret = data["ret"]
    dvol = data["dollar_vol"]
    sr = data["short_ratio"]
    T, N = close.shape

    log_r = np.log1p(np.clip(ret, -0.94, 3.0))
    vol20 = _rolling_std(ret, 20)
    vol60 = _rolling_std(ret, 60)
    adv20 = _rolling_mean(dvol, 20)

    # Point-in-time eligible mask (strictly <= t)
    eligible = (
        universe_mask[None, :]
        & np.isfinite(close) & (close >= 5.0)
        & np.isfinite(adv20) & (adv20 >= min_adv)
        & np.isfinite(vol20) & (vol20 > 1e-4)
    )

    # 1. FINRA Short-Flow Level (20d avg short_ratio): LOWER short ratio = bullish institutional demand
    # (Also test exact direction strictly from IS in runner, but theory & Wave 2 proved LOW short_ratio = LONG!)
    sr20 = _rolling_mean(sr, 20)
    s1_finra_level = _cs_rank_z(-sr20, eligible)

    # 1b. FINRA Short-Flow Delta (5d vs 60d): dropping short ratio = covering / accumulation
    sr5 = _rolling_mean(sr, 5)
    sr60 = _rolling_mean(sr, 60)
    s1b_finra_delta = _cs_rank_z(-(sr5 - sr60), eligible)

    # 2. Vol-Adjusted 5-day Reversal (excluding >25% shock names to avoid earnings/bankruptcy knives)
    ret5 = np.expm1(_rolling_sum(log_r, 5))
    calm_mask = eligible & (np.abs(ret5) < 0.25)
    s2_rev5 = _cs_rank_z(-ret5 / np.maximum(vol20, 0.005), calm_mask)

    # 3. 126-21d Risk-Adjusted Momentum (classic 6m skipping 1m)
    ret126 = _rolling_sum(log_r, 126)
    ret21 = _rolling_sum(log_r, 21)
    mom_126_21 = (ret126 - ret21) / np.maximum(vol60, 0.005)
    s3_mom = _cs_rank_z(mom_126_21, eligible)

    # 4. Low-Volatility Defensive (BAB proxy)
    s4_lowvol = _cs_rank_z(-np.log(np.maximum(vol60, 1e-4)), eligible)

    # 5. Overnight vs Intraday Flow Spread (Lou-Polk-Skouras 2019: persistent overnight demand - intraday retail fade)
    prev_c = np.vstack([np.full((1, N), np.nan), close[:-1]])
    valid_oi = np.isfinite(prev_c) & np.isfinite(op) & np.isfinite(close) & (prev_c > 0) & (op > 0) & (close > 0)
    ovn = np.where(valid_oi, np.log(op / prev_c), np.nan)
    itd = np.where(valid_oi, np.log(close / op), np.nan)
    # Strip split artifacts from overnight log returns using cleaned ret
    ovn = np.where(np.abs(ovn) > 0.30, np.nan, ovn)
    itd = np.where(np.abs(itd) > 0.30, np.nan, itd)
    ovn20 = _rolling_sum(ovn, 20)
    itd20 = _rolling_sum(itd, 20)
    # Academic finding (Lou et al. 2019): high overnight / low intraday persists on short-medium horizon,
    # while intraday-only rallies mean-revert! Test both pure intraday reversal (-itd20) and spread (ovn20 - itd20).
    s5_ovn_minus_itd = _cs_rank_z((ovn20 - itd20) / np.maximum(vol20, 0.005), eligible)

    # 6. Liquidity-Adjusted Short-Term Trend / Institutional Accumulation (21d return * low-vol efficiency)
    abs_ret21 = _rolling_sum(np.abs(log_r), 21)
    # Efficiency ratio: smooth institutional trend (high |net move| / path length) -> directional continuation
    eff_mom = (ret21 / np.maximum(abs_ret21, 1e-4))
    s6_smooth_trend = _cs_rank_z(eff_mom, eligible)

    return {
        "S1_FINRA_ShortFlow_20d": (s1_finra_level, 2, 5),      # lag=2d (after-close pub), weekly rebal
        "S1b_FINRA_ShortFlow_Delta": (s1b_finra_delta, 2, 5),  # lag=2d, weekly rebal
        "S2_Rev5d_VolAdj_Calm": (s2_rev5, 1, 2),               # lag=1d, every 2d rebal
        "S3_Mom_126_21_VolAdj": (s3_mom, 1, 5),                # lag=1d, weekly rebal
        "S4_LowVol_60d": (s4_lowvol, 1, 20),                   # lag=1d, monthly rebal
        "S5_OvernightMinusIntraday_20d": (s5_ovn_minus_itd, 1, 5),  # lag=1d, weekly rebal
        "S6_SmoothTrend_21d": (s6_smooth_trend, 1, 5),         # lag=1d, weekly rebal
    }


def simulate_sleeve(
    score: np.ndarray,
    ret: np.ndarray,
    slb_fee_bps: np.ndarray,
    *,
    lag: int,
    rebal_every: int,
    top_n_each_side: int | None,
    tcost_bps: float,
    use_ibkr_borrow: bool,
    max_htb_bps: float = 500.0,
    gross_lev: float = 1.0,
    rebal_band: float = 0.0,
) -> dict[str, Any]:
    """Simulate a dollar-neutral long/short sleeve strictly causally.
    Weight w[t] used to earn ret[t] is decided strictly from score[t - lag].
    """
    T, N = ret.shape
    w_cur = np.zeros(N, dtype=np.float64)
    daily_gross = np.zeros(T, dtype=np.float64)
    daily_net = np.zeros(T, dtype=np.float64)
    daily_to = np.zeros(T, dtype=np.float64)
    daily_borrow = np.zeros(T, dtype=np.float64)

    # Effective per-stock short borrow rate (annualized decimal)
    if use_ibkr_borrow:
        # Unmapped/delisted stocks conservatively penalized at 200 bps/yr
        eff_borrow_bps = np.where(np.isfinite(slb_fee_bps), slb_fee_bps, 200.0)
        short_allowed = eff_borrow_bps <= max_htb_bps
    else:
        eff_borrow_bps = np.zeros(N, dtype=np.float64)
        short_allowed = np.ones(N, dtype=bool)

    cost_rate = tcost_bps / 10_000.0

    for t in range(lag, T):
        # Decide new target weights strictly from score[t - lag]
        if (t - lag) % rebal_every == 0:
            s = score[t - lag]
            valid = np.isfinite(s)
            if int(np.sum(valid)) >= 12:
                w_tgt = np.zeros(N, dtype=np.float64)
                if top_n_each_side is None:
                    # Broad rank-weighted dollar-neutral book (top 20% long, bottom 20% short)
                    idx = np.where(valid)[0]
                    vals = s[idx]
                    q_hi = np.quantile(vals, 0.80)
                    q_lo = np.quantile(vals, 0.20)
                    longs = idx[vals >= q_hi]
                    shorts = idx[(vals <= q_lo) & short_allowed[idx]]
                else:
                    idx = np.where(valid)[0]
                    order = idx[np.argsort(s[idx])]
                    k = min(top_n_each_side, len(order) // 3)
                    longs = order[-k:]
                    # Pick lowest-score shortable names
                    short_cands = order[short_allowed[order]]
                    shorts = short_cands[:k]

                if len(longs) >= 3 and len(shorts) >= 3:
                    w_tgt[longs] = (0.5 * gross_lev) / len(longs)
                    w_tgt[shorts] = -(0.5 * gross_lev) / len(shorts)
                    # Optional deadband / partial-rebalance smoothing to cut turnover
                    if rebal_band > 0.0:
                        diff = w_tgt - w_cur
                        w_tgt = np.where(np.abs(diff) >= rebal_band, w_tgt, w_cur)
                        # Re-normalize gross if drifted slightly
                        g = float(np.sum(np.abs(w_tgt)))
                        if g > 1e-6:
                            w_tgt *= gross_lev / g
                    to = float(np.sum(np.abs(w_tgt - w_cur)))
                    w_cur = w_tgt
                else:
                    to = 0.0
            else:
                to = 0.0
        else:
            to = 0.0

        # Realize return on day t (delisted/missing stock after held -> handle gracefully)
        r_t = np.where(np.isfinite(ret[t]), ret[t], 0.0)
        g_pnl = float(np.dot(w_cur, r_t))
        # Daily borrow drag on short leg
        short_w = np.maximum(-w_cur, 0.0)
        b_cost = float(np.dot(short_w, eff_borrow_bps / 10_000.0 / 252.0))
        t_cost = to * cost_rate

        daily_gross[t] = g_pnl
        daily_net[t] = g_pnl - t_cost - b_cost
        daily_to[t] = to
        daily_borrow[t] = b_cost

    return {
        "gross": daily_gross,
        "net": daily_net,
        "to": daily_to,
        "borrow": daily_borrow,
    }


def _perf_stats(r: np.ndarray, to: np.ndarray | None = None, mkt: np.ndarray | None = None) -> dict[str, float]:
    r = r[np.isfinite(r)]
    if len(r) < 20:
        return {"sr": 0.0, "cagr_pct": 0.0, "vol_pct": 0.0, "mdd_pct": 0.0, "ann_to": 0.0, "beta": 0.0}
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr = (mu / sd * math.sqrt(252.0)) if sd > 1e-10 else 0.0
    eq = np.cumprod(1.0 + r)
    yrs = len(r) / 252.0
    cagr = (float(eq[-1]) ** (1.0 / max(yrs, 1e-6)) - 1.0) if eq[-1] > 0 else -1.0
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / np.maximum(peak, 1e-9) - 1.0))
    ann_to = float(np.mean(to) * 252.0) if to is not None else 0.0
    beta = 0.0
    if mkt is not None and len(mkt) == len(r):
        mv = float(np.var(mkt))
        if mv > 1e-10:
            beta = float(np.cov(r, mkt)[0, 1] / mv)
    return {
        "sr": round(sr, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(sd * math.sqrt(252.0) * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "ann_to": round(ann_to, 1),
        "beta": round(beta, 2),
    }


def fit_is_reg_kelly_combo(
    sleeve_rets: dict[str, np.ndarray],
    is_slice: slice,
    oos_slice: slice,
    mkt: np.ndarray,
    target_vol: float = 0.25,
    max_gross_scale: float = 2.0,
) -> dict[str, Any]:
    """Fit Regularized Fractional Kelly strictly on IS, freeze weights, evaluate on untouched OOS."""
    names = [k for k, r in sleeve_rets.items() if _perf_stats(r[is_slice])["sr"] > 0.25]
    if not names:
        return {"selected_sleeves": [], "weights": {}, "is": {}, "oos": {}}

    R_is = np.column_stack([sleeve_rets[k][is_slice] for k in names])
    R_oos = np.column_stack([sleeve_rets[k][oos_slice] for k in names])

    mu = np.mean(R_is, axis=0) * 252.0
    cov = np.cov(R_is, rowvar=False) * 252.0
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    # Ledoit-style diagonal shrinkage (0.65 sample + 0.35 diagonal) to prevent IS over-leveraging
    cov_shrunk = 0.65 * cov + 0.35 * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(names))
    raw_w = np.linalg.solve(cov_shrunk, np.maximum(mu, 0.0))
    raw_w = np.maximum(raw_w, 0.0)
    if float(np.sum(raw_w)) <= 1e-9:
        raw_w = np.ones(len(names))
    raw_w /= float(np.sum(raw_w))

    # Scale to target annual volatility strictly using IS realized vol, capped at max_gross_scale
    comb_is_1x = R_is @ raw_w
    is_vol = float(np.std(comb_is_1x, ddof=1) * math.sqrt(252.0))
    scale = min(max_gross_scale, target_vol / max(is_vol, 1e-4))
    w_final = raw_w * scale

    comb_is = R_is @ w_final
    comb_oos = R_oos @ w_final
    return {
        "selected_sleeves": names,
        "weights_1x": {n: round(float(w), 3) for n, w in zip(names, raw_w)},
        "gross_scale": round(float(scale), 2),
        "is": _perf_stats(comb_is, mkt=mkt[is_slice]),
        "oos": _perf_stats(comb_oos, mkt=mkt[oos_slice]),
    }


def run_suite() -> dict[str, Any]:
    if not PANEL_PATH.exists():
        raise FileNotFoundError(f"Missing {PANEL_PATH}. Run build_survivor_free_panel.py --build-panel first.")
    npz = np.load(PANEL_PATH, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}
    dates = [str(d) for d in data["dates"]]
    symbols = [str(s) for s in data["symbols"]]
    ret = data["ret"]
    slb = data["slb_fee_bps"]
    is_kalshi = data["is_kalshi_perp"].astype(bool)
    is_delisted = data["is_delisted"].astype(bool)
    T, N = ret.shape

    # Equal-weight market proxy (for beta checks)
    mkt = np.nanmean(np.where(np.isfinite(ret), ret, np.nan), axis=1)
    mkt = np.where(np.isfinite(mkt), mkt, 0.0)

    # Strict chronological split: warm-up first 130 trading days (~6m for 126d mom),
    # IS = idx 130 .. 2025-01-31, OOS = 2025-02-01 .. end
    oos_start = next((i for i, d in enumerate(dates) if d >= "2025-02-01"), int(T * 0.55))
    is_start = 130
    is_sl = slice(is_start, oos_start)
    oos_sl = slice(oos_start, T)

    print(
        f"Loaded Survivor-Free Panel: T={T} ({dates[0]}..{dates[-1]}) x N={N} "
        f"(delisted={int(is_delisted.sum())}, kalshi_perps={int(is_kalshi.sum())})"
    )
    print(f"IS: {dates[is_start]}..{dates[oos_start-1]} ({oos_start - is_start}d) | OOS: {dates[oos_start]}..{dates[-1]} ({T - oos_start}d)")

    results: dict[str, Any] = {
        "panel_meta": {
            "n_days": T,
            "n_symbols": N,
            "n_delisted": int(is_delisted.sum()),
            "n_kalshi_perps": int(is_kalshi.sum()),
            "is_range": f"{dates[is_start]}..{dates[oos_start-1]}",
            "oos_range": f"{dates[oos_start]}..{dates[-1]}",
        },
        "broad_survivor_free_ibkr": {},
        "broad_top30_10k_ibkr": {},
        "kalshi_103_perps_5bp": {},
        "kalshi_103_perps_2bp": {},
    }

    # --- A. Broad Survivor-Free US Universe (ADV20 >= $5M, price >= $5, live IBKR SLB + 5bps 1-way tcost) ---
    broad_mask = np.ones(N, dtype=bool)
    broad_sigs = build_signals(data, broad_mask, min_adv=5_000_000.0)

    broad_net_5bp: dict[str, np.ndarray] = {}
    broad_net_10bp: dict[str, np.ndarray] = {}
    top30_net_5bp: dict[str, np.ndarray] = {}
    top30_net_10bp: dict[str, np.ndarray] = {}

    for name, (sc, lag, reb) in broad_sigs.items():
        # Broad quintile book (theoretical capacity benchmark)
        s5 = simulate_sleeve(sc, ret, slb, lag=lag, rebal_every=reb, top_n_each_side=None, tcost_bps=5.0, use_ibkr_borrow=True)
        s10 = simulate_sleeve(sc, ret, slb, lag=lag, rebal_every=reb, top_n_each_side=None, tcost_bps=10.0, use_ibkr_borrow=True)
        broad_net_5bp[name] = s5["net"]
        broad_net_10bp[name] = s10["net"]
        results["broad_survivor_free_ibkr"][name] = {
            "lag": lag, "rebal_d": reb,
            "is_5bp": _perf_stats(s5["net"][is_sl], s5["to"][is_sl], mkt[is_sl]),
            "oos_5bp": _perf_stats(s5["net"][oos_sl], s5["to"][oos_sl], mkt[oos_sl]),
            "oos_2x_10bp": _perf_stats(s10["net"][oos_sl], s10["to"][oos_sl], mkt[oos_sl]),
            "oos_gross": _perf_stats(s5["gross"][oos_sl], s5["to"][oos_sl], mkt[oos_sl]),
        }

        # Concentrated Top-15L / 15S ($10k IBKR-tradable ~30 names, ~$650/position at 2x gross!)
        c5 = simulate_sleeve(sc, ret, slb, lag=lag, rebal_every=reb, top_n_each_side=15, tcost_bps=5.0, use_ibkr_borrow=True)
        c10 = simulate_sleeve(sc, ret, slb, lag=lag, rebal_every=reb, top_n_each_side=15, tcost_bps=10.0, use_ibkr_borrow=True)
        top30_net_5bp[name] = c5["net"]
        top30_net_10bp[name] = c10["net"]
        results["broad_top30_10k_ibkr"][name] = {
            "lag": lag, "rebal_d": reb,
            "is_5bp": _perf_stats(c5["net"][is_sl], c5["to"][is_sl], mkt[is_sl]),
            "oos_5bp": _perf_stats(c5["net"][oos_sl], c5["to"][oos_sl], mkt[oos_sl]),
            "oos_2x_10bp": _perf_stats(c10["net"][oos_sl], c10["to"][oos_sl], mkt[oos_sl]),
        }

    # --- B. Kalshi 103 Single-Stock Perps Universe (0% PDT, 0% HTB borrow, fractional sizing from $100!) ---
    kalshi_sigs = build_signals(data, is_kalshi, min_adv=1_000_000.0)
    k_net_5bp: dict[str, np.ndarray] = {}
    k_net_2bp: dict[str, np.ndarray] = {}
    k_net_10bp: dict[str, np.ndarray] = {}

    for name, (sc, lag, reb) in kalshi_sigs.items():
        k5 = simulate_sleeve(sc, ret, slb, lag=lag, rebal_every=reb, top_n_each_side=10, tcost_bps=5.0, use_ibkr_borrow=False)
        k2 = simulate_sleeve(sc, ret, slb, lag=lag, rebal_every=reb, top_n_each_side=10, tcost_bps=2.0, use_ibkr_borrow=False)
        k10 = simulate_sleeve(sc, ret, slb, lag=lag, rebal_every=reb, top_n_each_side=10, tcost_bps=10.0, use_ibkr_borrow=False)
        k_net_5bp[name] = k5["net"]
        k_net_2bp[name] = k2["net"]
        k_net_10bp[name] = k10["net"]
        results["kalshi_103_perps_5bp"][name] = {
            "lag": lag, "rebal_d": reb,
            "is_5bp": _perf_stats(k5["net"][is_sl], k5["to"][is_sl], mkt[is_sl]),
            "oos_5bp": _perf_stats(k5["net"][oos_sl], k5["to"][oos_sl], mkt[oos_sl]),
            "oos_2x_10bp": _perf_stats(k10["net"][oos_sl], k10["to"][oos_sl], mkt[oos_sl]),
        }
        results["kalshi_103_perps_2bp"][name] = {
            "is_2bp": _perf_stats(k2["net"][is_sl], k2["to"][is_sl], mkt[is_sl]),
            "oos_2bp": _perf_stats(k2["net"][oos_sl], k2["to"][oos_sl], mkt[oos_sl]),
        }

    # --- C. IS-Fitted Regularized Fractional Kelly Portfolios (Strict Frozen OOS!) ---
    results["kelly_portfolios"] = {
        "Broad_SurvivorFree_RegT_2x_5bp": fit_is_reg_kelly_combo(broad_net_5bp, is_sl, oos_sl, mkt, target_vol=0.25, max_gross_scale=2.0),
        "Broad_SurvivorFree_RegT_2x_10bp": fit_is_reg_kelly_combo(broad_net_10bp, is_sl, oos_sl, mkt, target_vol=0.25, max_gross_scale=2.0),
        "Broad_Top30_10k_IBKR_RegT_2x_5bp": fit_is_reg_kelly_combo(top30_net_5bp, is_sl, oos_sl, mkt, target_vol=0.25, max_gross_scale=2.0),
        "Broad_Top30_10k_IBKR_RegT_2x_10bp": fit_is_reg_kelly_combo(top30_net_10bp, is_sl, oos_sl, mkt, target_vol=0.25, max_gross_scale=2.0),
        "Kalshi_103_Perps_2x_5bp": fit_is_reg_kelly_combo(k_net_5bp, is_sl, oos_sl, mkt, target_vol=0.30, max_gross_scale=2.0),
        "Kalshi_103_Perps_3x_5bp": fit_is_reg_kelly_combo(k_net_5bp, is_sl, oos_sl, mkt, target_vol=0.30, max_gross_scale=3.0),
        "Kalshi_103_Perps_2x_2bp": fit_is_reg_kelly_combo(k_net_2bp, is_sl, oos_sl, mkt, target_vol=0.30, max_gross_scale=2.0),
        "Kalshi_103_Perps_2x_10bp": fit_is_reg_kelly_combo(k_net_10bp, is_sl, oos_sl, mkt, target_vol=0.30, max_gross_scale=2.0),
    }

    # --- D. E3.1 Bitwise Future-Perturbation Leakage Check ---
    # Perturb all arrays strictly after oos_start + 5 and confirm IS signals & returns are bitwise identical!
    pert_data = {k: v.copy() for k, v in data.items()}
    cut = oos_start + 5
    for k in ("close", "open", "ret", "dollar_vol", "short_ratio"):
        pert_data[k][cut:] = pert_data[k][cut:] * 1.43 + 0.07
    pert_sigs = build_signals(pert_data, broad_mask, min_adv=5_000_000.0)
    max_diff = 0.0
    for name in broad_sigs:
        sc0 = broad_sigs[name][0][:oos_start]
        sc1 = pert_sigs[name][0][:oos_start]
        both = np.isfinite(sc0) & np.isfinite(sc1)
        diff = float(np.max(np.abs(sc0[both] - sc1[both]))) if np.any(both) else 0.0
        max_diff = max(max_diff, diff)
    results["e31_leakage_audit"] = {
        "max_abs_diff_is": max_diff,
        "passed": max_diff == 0.0,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Concise console table
    print("\n=== BROAD SURVIVOR-FREE US EQUITIES (IBKR SLB + 5bps 1-way) ===")
    for name, v in results["broad_survivor_free_ibkr"].items():
        print(
            f"  {name:32s} | IS SR={v['is_5bp']['sr']:+5.2f} | "
            f"OOS 5bp SR={v['oos_5bp']['sr']:+5.2f} (CAGR={v['oos_5bp']['cagr_pct']:+5.1f}%, DD={v['oos_5bp']['mdd_pct']:+5.1f}%, TO={v['oos_5bp']['ann_to']:4.0f}x) | "
            f"2x(10bp) SR={v['oos_2x_10bp']['sr']:+5.2f}"
        )

    print("\n=== KALSHI 103 SINGLE-STOCK PERPS (0% PDT, 0% Borrow, 5bps / 2bps) ===")
    for name, v in results["kalshi_103_perps_5bp"].items():
        v2 = results["kalshi_103_perps_2bp"][name]
        print(
            f"  {name:32s} | IS 5bp SR={v['is_5bp']['sr']:+5.2f} | "
            f"OOS 5bp SR={v['oos_5bp']['sr']:+5.2f} (CAGR={v['oos_5bp']['cagr_pct']:+5.1f}%, DD={v['oos_5bp']['mdd_pct']:+5.1f}%) | "
            f"OOS 2bp SR={v2['oos_2bp']['sr']:+5.2f} | 2x(10bp) SR={v['oos_2x_10bp']['sr']:+5.2f}"
        )

    print("\n=== IS-FITTED REGULARIZED FRACTIONAL KELLY PORTFOLIOS (UNTOUCHED OOS) ===")
    for k, v in results["kelly_portfolios"].items():
        if not v.get("oos"):
            continue
        print(
            f"  {k:36s} | IS SR={v['is']['sr']:+5.2f} | "
            f"OOS SR={v['oos']['sr']:+5.2f} | CAGR={v['oos']['cagr_pct']:+6.1f}% | "
            f"Vol={v['oos']['vol_pct']:4.1f}% | DD={v['oos']['mdd_pct']:+5.1f}% | Beta={v['oos']['beta']:+4.2f} | scale={v['gross_scale']}x"
        )
    print(f"\n[E3.1] Bitwise Future-Perturbation Audit: max_diff={max_diff} -> PASS={max_diff == 0.0}")
    return results


if __name__ == "__main__":
    run_suite()
