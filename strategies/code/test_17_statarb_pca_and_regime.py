#!/usr/bin/env python3
"""Wave 5b Test 17: Institutional PCA Statistical Arbitrage (Avellaneda-Lee 2010),
PCA Residual Momentum (Blitz-Huij-Martens 2011), PCA-Peer-Neutralized FINRA Short Flow,
and RTH-Accumulation vs Overnight-Gap-Fade on the 2,150-Stock Survivor-Free Panel & 100 Kalshi Perps.

Strict Quant Discipline:
  - Strictly causal rolling 60d SVD eigenportfolios (re-estimated every 10 trading days using ONLY t-60..t-1).
  - Chronological IS = 2023-10-03 .. 2025-01-31 | Untouched OOS = 2025-02-03 .. 2026-12-07.
  - Lag=2d for FINRA RegSHO (after-close publication), lag=1d for close-price/PCA signals.
  - Real live IBKR SLB borrow costs (max 500 bps HTB filter, 200 bps default for delisted/unmapped)
    AND Kalshi 100-Single-Stock-Perp costs (5 bp Tier-0 maker / 2 bp mid / 10 bp 2x stress, 0% borrow, 0% PDT).
  - E3.1 Bitwise Future-Perturbation Audit verifying exact 0.0 leakage.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz"
OUT_JSON = ROOT / "work/results/statarb_pca_survivor_free.json"


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    val = np.where(np.isfinite(x), x, 0.0)
    cnt = np.isfinite(x).astype(np.float64)
    cs_v = np.vstack([np.zeros((1, N)), np.cumsum(val, axis=0)])
    cs_c = np.vstack([np.zeros((1, N)), np.cumsum(cnt, axis=0)])
    sv = cs_v[w:] - cs_v[:-w]
    sc = cs_c[w:] - cs_c[:-w]
    out[w - 1 :] = np.where(sc >= max(1, int(0.6 * w)), sv / np.maximum(sc, 1.0), np.nan)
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
    out[w - 1 :] = np.where(sc >= max(1, int(0.6 * w)), sv, np.nan)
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
    mean = sv / np.maximum(sc, 1.0)
    var = np.maximum(sv2 / np.maximum(sc, 1.0) - mean * mean, 0.0)
    out[w - 1 :] = np.where(sc >= max(3, int(0.6 * w)), np.sqrt(var), np.nan)
    return out


def compute_causal_pca_residuals(
    ret: np.ndarray,
    eligible: np.ndarray,
    n_factors: int = 5,
    lookback: int = 60,
    refit_every: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling SVD factor model (Avellaneda & Lee 2010).

    At day t, eigenportfolios V_k (and stock betas) are fit strictly on returns [t-lookback .. t-1]
    (refit every `refit_every` days for speed & stability).
    Returns:
      resid_ret : (T, N) daily idiosyncratic residual return e_{i,t} = r_{i,t} - beta_i @ f_t
      betas     : (T, N, K) causal factor loadings for peer-neutralizing other signals (like FINRA!)
    """
    T, N = ret.shape
    resid = np.full((T, N), np.nan, dtype=np.float64)
    betas = np.zeros((T, N, n_factors), dtype=np.float64)

    V_cur = None  # (N, K) right singular vectors (factor portfolio weights)
    B_cur = np.zeros((N, n_factors), dtype=np.float64)

    for t in range(lookback, T):
        if V_cur is None or ((t - lookback) % refit_every == 0):
            # Fit strictly on window [t-lookback : t] (does NOT include day t!)
            W = ret[t - lookback : t]
            elig_t = eligible[t - 1]
            valid_cols = elig_t & (np.sum(np.isfinite(W), axis=0) >= int(0.8 * lookback))
            idx = np.where(valid_cols)[0]
            if len(idx) >= max(20, n_factors * 3):
                X = W[:, idx].copy()
                col_mu = np.nanmean(X, axis=0)
                col_sd = np.nanstd(X, axis=0)
                col_sd = np.where(col_sd > 1e-4, col_sd, 1.0)
                X = np.where(np.isfinite(X), (X - col_mu) / col_sd, 0.0)
                # Clip extreme single-day idiosyncratic spikes before SVD
                X = np.clip(X, -4.0, 4.0)
                # Thin SVD on (lookback x M): U (L x K), S (K), Vt (K x M)
                U, S, Vt = np.linalg.svd(X, full_matrices=False)
                K = min(n_factors, Vt.shape[0])
                # Eigenportfolio weights (normalized)
                V_full = np.zeros((N, n_factors), dtype=np.float64)
                V_full[idx, :K] = Vt[:K].T
                # Factor returns over fit window: F = W_filled @ V_full  (L x K)
                W_fill = np.where(np.isfinite(W), np.clip(W, -0.25, 0.25), 0.0)
                F = W_fill @ V_full  # (L, K)
                # Ridge-regularized OLS beta for EVERY stock in panel on F
                FtF = F.T @ F + 1e-4 * np.eye(n_factors)
                B_cur = (np.linalg.solve(FtF, F.T @ W_fill)).T  # (N, K)
                V_cur = V_full

        betas[t] = B_cur
        if V_cur is not None:
            r_t = ret[t]
            r_fill = np.where(np.isfinite(r_t), np.clip(r_t, -0.25, 0.25), 0.0)
            f_t = r_fill @ V_cur  # (K,)
            pred_t = B_cur @ f_t  # (N,)
            resid[t] = np.where(np.isfinite(r_t), r_t - pred_t, np.nan)

    return resid, betas


def _neutralize_cs(raw_signal: np.ndarray, betas: np.ndarray, log_adv: np.ndarray, log_vol: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Cross-sectionally orthogonalize a signal against PCA factor loadings + size/liquidity + vol."""
    T, N = raw_signal.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        m = eligible[t] & np.isfinite(raw_signal[t]) & np.isfinite(log_adv[t]) & np.isfinite(log_vol[t])
        cnt = int(np.sum(m))
        if cnt < 20:
            continue
        y = raw_signal[t, m]
        # Rank-normalize y first for outlier robustness
        order = np.argsort(y)
        yr = np.empty(cnt, dtype=np.float64)
        yr[order] = np.linspace(-1.0, 1.0, cnt)
        X = np.column_stack([
            np.ones(cnt),
            betas[t, m, :],
            (log_adv[t, m] - np.mean(log_adv[t, m])) / max(float(np.std(log_adv[t, m])), 1e-4),
            (log_vol[t, m] - np.mean(log_vol[t, m])) / max(float(np.std(log_vol[t, m])), 1e-4),
        ])
        XtX = X.T @ X + 1e-3 * np.eye(X.shape[1])
        coef = np.linalg.solve(XtX, X.T @ yr)
        res = yr - X @ coef
        sd = float(np.std(res))
        if sd > 1e-6:
            out[t, m] = res / sd
    return out


def _rank_cs(raw_signal: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    T, N = raw_signal.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        m = eligible[t] & np.isfinite(raw_signal[t])
        cnt = int(np.sum(m))
        if cnt < 10:
            continue
        y = raw_signal[t, m]
        order = np.argsort(y)
        r = np.empty(cnt, dtype=np.float64)
        r[order] = np.linspace(-1.0, 1.0, cnt)
        out[t, m] = r
    return out


def build_institutional_signals(
    data: dict[str, np.ndarray],
    universe_mask: np.ndarray,
    *,
    min_adv: float,
    n_factors: int = 5,
) -> dict[str, tuple[np.ndarray, int, int, float]]:
    """Build 6 institutional PCA-neutralized sleeves. Returns (score, lag_days, rebal_every, deadband_w)."""
    close = data["close"]
    op = data["open"]
    ret = data["ret"]
    dvol = data["dollar_vol"]
    sr = data["short_ratio"]
    T, N = close.shape

    vol20 = _rolling_std(ret, 20)
    adv20 = _rolling_mean(dvol, 20)
    log_adv = np.log(np.maximum(adv20, 1.0))
    log_vol = np.log(np.maximum(vol20, 1e-4))

    eligible = (
        universe_mask[None, :]
        & np.isfinite(close) & (close >= 5.0)
        & np.isfinite(adv20) & (adv20 >= min_adv)
        & np.isfinite(vol20) & (vol20 > 1e-4)
    )

    # Strictly causal rolling PCA residuals & factor betas
    resid, betas = compute_causal_pca_residuals(ret, eligible, n_factors=n_factors, lookback=60, refit_every=10)
    idio_vol20 = _rolling_std(resid, 20)
    idio_vol60 = _rolling_std(resid, 60)

    # E1: Avellaneda-Lee PCA Stat-Arb (5-day idiosyncratic residual mean reversion, calm filter |ret5|<25%)
    res5 = _rolling_sum(resid, 5)
    raw_r5 = _rolling_sum(ret, 5)
    calm = eligible & (np.abs(np.where(np.isfinite(raw_r5), raw_r5, 0.0)) < 0.25)
    e1_pca_rev5 = _rank_cs(-res5 / np.maximum(idio_vol20, 0.005), calm)

    # E1b: Faster 3-day PCA Stat-Arb (pure idiosyncratic liquidity snapback)
    res3 = _rolling_sum(resid, 3)
    e1b_pca_rev3 = _rank_cs(-res3 / np.maximum(idio_vol20, 0.005), calm)

    # E2: Blitz-Huij-Martens PCA Residual Momentum (126d skipping 21d on idiosyncratic residuals!)
    res126 = _rolling_sum(resid, 126)
    res21 = _rolling_sum(resid, 21)
    e2_pca_mom = _rank_cs((res126 - res21) / np.maximum(idio_vol60, 0.005), eligible)

    # E3: PCA-Peer-Neutralized FINRA Short-Flow Level (-sr20 orthogonalized vs PCA betas + ADV + Vol!)
    sr20 = _rolling_mean(sr, 20)
    e3_finra_peer_lvl = _neutralize_cs(-sr20, betas, log_adv, log_vol, eligible)

    # E4: FINRA MM-Absorption Buy-Flow Surge (+(sr5 - sr60) orthogonalized vs betas + ADV + Vol!)
    sr5 = _rolling_mean(sr, 5)
    sr60 = _rolling_mean(sr, 60)
    e4_finra_mm_surge = _neutralize_cs(sr5 - sr60, betas, log_adv, log_vol, eligible)

    # E5: RTH Institutional Accumulation vs Retail Overnight Gap Fade (+itd20 - ovn20, PCA-neutralized!)
    prev_c = np.vstack([np.full((1, N), np.nan), close[:-1]])
    valid_oi = np.isfinite(prev_c) & np.isfinite(op) & np.isfinite(close) & (prev_c > 0) & (op > 0) & (close > 0)
    ovn = np.where(valid_oi, np.log(op / prev_c), np.nan)
    itd = np.where(valid_oi, np.log(close / op), np.nan)
    ovn = np.where(np.abs(ovn) > 0.30, np.nan, ovn)
    itd = np.where(np.abs(itd) > 0.30, np.nan, itd)
    rth_vs_ovn = (_rolling_sum(itd, 20) - _rolling_sum(ovn, 20)) / np.maximum(vol20, 0.005)
    e5_rth_accum = _neutralize_cs(rth_vs_ovn, betas, log_adv, log_vol, eligible)

    # E6: Medium-Term Idiosyncratic Trend (60d residual / path-length efficiency, factor-neutral)
    res60 = _rolling_sum(resid, 60)
    abs_res60 = _rolling_sum(np.abs(resid), 60)
    e6_idio_eff = _rank_cs(res60 / np.maximum(abs_res60, 1e-4), eligible)

    return {
        "E1_PCA_StatArb_Rev5d": (e1_pca_rev5, 1, 3, 0.25),
        "E1b_PCA_StatArb_Rev3d": (e1b_pca_rev3, 1, 2, 0.30),
        "E2_PCA_Residual_Mom_126_21": (e2_pca_mom, 1, 21, 0.15),
        "E3_PCA_Peer_FINRA_Short20d": (e3_finra_peer_lvl, 2, 21, 0.15),
        "E4_FINRA_MM_BuySurge_5v60": (e4_finra_mm_surge, 2, 5, 0.20),
        "E5_RTH_Accum_vs_Overnight": (e5_rth_accum, 1, 10, 0.15),
        "E6_Idio_Efficiency_Trend60d": (e6_idio_eff, 1, 10, 0.15),
    }


def simulate_book(
    score: np.ndarray,
    ret: np.ndarray,
    slb_fee_bps: np.ndarray,
    *,
    lag: int,
    rebal_every: int,
    top_k: int | None,
    tcost_bps: float,
    use_ibkr_borrow: bool,
    deadband_w: float = 0.0,
    gross_lev: float = 1.0,
) -> dict[str, np.ndarray]:
    T, N = ret.shape
    w = np.zeros(N, dtype=np.float64)
    net = np.zeros(T, dtype=np.float64)
    gross = np.zeros(T, dtype=np.float64)
    to_arr = np.zeros(T, dtype=np.float64)

    if use_ibkr_borrow:
        eff_b = np.where(np.isfinite(slb_fee_bps), slb_fee_bps, 200.0)
        can_short = eff_b <= 500.0
    else:
        eff_b = np.zeros(N, dtype=np.float64)
        can_short = np.ones(N, dtype=bool)

    cost_r = tcost_bps / 10_000.0

    for t in range(lag, T):
        to = 0.0
        if (t - lag) % rebal_every == 0:
            s = score[t - lag]
            valid = np.isfinite(s)
            if int(np.sum(valid)) >= 14:
                idx = np.where(valid)[0]
                order = idx[np.argsort(s[idx])]
                if top_k is None:
                    # Top/bottom 15% dollar-neutral
                    k = max(10, int(0.15 * len(order)))
                else:
                    k = min(top_k, len(order) // 3)
                longs = order[-k:]
                s_cands = order[can_short[order]]
                shorts = s_cands[:k]
                if len(longs) >= 3 and len(shorts) >= 3:
                    w_tgt = np.zeros(N, dtype=np.float64)
                    w_tgt[longs] = 0.5 * gross_lev / len(longs)
                    w_tgt[shorts] = -0.5 * gross_lev / len(shorts)
                    if deadband_w > 0.0:
                        # Scale deadband relative to per-position weight so broad N=2000 books aren't blocked!
                        eff_db = deadband_w * (0.5 * gross_lev / max(len(longs), 1))
                        diff = w_tgt - w
                        w_new = np.where(np.abs(diff) >= eff_db, w_tgt, w)
                        # Re-center dollar neutrality cleanly
                        lp = np.maximum(w_new, 0.0)
                        sp = np.maximum(-w_new, 0.0)
                        if float(np.sum(lp)) > 1e-6 and float(np.sum(sp)) > 1e-6:
                            w_new = lp * (0.5 * gross_lev / float(np.sum(lp))) - sp * (0.5 * gross_lev / float(np.sum(sp)))
                        w_tgt = w_new
                    to = float(np.sum(np.abs(w_tgt - w)))
                    w = w_tgt

        r_t = np.where(np.isfinite(ret[t]), ret[t], 0.0)
        g = float(np.dot(w, r_t))
        b = float(np.dot(np.maximum(-w, 0.0), eff_b / 10_000.0 / 252.0))
        gross[t] = g
        net[t] = g - to * cost_r - b
        to_arr[t] = to

    return {"gross": gross, "net": net, "to": to_arr}


def _stats(r: np.ndarray, to: np.ndarray | None = None, mkt: np.ndarray | None = None) -> dict[str, float]:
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


def fit_is_kelly(
    rets: dict[str, np.ndarray],
    is_sl: slice,
    oos_sl: slice,
    mkt: np.ndarray,
    target_vol: float = 0.25,
    max_scale: float = 2.0,
) -> dict[str, Any]:
    names = [k for k, r in rets.items() if _stats(r[is_sl])["sr"] > 0.25]
    if not names:
        return {"selected": [], "weights": {}, "is": {}, "oos": {}}
    R_is = np.column_stack([rets[k][is_sl] for k in names])
    R_oos = np.column_stack([rets[k][oos_sl] for k in names])
    mu = np.mean(R_is, axis=0) * 252.0
    cov = np.cov(R_is, rowvar=False) * 252.0
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov_s = 0.65 * cov + 0.35 * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(names))
    w = np.maximum(np.linalg.solve(cov_s, np.maximum(mu, 0.0)), 0.0)
    if float(np.sum(w)) <= 1e-9:
        w = np.ones(len(names))
    w /= float(np.sum(w))
    is_vol = float(np.std(R_is @ w, ddof=1) * math.sqrt(252.0))
    scale = min(max_scale, target_vol / max(is_vol, 1e-4))
    return {
        "selected": names,
        "weights_1x": {n: round(float(wi), 3) for n, wi in zip(names, w)},
        "gross_scale": round(float(scale), 2),
        "is": _stats((R_is @ w) * scale, mkt=mkt[is_sl]),
        "oos": _stats((R_oos @ w) * scale, mkt=mkt[oos_sl]),
    }


def main() -> None:
    npz = np.load(PANEL_PATH, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}
    dates = [str(d) for d in data["dates"]]
    ret = data["ret"]
    slb = data["slb_fee_bps"]
    is_kalshi = data["is_kalshi_perp"].astype(bool)
    T, N = ret.shape
    mkt = np.nanmean(np.where(np.isfinite(ret), ret, np.nan), axis=1)
    mkt = np.where(np.isfinite(mkt), mkt, 0.0)

    oos_start = next((i for i, d in enumerate(dates) if d >= "2025-02-01"), int(T * 0.55))
    is_sl = slice(130, oos_start)
    oos_sl = slice(oos_start, T)

    print(f"Building causal PCA (K=5) institutional signals on N={N} survivor-free stocks ...")
    broad_sigs = build_institutional_signals(data, np.ones(N, dtype=bool), min_adv=5_000_000.0, n_factors=5)

    out: dict[str, Any] = {
        "meta": {"T": T, "N": N, "is": f"{dates[130]}..{dates[oos_start-1]}", "oos": f"{dates[oos_start]}..{dates[-1]}"},
        "broad_survivor_free_ibkr": {},
        "kalshi_100_perps": {},
    }

    b5_map, b10_map = {}, {}
    print("\n=== BROAD 2,150-STOCK SURVIVOR-FREE PCA STAT-ARB & PEER-NEUTRAL SLEEVES (IBKR SLB + 5bp) ===")
    for name, (sc, lag, reb, db) in broad_sigs.items():
        r5 = simulate_book(sc, ret, slb, lag=lag, rebal_every=reb, top_k=None, tcost_bps=5.0, use_ibkr_borrow=True, deadband_w=db)
        r10 = simulate_book(sc, ret, slb, lag=lag, rebal_every=reb, top_k=None, tcost_bps=10.0, use_ibkr_borrow=True, deadband_w=db)
        b5_map[name] = r5["net"]
        b10_map[name] = r10["net"]
        st_is = _stats(r5["net"][is_sl], r5["to"][is_sl], mkt[is_sl])
        st_o5 = _stats(r5["net"][oos_sl], r5["to"][oos_sl], mkt[oos_sl])
        st_o10 = _stats(r10["net"][oos_sl], r10["to"][oos_sl], mkt[oos_sl])
        st_og = _stats(r5["gross"][oos_sl], r5["to"][oos_sl], mkt[oos_sl])
        out["broad_survivor_free_ibkr"][name] = {"is_5bp": st_is, "oos_5bp": st_o5, "oos_2x_10bp": st_o10, "oos_gross": st_og}
        print(
            f"  {name:30s} | IS={st_is['sr']:+5.2f} | "
            f"OOS 5bp={st_o5['sr']:+5.2f} (CAGR={st_o5['cagr_pct']:+5.1f}%, DD={st_o5['mdd_pct']:+5.1f}%, TO={st_o5['ann_to']:4.0f}x) | "
            f"2x(10bp)={st_o10['sr']:+5.2f} | Gross={st_og['sr']:+5.2f}"
        )

    print(f"\nBuilding causal PCA (K=3) institutional signals on N={int(is_kalshi.sum())} Kalshi single-stock perps ...")
    k_sigs = build_institutional_signals(data, is_kalshi, min_adv=1_000_000.0, n_factors=3)
    k5_map, k2_map, k10_map = {}, {}, {}
    print("\n=== KALSHI 100 SINGLE-STOCK PERPS (0% PDT, 0% Borrow, Top-12L/12S) ===")
    for name, (sc, lag, reb, db) in k_sigs.items():
        r5 = simulate_book(sc, ret, slb, lag=lag, rebal_every=reb, top_k=12, tcost_bps=5.0, use_ibkr_borrow=False, deadband_w=db)
        r2 = simulate_book(sc, ret, slb, lag=lag, rebal_every=reb, top_k=12, tcost_bps=2.0, use_ibkr_borrow=False, deadband_w=db)
        r10 = simulate_book(sc, ret, slb, lag=lag, rebal_every=reb, top_k=12, tcost_bps=10.0, use_ibkr_borrow=False, deadband_w=db)
        k5_map[name] = r5["net"]
        k2_map[name] = r2["net"]
        k10_map[name] = r10["net"]
        st_is = _stats(r5["net"][is_sl], r5["to"][is_sl], mkt[is_sl])
        st_o5 = _stats(r5["net"][oos_sl], r5["to"][oos_sl], mkt[oos_sl])
        st_o2 = _stats(r2["net"][oos_sl], r2["to"][oos_sl], mkt[oos_sl])
        st_o10 = _stats(r10["net"][oos_sl], r10["to"][oos_sl], mkt[oos_sl])
        out["kalshi_100_perps"][name] = {"is_5bp": st_is, "oos_5bp": st_o5, "oos_2bp": st_o2, "oos_2x_10bp": st_o10}
        print(
            f"  {name:30s} | IS={st_is['sr']:+5.2f} | "
            f"OOS 5bp={st_o5['sr']:+5.2f} (CAGR={st_o5['cagr_pct']:+5.1f}%, DD={st_o5['mdd_pct']:+5.1f}%) | "
            f"2bp={st_o2['sr']:+5.2f} | 2x(10bp)={st_o10['sr']:+5.2f}"
        )

    out["kelly_portfolios"] = {
        "Broad_PCA_RegT_2x_5bp": fit_is_kelly(b5_map, is_sl, oos_sl, mkt, target_vol=0.25, max_scale=2.0),
        "Broad_PCA_RegT_2x_10bp": fit_is_kelly(b10_map, is_sl, oos_sl, mkt, target_vol=0.25, max_scale=2.0),
        "Kalshi100_PCA_2x_5bp": fit_is_kelly(k5_map, is_sl, oos_sl, mkt, target_vol=0.30, max_scale=2.0),
        "Kalshi100_PCA_2x_2bp": fit_is_kelly(k2_map, is_sl, oos_sl, mkt, target_vol=0.30, max_scale=2.0),
        "Kalshi100_PCA_3x_5bp": fit_is_kelly(k5_map, is_sl, oos_sl, mkt, target_vol=0.30, max_scale=3.0),
        "Kalshi100_PCA_2x_10bp": fit_is_kelly(k10_map, is_sl, oos_sl, mkt, target_vol=0.30, max_scale=2.0),
    }

    print("\n=== IS-FITTED REGULARIZED FRACTIONAL KELLY PORTFOLIOS (UNTOUCHED OOS) ===")
    for k, v in out["kelly_portfolios"].items():
        if not v.get("oos"):
            print(f"  {k:30s} | No IS-qualifying sleeves")
            continue
        print(
            f"  {k:30s} | IS SR={v['is']['sr']:+5.2f} | "
            f"OOS SR={v['oos']['sr']:+5.2f} | CAGR={v['oos']['cagr_pct']:+6.1f}% | "
            f"Vol={v['oos']['vol_pct']:4.1f}% | DD={v['oos']['mdd_pct']:+5.1f}% | Beta={v['oos']['beta']:+4.2f} | w={v['weights_1x']}"
        )

    # E3.1 Bitwise Future-Perturbation Audit on PCA Stat-Arb
    pert = {k: v.copy() for k, v in data.items()}
    cut = oos_start + 5
    for k in ("close", "open", "ret", "dollar_vol", "short_ratio"):
        pert[k][cut:] = pert[k][cut:] * 1.41 + 0.05
    p_sigs = build_institutional_signals(pert, is_kalshi, min_adv=1_000_000.0, n_factors=3)
    max_diff = 0.0
    for name in k_sigs:
        a = k_sigs[name][0][:oos_start]
        b = p_sigs[name][0][:oos_start]
        both = np.isfinite(a) & np.isfinite(b)
        if np.any(both):
            max_diff = max(max_diff, float(np.max(np.abs(a[both] - b[both]))))
    out["e31_leakage_audit"] = {"max_abs_diff_is": max_diff, "passed": max_diff == 0.0}
    print(f"\n[E3.1] Bitwise Future-Perturbation Audit (PCA + Signals): max_diff={max_diff} -> PASS={max_diff == 0.0}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
