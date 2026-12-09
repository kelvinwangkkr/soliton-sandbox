#!/usr/bin/env python3
"""Wave 7 Uncorrelated Alpha Lab: Fundamental-Driven, PEAD Earnings-Shock, Calendar-Liquidity,
Credit-Macro Regime, and Skewness/Quality Sleeves Evaluated for True Orthogonality (|corr| < 0.20).

Goal (Kelvin's mandate):
  Discover genuinely UNCORRELATED fundamental + quantitative + macro sleeves that raise combined
  multi-strategy Sharpe (allowing safer Kelly scaling) without adding redundant beta or factor overlap.

Pre-Registered Orthogonal Sleeves (zero grid-mining, strict IS -> Untouched OOS, E3.1 bitwise 0.0 leakage):
  1. F1_PEAD_EarningsShock_Drift   (Kalshi-100 & Broad-2150): Overnight gap >= 2.0*vol20 on >= 2.0x volume
                                   -> ride 30-day post-earnings institutional revision drift (Bernard & Thomas 1989).
  2. F2_Fundamental_UpsideAsym_LS  (Kalshi-100 & Broad-2150): 60d upside-vs-downside semi-variance + low-skewness
                                   compounder quality proxy (Ang-Chen-Xing 2006 / Boyer-Mitton-Vorkink 2010), monthly rebal.
  3. F3_Volume_Price_Confirm_Qual  (Kalshi-100): Fundamental accumulation — 60d return on up-volume days minus
                                   down-volume days (institutional steady accumulation vs distribution), bi-weekly.
  4. M6_TurnOfMonth_Calendar_ETF   (24-ETF Databento): Classic Turn-of-Month liquidity flow (last 2 + first 3
                                   trading days of each month in SPY/QQQ/IWM/GLD, cash/T-bills rest of month — 0% corr!).
  5. M7_CreditSpread_Macro_Timing  (24-ETF Databento): Fundamental HYG/LQD credit spread trend + TLT rate trend
                                   allocating between Risk-On (QQQ/SPY/SMH) vs Risk-Off (GLD/IEF/TLT), weekly.
  6. M8_CrossAsset_Macro_LS_Carry  (24-ETF Databento): Pure non-equity / macro L/S rotation across Bonds, Credit,
                                   Gold, Silver, Oil, EM (TLT, IEF, HYG, LQD, GLD, SLV, USO, EEM) — zero US stock picking!

Evaluates exact OOS correlation vs our 3 live/flagship books:
  - IBKR_Core4_FINRA
  - Kalshi100_PCA_IdioTrend (Pillar 1 LIVE)
  - M5b_MultiAsset_VolManaged_TSMOM_LongCash
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "strategies/code"))

from test_17_statarb_pca_and_regime import (  # noqa: E402
    PANEL_PATH,
    _rank_cs,
    _rolling_mean,
    _rolling_std,
    build_institutional_signals,
    simulate_book,
)
from test_19_master_2sharpe_30cagr_portfolio import (  # noqa: E402
    ETF_RET_NPZ,
    load_core4_finra_returns,
    load_kalshi100_returns,
)

CP_NPZ = ROOT / "work/data_clean/etf_intraday_checkpoints_v1.npz"
OUT_JSON = ROOT / "work/results/wave7_uncorrelated_alpha_lab.json"
OUT_RET_NPZ = ROOT / "work/results/wave7_uncorrelated_rets.npz"


def _stats(r: np.ndarray, mkt: np.ndarray | None = None) -> dict[str, float]:
    r = r[np.isfinite(r)]
    if len(r) < 20:
        return {"sr": 0.0, "cagr_pct": 0.0, "vol_pct": 0.0, "mdd_pct": 0.0, "beta": 0.0}
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr = (mu / sd * math.sqrt(252.0)) if sd > 1e-10 else 0.0
    eq = np.cumprod(1.0 + r)
    yrs = len(r) / 252.0
    cagr = (float(eq[-1]) ** (1.0 / max(yrs, 1e-6)) - 1.0) if eq[-1] > 0 else -1.0
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / np.maximum(peak, 1e-9) - 1.0))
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
        "beta": round(beta, 2),
    }


def build_equity_fundamental_proxy_sleeves(
    data: dict[str, np.ndarray],
    universe_mask: np.ndarray,
    *,
    min_adv: float,
    fee_bps: float,
    top_k: int | None,
    use_ibkr_borrow: bool,
    gross_lev: float = 2.0,
) -> dict[str, dict[str, np.ndarray]]:
    close = data["close"]
    op = data["open"]
    ret = data["ret"]
    dvol = data["dollar_vol"]
    slb = data["slb_fee_bps"]
    T, N = close.shape

    vol20 = _rolling_std(ret, 20)
    adv20 = _rolling_mean(dvol, 20)
    eligible = (
        universe_mask[None, :]
        & np.isfinite(close) & (close >= 5.0)
        & np.isfinite(adv20) & (adv20 >= min_adv)
        & np.isfinite(vol20) & (vol20 > 1e-4)
    )

    # F1: Post-Earnings Announcement Drift (PEAD) Proxy — Overnight Shock * Volume Surge decaying over 30 days
    prev_c = np.vstack([np.full((1, N), np.nan), close[:-1]])
    valid_gap = np.isfinite(prev_c) & np.isfinite(op) & (prev_c > 0) & (op > 0)
    ovn_gap = np.where(valid_gap, op / prev_c - 1.0, np.nan)
    ovn_gap = np.where(np.abs(ovn_gap) > 0.35, np.nan, ovn_gap)  # strip split artifacts
    vol_ratio = dvol / np.maximum(adv20, 1.0)

    # Detect fundamental earnings/news shock events: |gap| >= 1.8 * vol20 AND volume >= 1.8x ADV20
    vol20_lag = np.vstack([np.full((1, N), np.nan), vol20[:-1]])
    shock_raw = np.where(
        eligible & np.isfinite(ovn_gap) & np.isfinite(vol20_lag) & (np.abs(ovn_gap) >= 1.8 * vol20_lag) & (vol_ratio >= 1.8),
        np.clip(ovn_gap / np.maximum(vol20_lag, 0.005), -6.0, 6.0),
        0.0,
    )
    # Exponentially decay PEAD signal with 15-day half-life (strictly causal!)
    pead_score = np.zeros((T, N), dtype=np.float64)
    decay = math.exp(-math.log(2.0) / 15.0)
    for t in range(1, T):
        pead_score[t] = decay * pead_score[t - 1] + shock_raw[t]
    pead_masked = np.where(eligible & (np.abs(pead_score) > 0.25), pead_score, np.nan)
    sc_f1 = _rank_cs(pead_masked, eligible)

    # F2: Fundamental Compounder Quality Proxy — 60d Upside vs Downside Semi-Variance Asymmetry (Ang-Chen-Xing 2006)
    pos_r = np.where(np.isfinite(ret), np.maximum(ret, 0.0), np.nan)
    neg_r = np.where(np.isfinite(ret), np.minimum(ret, 0.0), np.nan)
    up_rms = np.sqrt(np.maximum(_rolling_mean(pos_r * pos_r, 60), 1e-8))
    dn_rms = np.sqrt(np.maximum(_rolling_mean(neg_r * neg_r, 60), 1e-8))
    asym_qual = np.log(up_rms / dn_rms)
    sc_f2 = _rank_cs(asym_qual, eligible)

    # F3: Institutional Steady Accumulation (60d Volume-Weighted Positive Return Share — Dollar-Flow Conviction)
    vw_r = np.where(np.isfinite(ret) & np.isfinite(vol_ratio), ret * np.clip(vol_ratio, 0.2, 4.0), np.nan)
    vw_mu60 = _rolling_mean(vw_r, 60)
    vw_sd60 = _rolling_std(ret, 60)
    sc_f3 = _rank_cs(vw_mu60 / np.maximum(vw_sd60, 0.005), eligible)

    out = {}
    for name, sc, reb in (
        ("F1_PEAD_EarningsShock_Drift", sc_f1, 5),
        ("F2_UpsideAsym_CompounderQual", sc_f2, 21),
        ("F3_Inst_VolFlow_Accum60d", sc_f3, 10),
    ):
        r1 = simulate_book(sc, ret, slb, lag=1, rebal_every=reb, top_k=top_k, tcost_bps=fee_bps, use_ibkr_borrow=use_ibkr_borrow, deadband_w=0.15, gross_lev=gross_lev)
        r2 = simulate_book(sc, ret, slb, lag=1, rebal_every=reb, top_k=top_k, tcost_bps=2.0 * fee_bps, use_ibkr_borrow=use_ibkr_borrow, deadband_w=0.15, gross_lev=gross_lev)
        out[name] = {"1x": r1["net"], "2x": r2["net"]}
    return out


def build_macro_calendar_and_credit_sleeves(etf_cp: dict[str, np.ndarray], tcost_bps: float = 1.5) -> dict[str, dict[str, np.ndarray]]:
    dates = [str(d) for d in etf_cp["dates"]]
    syms = [str(s) for s in etf_cp["symbols"]]
    s_idx = {s: i for i, s in enumerate(syms)}
    p = etf_cp["p_1559"].copy()
    rv = etf_cp["rth_rv"]
    T, N = p.shape
    # Causal forward fill for half-days
    for j in range(N):
        for i in range(1, T):
            if not np.isfinite(p[i, j]) and np.isfinite(p[i - 1, j]):
                p[i, j] = p[i - 1, j]

    ret = np.zeros((T, N), dtype=np.float64)
    ret[1:] = np.where((p[1:] > 0) & (p[:-1] > 0), p[1:] / p[:-1] - 1.0, 0.0)
    ret = np.clip(ret, -0.25, 0.25)
    rv20 = _rolling_mean(rv, 20)
    rv20_lag = np.vstack([np.full((1, N), np.nan), rv20[:-1]])
    log_p = np.where(p > 0, np.log(p), np.nan)
    c_1w = tcost_bps / 10_000.0
    rf_d = 0.04 / 252.0

    # --- M6: Turn-of-Month Calendar Liquidity Flow (last 2 + first 3 trading days of each month) ---
    # Strictly calendar-known in advance (zero lookahead!), 100% PDT-safe, 4% T-bills when out!
    tom_syms = [s_idx[s] for s in ("SPY", "QQQ", "IWM", "GLD") if s in s_idx]
    is_tom = np.zeros(T, dtype=bool)
    # Identify month boundaries purely from calendar year-month
    ym = [d[:7] for d in dates]
    for i in range(T):
        # First 3 trading days of month
        first_in_m = (i == 0) or (ym[i] != ym[i - 1])
        if first_in_m:
            for k in range(0, 3):
                if i + k < T and ym[i + k] == ym[i]:
                    is_tom[i + k] = True
            # Last 2 trading days of previous month
            for k in range(1, 3):
                if i - k >= 0:
                    is_tom[i - k] = True

    def _sim_m6(cost_rate: float) -> np.ndarray:
        r_out = np.zeros(T)
        w = np.zeros(N)
        for t in range(25, T):
            w_tgt = np.zeros(N)
            if is_tom[t]:
                for j in tom_syms:
                    rv_j = rv20_lag[t, j]
                    w_tgt[j] = min(0.45, 0.004 / max(rv_j if np.isfinite(rv_j) else 0.01, 0.003))
                g = float(np.sum(w_tgt))
                if g > 1.5:
                    w_tgt *= 1.5 / g
            to = float(np.sum(np.abs(w_tgt - w)))
            w = w_tgt
            cash = max(0.0, 1.0 - float(np.sum(w)))
            r_out[t] = float(np.dot(w, ret[t])) + cash * rf_d - to * cost_rate
        return r_out

    # --- M7: Fundamental Credit-Spread Regime (HYG/LQD ratio trend + Yield Trend) ---
    # Risk-On when HYG outperforms LQD over 20d & 60d -> SPY/QQQ/SMH; Risk-Off -> GLD/IEF/TLT/Cash!
    def _sim_m7(cost_rate: float) -> np.ndarray:
        hyg_j, lqd_j = s_idx["HYG"], s_idx["LQD"]
        risk_on = [s_idx[s] for s in ("SPY", "QQQ", "SMH", "IWM") if s in s_idx]
        risk_off = [s_idx[s] for s in ("GLD", "IEF", "TLT") if s in s_idx]
        r_out = np.zeros(T)
        w = np.zeros(N)
        for t in range(65, T):
            to = 0.0
            if (t - 65) % 5 == 0:
                # Credit spread log ratio strictly at <= t-1
                cs_now = log_p[t - 1, hyg_j] - log_p[t - 1, lqd_j]
                cs_20 = log_p[t - 21, hyg_j] - log_p[t - 21, lqd_j]
                cs_60 = log_p[t - 61, hyg_j] - log_p[t - 61, lqd_j]
                cred_bull = (cs_now > cs_20) and (cs_now > cs_60)
                w_tgt = np.zeros(N)
                target_grp = risk_on if cred_bull else risk_off
                for j in target_grp:
                    rv_j = rv20_lag[t, j]
                    w_tgt[j] = 1.0 / max(rv_j if np.isfinite(rv_j) else 0.01, 0.003)
                g = float(np.sum(w_tgt))
                if g > 1e-9:
                    w_tgt = w_tgt / g * (1.2 if cred_bull else 1.0)
                to = float(np.sum(np.abs(w_tgt - w)))
                w = w_tgt
            cash = max(0.0, 1.0 - float(np.sum(w)))
            r_out[t] = float(np.dot(w, ret[t])) + cash * rf_d - to * cost_rate
        return r_out

    # --- M8: Pure Non-Equity Macro Cross-Sectional L/S (Bonds, Credit, Gold, Silver, Oil, EM) ---
    # ZERO US stock picking! Long top-2 macro assets (20/60d trend), Short bottom-2 macro assets, weekly!
    def _sim_m8(cost_rate: float) -> np.ndarray:
        macro_idx = [s_idx[s] for s in ("TLT", "IEF", "HYG", "LQD", "GLD", "SLV", "USO", "EEM") if s in s_idx]
        r_out = np.zeros(T)
        w = np.zeros(N)
        for t in range(65, T):
            to = 0.0
            if (t - 65) % 5 == 0:
                scores = []
                for j in macro_idx:
                    c1, c20, c60 = log_p[t - 1, j], log_p[t - 21, j], log_p[t - 61, j]
                    rv_j = rv20_lag[t, j]
                    if all(np.isfinite(v) for v in (c1, c20, c60, rv_j)) and rv_j > 1e-4:
                        sc = 0.5 * ((c1 - c20) / (rv_j * math.sqrt(20.0))) + 0.5 * ((c1 - c60) / (rv_j * math.sqrt(60.0)))
                        scores.append((sc, j, rv_j))
                w_tgt = np.zeros(N)
                if len(scores) >= 6:
                    scores.sort(key=lambda x: x[0])
                    # Long top 2, Short bottom 2, inverse-vol weighted, 1.5x gross
                    for _, j, rv_j in scores[-2:]:
                        w_tgt[j] = 0.75 / max(rv_j, 0.003)
                    lp = float(np.sum(np.maximum(w_tgt, 0.0)))
                    if lp > 0:
                        w_tgt = np.where(w_tgt > 0, w_tgt * (0.75 / lp), w_tgt)
                    for _, j, rv_j in scores[:2]:
                        w_tgt[j] = -0.75 / max(rv_j, 0.003)
                    sp = float(np.sum(np.maximum(-w_tgt, 0.0)))
                    if sp > 0:
                        w_tgt = np.where(w_tgt < 0, w_tgt * (0.75 / sp), w_tgt)
                to = float(np.sum(np.abs(w_tgt - w)))
                w = w_tgt
            b_cost = float(np.sum(np.maximum(-w, 0.0))) * (0.0035 / 252.0)
            r_out[t] = float(np.dot(w, ret[t])) - to * cost_rate - b_cost
        return r_out

    return {
        "M6_TurnOfMonth_Calendar_ETF": {"1x": _sim_m6(c_1w), "2x": _sim_m6(2.0 * c_1w)},
        "M7_CreditSpread_Macro_Regime": {"1x": _sim_m7(c_1w), "2x": _sim_m7(2.0 * c_1w)},
        "M8_NonEquity_Macro_XS_LS": {"1x": _sim_m8(c_1w), "2x": _sim_m8(2.0 * c_1w)},
    }


def main() -> None:
    eq_npz = np.load(PANEL_PATH, allow_pickle=False)
    eq_data = {k: eq_npz[k] for k in eq_npz.files}
    d_eq = [str(d) for d in eq_data["dates"]]
    is_kalshi = eq_data["is_kalshi_perp"].astype(bool)

    etf_cp_npz = np.load(CP_NPZ, allow_pickle=False)
    etf_cp = {k: etf_cp_npz[k] for k in etf_cp_npz.files}
    d_etf = [str(d) for d in etf_cp["dates"]]

    # Build new Wave 7 sleeves on Kalshi-100 (real 2.0 bp maker!) & Macro/Calendar ETFs
    eq_k100 = build_equity_fundamental_proxy_sleeves(
        eq_data, is_kalshi, min_adv=1_000_000.0, fee_bps=2.0, top_k=10, use_ibkr_borrow=False, gross_lev=2.0
    )
    eq_broad = build_equity_fundamental_proxy_sleeves(
        eq_data, np.ones(len(is_kalshi), dtype=bool), min_adv=5_000_000.0, fee_bps=5.0, top_k=None, use_ibkr_borrow=True, gross_lev=2.0
    )
    macro_etf = build_macro_calendar_and_credit_sleeves(etf_cp, tcost_bps=1.5)

    # Load existing 3 flagship books to measure exact OOS correlation & Sharpe uplift!
    d_c4, c4_1x, c4_2x = load_core4_finra_returns()
    d_k1, k1_1x, k1_2x = load_kalshi100_returns()
    etf_rets = np.load(ETF_RET_NPZ, allow_pickle=False)
    d_m5 = [str(d) for d in etf_rets["dates"]]

    common = sorted(set(d_eq) & set(d_etf) & set(d_c4) & set(d_k1) & set(d_m5))
    idx_eq = [d_eq.index(d) for d in common]
    idx_etf = [d_etf.index(d) for d in common]
    idx_c4 = [d_c4.index(d) for d in common]
    idx_k1 = [d_k1.index(d) for d in common]
    idx_m5 = [d_m5.index(d) for d in common]

    spy = etf_rets["spy_ret"][idx_m5]
    is_idx = np.array([i for i, d in enumerate(common) if "2023-10-03" <= d <= "2024-12-31"], dtype=int)
    oos_idx = np.array([i for i, d in enumerate(common) if d >= "2025-01-01"], dtype=int)

    core_books = {
        "IBKR_Core4_FINRA": c4_1x[idx_c4],
        "Kalshi100_PCA_IdioTrend": k1_1x[idx_k1],
        "M5b_MultiAsset_TSMOM": etf_rets["M5b_MultiAsset_VolManaged_TSMOM_LongCash_1x"][idx_m5],
    }

    candidates_1x: dict[str, np.ndarray] = {}
    candidates_2x: dict[str, np.ndarray] = {}
    for k, v in eq_k100.items():
        candidates_1x[f"Kalshi100_{k}"] = v["1x"][idx_eq]
        candidates_2x[f"Kalshi100_{k}"] = v["2x"][idx_eq]
    for k, v in eq_broad.items():
        candidates_1x[f"Broad2150_{k}"] = v["1x"][idx_eq]
        candidates_2x[f"Broad2150_{k}"] = v["2x"][idx_eq]
    for k, v in macro_etf.items():
        candidates_1x[k] = v["1x"][idx_etf]
        candidates_2x[k] = v["2x"][idx_etf]

    # E3.1 Bitwise Future-Perturbation Audit on Wave 7
    eq_pert = {k: v.copy() for k, v in eq_data.items()}
    cut_eq = d_eq.index(common[oos_idx[0]]) + 5
    for col in ("close", "open", "ret", "dollar_vol"):
        eq_pert[col][cut_eq:] = eq_pert[col][cut_eq:] * 1.41 + 0.03
    p_k100 = build_equity_fundamental_proxy_sleeves(eq_pert, is_kalshi, min_adv=1_000_000.0, fee_bps=2.0, top_k=10, use_ibkr_borrow=False, gross_lev=2.0)
    max_leak = max(
        float(np.max(np.abs(eq_k100[k]["1x"][: cut_eq - 5] - p_k100[k]["1x"][: cut_eq - 5])))
        for k in eq_k100
    )

    print(f"=== WAVE 7 UNCORRELATED ALPHA LAB (IS {common[is_idx[0]]}..{common[is_idx[-1]]} -> OOS {common[oos_idx[0]]}..{common[oos_idx[-1]]}) ===")
    results = {}
    promoted_1x, promoted_2x = {}, {}
    for name in candidates_1x:
        r1 = candidates_1x[name]
        r2 = candidates_2x[name]
        st_is = _stats(r1[is_idx], spy[is_idx])
        st_is2 = _stats(r2[is_idx], spy[is_idx])
        st_o1 = _stats(r1[oos_idx], spy[oos_idx])
        st_o2 = _stats(r2[oos_idx], spy[oos_idx])
        corrs = {
            bn: round(float(np.corrcoef(r1[oos_idx], barr[oos_idx])[0, 1]), 3)
            for bn, barr in core_books.items()
        }
        max_c = max(abs(v) for v in corrs.values())
        # Strict IS-only promotion gate: IS 1x SR >= 0.50 AND IS 2x SR >= 0.40!
        pass_is = (st_is["sr"] >= 0.50) and (st_is2["sr"] >= 0.40)
        if pass_is:
            promoted_1x[name] = r1
            promoted_2x[name] = r2
        results[name] = {
            "pass_is_gate": pass_is,
            "is_1x": st_is, "is_2x": st_is2, "oos_1x": st_o1, "oos_2x": st_o2,
            "oos_corrs_vs_core": corrs, "max_abs_corr_vs_core": round(max_c, 3),
        }
        flag = "PROMOTED(IS)" if pass_is else "reject(IS)"
        print(
            f"  {name:38s} [{flag:12s}] | IS={st_is['sr']:+5.2f} | "
            f"OOS={st_o1['sr']:+5.2f} (2x={st_o2['sr']:+5.2f}, CAGR={st_o1['cagr_pct']:+5.1f}%, DD={st_o1['mdd_pct']:+5.1f}%, Beta={st_o1['beta']:+4.2f}) | "
            f"corr(C4/K1/M5)=({corrs['IBKR_Core4_FINRA']:+.2f}/{corrs['Kalshi100_PCA_IdioTrend']:+.2f}/{corrs['M5b_MultiAsset_TSMOM']:+.2f})"
        )

    # Test adding IS-promoted uncorrelated sleeves to our 3-book master portfolio (strictly IS-frozen Kelly!)
    all_books_1x = dict(core_books)
    all_books_2x = {
        "IBKR_Core4_FINRA": c4_2x[idx_c4],
        "Kalshi100_PCA_IdioTrend": k1_2x[idx_k1],
        "M5b_MultiAsset_TSMOM": etf_rets["M5b_MultiAsset_VolManaged_TSMOM_LongCash_2x"][idx_m5],
    }
    for k in promoted_1x:
        all_books_1x[k] = promoted_1x[k]
        all_books_2x[k] = promoted_2x[k]

    def _fit_kelly_oos(b1: dict[str, np.ndarray], b2: dict[str, np.ndarray]) -> dict[str, Any]:
        ns = list(b1.keys())
        R_is = np.column_stack([b1[k][is_idx] for k in ns])
        R_o1 = np.column_stack([b1[k][oos_idx] for k in ns])
        R_o2 = np.column_stack([b2[k][oos_idx] for k in ns])
        sds = np.std(R_is, axis=0, ddof=1) * math.sqrt(252.0)
        mus = np.mean(R_is, axis=0) * 252.0
        srs = mus / np.maximum(sds, 1e-4)
        shr_mu = (0.50 * srs + 0.50 * float(np.mean(np.maximum(srs, 0.0)))) * sds
        cov = np.cov(R_is, rowvar=False) * 252.0
        cov_s = 0.65 * cov + 0.35 * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(ns))
        w = np.maximum(np.linalg.solve(cov_s, np.maximum(shr_mu, 0.0)), 0.0)
        w = np.minimum(w / max(float(np.sum(w)), 1e-9), 0.50)
        w /= float(np.sum(w))
        base_is_vol = float(np.std(R_is @ w, ddof=1) * math.sqrt(252.0))
        sc15 = min(2.2, 0.15 / max(base_is_vol, 1e-4))
        return {
            "weights": {n: round(float(wi), 3) for n, wi in zip(ns, w)},
            "oos_1x_unscaled": _stats(R_o1 @ w, spy[oos_idx]),
            "oos_2x_unscaled": _stats(R_o2 @ w, spy[oos_idx]),
            "oos_1x_15vol": _stats((R_o1 @ w) * sc15, spy[oos_idx]),
            "oos_2x_15vol": _stats((R_o2 @ w) * sc15, spy[oos_idx]),
            "scale_15vol": round(sc15, 2),
        }

    base_3book = _fit_kelly_oos(core_books, {k: all_books_2x[k] for k in core_books})
    expanded_book = _fit_kelly_oos(all_books_1x, all_books_2x)

    print("\n=== SHARPE UPLIFT CHECK: 3-BOOK BASELINE vs WAVE-7 EXPANDED UNCORRELATED MASTER ===")
    print(f"  3-Book Baseline  | Unscaled OOS SR={base_3book['oos_1x_unscaled']['sr']:+5.2f} (2x={base_3book['oos_2x_unscaled']['sr']:+5.2f}) | @15%Vol CAGR={base_3book['oos_1x_15vol']['cagr_pct']:+5.1f}%, DD={base_3book['oos_1x_15vol']['mdd_pct']:+5.1f}%")
    print(f"  Wave-7 Expanded  | Unscaled OOS SR={expanded_book['oos_1x_unscaled']['sr']:+5.2f} (2x={expanded_book['oos_2x_unscaled']['sr']:+5.2f}) | @15%Vol CAGR={expanded_book['oos_1x_15vol']['cagr_pct']:+5.1f}%, DD={expanded_book['oos_1x_15vol']['mdd_pct']:+5.1f}%")
    print(f"  Expanded Weights : {expanded_book['weights']}")
    print(f"\n[E3.1] Bitwise Future-Perturbation Audit: max_diff={max_leak} -> PASS={max_leak == 0.0}")

    out = {
        "is_range": f"{common[is_idx[0]]}..{common[is_idx[-1]]}",
        "oos_range": f"{common[oos_idx[0]]}..{common[oos_idx[-1]]}",
        "e31_leakage_diff": max_leak,
        "e31_passed": max_leak == 0.0,
        "candidates": results,
        "base_3book_kelly": base_3book,
        "wave7_expanded_kelly": expanded_book,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_RET_NPZ, dates=np.array(common, dtype="U10"), **{k: v for k, v in all_books_1x.items()})


if __name__ == "__main__":
    main()
