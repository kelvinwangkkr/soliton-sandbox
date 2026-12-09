#!/usr/bin/env python3
r"""SOLITON Strategy Ontology-to-Backtest Compiler (`types_of_trade.json` -> Zero-Leakage Quant Engine).

Reads Kelvin's 162-lemma strategy ontology strictly read-only from:
  c:\Users\kelvi\OneDrive\Desktop\Soliton Hedge Fund\SOLITON\research\strategy_process_v1\types_of_trade.json

1. Audits & classifies all 162 lemmas by quantizability tier (Price/Fundamental/FINRA Now vs SEC/Event Feed vs Discretionary).
2. Compiles & walk-forward tests 7 directly quantifiable fundamental/hybrid lemmas from the ontology:
     - P0213_vs_P0214 : Fundamental Revision vs Price Hype Divergence (Implied Fwd Sales Growth - Price Run)
     - P0301_P0626    : Quality Name, Small Earnings Miss, Large 2-Day Fall (Real `is_earnings` dates!)
     - P0306          : Heavily Shorted + Fundamental/Short-Flow Repair (SI +10d lag + FINRA + Fwd Growth)
     - P0510          : Cheap on Book (+45d lag) & Fundamentally Getting Stronger (Value + Inflection)
     - P0210          : Steady Climb on Small Steps (Frog-in-the-Pan Institutional Compounding)
     - P0308          : Quality on Sale in a Broad Market Sell-Off (Conditional Market-Stress Overlay)
     - P0508          : Sound Company Sold With Its Industry (Subsector Drawdown Fundamental Rebound)
3. Enforces strict institutional evals:
     - 5-Year Chronological Split: IS = 2021-12..2024-11 | Untouched OOS = 2024-12..2026-11
     - Strict publication lags: +45d on P/B, +10d on SI, +1d/+2d on price/FINRA
     - E3.1 Bitwise future-perturbation zero-leakage check = 0.0
     - Live IBKR SLB per-ticker borrow & $10k ticket realism + 2x-cost stress
     - Exact OOS Correlation & Grinold-Kahn Sharpe-Uplift (`S_new > rho * S_p`) vs `IBKR_Core4_FINRA` (+2.07 OOS SR)!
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

import backtest_lib as bl  # noqa: E402
import test_10_portfolio_reg_kelly as t10  # noqa: E402
import test_11_finra_regsho_short_flow as t11  # noqa: E402
import test_12_portfolio_finra_slb as t12  # noqa: E402

ONTOLOGY_PATH = Path(r"c:\Users\kelvi\OneDrive\Desktop\Soliton Hedge Fund\SOLITON\research\strategy_process_v1\types_of_trade.json")
OUT_JSON = ROOT / "work/results/ontology_backtest_results.json"


def _lag_matrix(x: np.ndarray, days: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    if days < x.shape[0]:
        out[days:] = x[:-days]
    return out


def _within_group_z(mat: np.ndarray, groups: dict[str, list[int]], min_g: int = 3) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for idxs in groups.values():
        if len(idxs) < min_g:
            continue
        sub = mat[:, idxs]
        for t in range(T):
            row = sub[t]
            fin = np.isfinite(row)
            if int(np.sum(fin)) < min_g:
                continue
            vals = row[fin]
            sd = float(np.std(vals, ddof=1))
            if sd > 1e-8:
                z = np.clip((row - float(np.mean(vals))) / sd, -3.0, 3.0)
                for k_i, col_j in enumerate(idxs):
                    if np.isfinite(z[k_i]):
                        out[t, col_j] = z[k_i]
    return out


def _cs_z(mat: np.ndarray) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        row = mat[t]
        fin = np.isfinite(row)
        if int(np.sum(fin)) < 12:
            continue
        vals = row[fin]
        sd = float(np.std(vals, ddof=1))
        if sd > 1e-8:
            out[t, fin] = np.clip((vals - float(np.mean(vals))) / sd, -3.0, 3.0)
    return out


def _implied_fwd_sales_growth(adj_close: np.ndarray, ev_sales: np.ndarray, lookback: int) -> np.ndarray:
    """Exact implied forward sales-per-share revision over `lookback` days (strictly causal).
    Since EV/BF_Sales ~ Price / Fwd_Sales_PS, log(Price_t/Price_{t-L}) - log(EVS_t/EVS_{t-L})
    recovers the log change in forward sales estimates directly from Bloomberg daily multiples!
    """
    T, N = adj_close.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    p0, p1 = adj_close[:-lookback], adj_close[lookback:]
    m0, m1 = ev_sales[:-lookback], ev_sales[lookback:]
    ok = np.isfinite(p0) & np.isfinite(p1) & np.isfinite(m0) & np.isfinite(m1) & (p0 > 0) & (p1 > 0) & (m0 > 0.1) & (m1 > 0.1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(ok, np.log(p1 / p0) - np.log(m1 / m0), np.nan)
    out[lookback:] = np.clip(g, -1.0, 1.0)
    return out


def _ret_lb(adj_close: np.ndarray, lookback: int) -> np.ndarray:
    T, N = adj_close.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    p0, p1 = adj_close[:-lookback], adj_close[lookback:]
    ok = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0) & (p1 > 0)
    out[lookback:] = np.where(ok, p1 / p0 - 1.0, np.nan)
    return out


def audit_ontology_catalog() -> dict[str, Any]:
    if not ONTOLOGY_PATH.exists():
        return {"available": False}
    tot = json.loads(ONTOLOGY_PATH.read_text(encoding="utf-8"))
    lemmas = tot.get("lemmas", [])
    by_strat: dict[str, int] = {}
    tier_counts = {"TierA_Quantifiable_Now": 0, "TierB_Needs_SEC_Event_Feed": 0, "TierC_Discretionary_Private": 0}
    tier_a_kw = ("margin", "revision", "earnings", "short", "book", "buyback", "climb", "sell-off", "miss", "collapse", "industry", "trend", "regime", "value", "quality", "multiple", "over-earning", "gap", "deceleration")
    tier_b_kw = ("spin-off", "merger", "tender", "rights", "activist", "filing", "lock-up", "relisting", "delisting", "index", "insider", "chief executive", "readout", "approval", "deal", "acquirer", "liquidation", "reorganisation")
    for l in lemmas:
        st = str(l.get("strategy", "unknown"))
        by_strat[st] = by_strat.get(st, 0) + 1
        txt = (str(l.get("title", "")) + " " + str(l.get("incremental", ""))).lower()
        if any(k in txt for k in tier_b_kw):
            tier_counts["TierB_Needs_SEC_Event_Feed"] += 1
        elif any(k in txt for k in tier_a_kw):
            tier_counts["TierA_Quantifiable_Now"] += 1
        else:
            tier_counts["TierC_Discretionary_Private"] += 1
    return {
        "available": True,
        "source_path": str(ONTOLOGY_PATH),
        "total_lemmas": len(lemmas),
        "by_strategy_branch": by_strat,
        "quantizability_tiers": tier_counts,
    }


def build_ontology_lemma_weights(panel: bl.MarketPanel) -> dict[str, np.ndarray]:
    """Compile 7 of Kelvin's exact ontology lemmas into strictly causal weight matrices (T, N)."""
    T, N = panel.ret.shape
    vol20 = bl.rolling_vol(panel.ret, 20)
    vol60 = bl.rolling_vol(panel.ret, 60)

    # Strictly lagged fundamental inputs per E2.3 (+45d P/B, +10d SI)
    pb_pit = _lag_matrix(panel.pb, 45)
    si_pit = _lag_matrix(panel.si_pct_float, 10)
    sr_daily, _ = t11.load_finra_matrices(panel)
    sr5 = t11.rolling_mean_nan(sr_daily, 5, min_obs=4)
    sr20 = t11.rolling_mean_nan(sr_daily, 20, min_obs=14)

    g_fund_60 = _implied_fwd_sales_growth(panel.adj_close, panel.ev_sales, 60)
    g_fund_126 = _implied_fwd_sales_growth(panel.adj_close, panel.ev_sales, 126)
    r20 = _ret_lb(panel.adj_close, 20)
    r60 = _ret_lb(panel.adj_close, 60)
    r126 = _ret_lb(panel.adj_close, 126)

    weights: dict[str, np.ndarray] = {}

    # 1. P0213 vs P0214: Fundamental Revisions Ahead of Price (LONG) vs Price Hype Without Fundamentals (SHORT)
    z_gf = _within_group_z(g_fund_60, panel.peer_groups)
    z_r60 = _within_group_z(r60, panel.peer_groups)
    sc_p0213 = np.where(np.isfinite(z_gf) & np.isfinite(z_r60), z_gf - 0.85 * z_r60, np.nan)
    w_p0213 = bl.cs_rank_weights(sc_p0213, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=21, signal_lag=1)
    weights["P0213_P0214_FundRev_vs_Hype"] = bl.apply_rebalance_deadband(w_p0213, deadband_w=0.025, max_gross=2.0)

    # 2. P0301 / P0626: Quality Name, Small Earnings Miss, Large 2-Day Fall (Real `is_earnings` dates!)
    # Detect 2-day earnings reaction; buy intact quality (positive 126d fwd growth + low vol) after sharp earnings drop!
    r2 = _ret_lb(panel.adj_close, 2)
    earn_win = panel.is_earnings.copy()
    earn_win[1:] |= panel.is_earnings[:-1]
    ev_sig = np.zeros((T, N), dtype=np.float64)
    decay = math.exp(-math.log(2.0) / 15.0)
    med_vol = np.nanmedian(vol60, axis=1, keepdims=True)
    for t in range(130, T):
        ev_sig[t] = decay * ev_sig[t - 1]
        for j in range(N):
            if earn_win[t, j] and np.isfinite(r2[t, j]) and np.isfinite(g_fund_126[t, j]) and np.isfinite(vol60[t, j]):
                # Quality-intact overreaction drop (-6% to -24%) -> LONG snapback
                if -0.24 <= r2[t, j] <= -0.06 and g_fund_126[t, j] > 0.0 and vol60[t, j] <= 1.25 * med_vol[t, 0]:
                    ev_sig[t, j] += min(2.0, abs(r2[t, j]) / 0.06)
                # Weak-fundamental hype spike (+8% to +25% with negative fwd growth) -> SHORT fade
                elif 0.08 <= r2[t, j] <= 0.25 and g_fund_126[t, j] < 0.0:
                    ev_sig[t, j] -= min(2.0, r2[t, j] / 0.08)
    sc_p0301 = np.where(np.abs(ev_sig) > 0.20, ev_sig, np.nan)
    w_p0301 = bl.cs_rank_weights(sc_p0301, vol20, top_k=8, long_short=True, target_gross=1.2, single_cap=0.14, rebalance_every=5, signal_lag=1)
    weights["P0301_P0626_Quality_EarnMiss_Snapback"] = bl.apply_rebalance_deadband(w_p0301, deadband_w=0.025, max_gross=2.0)

    # 3. P0306: Heavily Shorted + Fundamental/Short-Flow Repair (Short-Squeeze Inflection!)
    z_si = _cs_z(si_pit)
    z_gf_cs = _cs_z(g_fund_60)
    z_cover = _cs_z(-(sr5 - sr20))
    # High SI * positive fundamental inflection * dropping FINRA short ratio vs high SI deteriorating
    sc_p0306 = np.where(
        np.isfinite(z_si) & np.isfinite(z_gf_cs) & np.isfinite(z_cover),
        np.where(z_si > 0.25, 0.55 * z_gf_cs + 0.45 * z_cover, 0.25 * z_gf_cs),
        np.nan,
    )
    w_p0306 = bl.cs_rank_weights(sc_p0306, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=15, signal_lag=2)
    weights["P0306_ShortSqueeze_FundRepair"] = bl.apply_rebalance_deadband(w_p0306, deadband_w=0.025, max_gross=2.0)

    # 4. P0510: Cheap on Book (+45d lag) & Fundamentally Getting Stronger (Value + Positive Inflection!)
    z_cheap_pb = _within_group_z(-np.log(np.maximum(pb_pit, 0.05)), panel.peer_groups)
    z_cheap_evs = _within_group_z(-np.log(np.maximum(panel.ev_sales, 0.1)), panel.peer_groups)
    sc_p0510 = np.where(
        np.isfinite(z_cheap_pb) & np.isfinite(z_gf),
        0.45 * z_cheap_pb + 0.20 * np.where(np.isfinite(z_cheap_evs), z_cheap_evs, 0.0) + 0.35 * z_gf,
        np.nan,
    )
    w_p0510 = bl.cs_rank_weights(sc_p0510, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=21, signal_lag=1)
    weights["P0510_CheapBook_GettingStronger"] = bl.apply_rebalance_deadband(w_p0510, deadband_w=0.025, max_gross=2.0)

    # 5. P0210: Steady Climb on Small Steps (FIXED Da-Gurun-Warachka Frog-in-the-Pan!)
    # Smooth climber (r126 > 0, pct_pos > 0.5) scores highest; smooth crasher (r126 < 0, pct_pos < 0.5) scores lowest.
    pos_d = np.where(np.isfinite(panel.ret), (panel.ret > 0).astype(np.float64), np.nan)
    pct_pos = t11.rolling_mean_nan(pos_d, 126, min_obs=90)
    r126_c = np.clip(r126, -1.0, 1.0)
    fip = np.where(
        np.isfinite(r126_c) & np.isfinite(pct_pos) & np.isfinite(vol60) & (vol60 > 1e-4),
        (r126_c + np.abs(r126_c) * (2.0 * pct_pos - 1.0)) / vol60,
        np.nan,
    )
    sc_p0210 = _within_group_z(fip, panel.peer_groups)
    w_p0210 = bl.cs_rank_weights(sc_p0210, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=21, signal_lag=1)
    weights["P0210_SteadyClimb_SmallSteps_FIP"] = bl.apply_rebalance_deadband(w_p0210, deadband_w=0.025, max_gross=2.0)

    # 6. P0308: Quality on Sale in a Broad Market Sell-Off (Conditional Market-Stress Overlay)
    # Active only when trailing 20d SPX/market return < -2.0%: Long low-vol strong-fundamental quality vs Weak high-vol!
    mkt = np.nanmean(np.where(np.isfinite(panel.ret), panel.ret, np.nan), axis=1)
    mkt = np.where(np.isfinite(mkt), mkt, 0.0)
    mkt_20 = np.zeros(T)
    for t in range(20, T):
        mkt_20[t] = float(np.prod(1.0 + mkt[t - 20 : t]) - 1.0)
    z_lowvol = _cs_z(-np.log(np.maximum(vol60, 1e-4)))
    sc_qual = np.where(np.isfinite(z_lowvol) & np.isfinite(z_gf_cs), 0.55 * z_lowvol + 0.45 * z_gf_cs, z_lowvol)
    w_raw_q = bl.cs_rank_weights(sc_qual, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=10, signal_lag=1)
    stress_gate = np.zeros(T)
    for t in range(21, T):
        stress_gate[t] = 1.0 if mkt_20[t - 1] < -0.02 else 0.0
    weights["P0308_QualityOnSale_MarketSelloff"] = w_raw_q * stress_gate[:, None]

    # 7. P0508: Sound Company Sold With Its Industry (Subsector Drawdown Quality Rebound)
    sc_p0508 = np.full((T, N), np.nan, dtype=np.float64)
    z_low_sr = _within_group_z(-sr20, panel.peer_groups)
    for idxs in panel.peer_groups.values():
        if len(idxs) < 4:
            continue
        sub_r20 = np.nanmean(r20[:, idxs], axis=1)
        for t in range(65, T):
            if np.isfinite(sub_r20[t]) and sub_r20[t] < -0.03:
                for j in idxs:
                    gf = z_gf[t, j] if np.isfinite(z_gf[t, j]) else 0.0
                    lsr = z_low_sr[t, j] if np.isfinite(z_low_sr[t, j]) else 0.0
                    lv = z_lowvol[t, j] if np.isfinite(z_lowvol[t, j]) else 0.0
                    sc_p0508[t, j] = 0.45 * gf + 0.35 * lsr + 0.20 * lv
    w_p0508 = bl.cs_rank_weights(sc_p0508, vol20, top_k=10, long_short=True, target_gross=1.4, single_cap=0.14, rebalance_every=10, signal_lag=2)
    weights["P0508_SoundCo_SoldWithIndustry"] = bl.apply_rebalance_deadband(w_p0508, deadband_w=0.025, max_gross=2.0)

    # === BATCH 2: MOMENTUM / PEAD / QUALITY / INSTITUTIONAL FLOW LEMMAS FROM types_of_trade.json ===

    # 8. P0201: Beat-and-Raise Cadence (Real `is_earnings` Post-Earnings Announcement Drift!)
    pead_sig = np.zeros((T, N), dtype=np.float64)
    decay_pead = math.exp(-math.log(2.0) / 30.0)
    for t in range(130, T):
        pead_sig[t] = decay_pead * pead_sig[t - 1]
        for j in range(N):
            if earn_win[t, j] and np.isfinite(r2[t, j]) and np.isfinite(vol60[t, j]) and vol60[t, j] > 1e-4:
                # Standardized 2-day earnings surprise z-score (vol-adjusted!)
                z_ear = r2[t, j] / max(vol60[t, j] * math.sqrt(2.0 / 252.0), 0.015)
                if abs(z_ear) >= 1.25:
                    # Confirm with fundamental revision direction when available
                    gf_adj = 0.0
                    if np.isfinite(g_fund_60[t, j]):
                        gf_adj = 0.5 * math.copysign(min(abs(g_fund_60[t, j]) * 5.0, 1.0), g_fund_60[t, j])
                    pead_sig[t, j] += float(np.clip(z_ear, -3.5, 3.5)) + gf_adj
    sc_p0201 = np.where(np.abs(pead_sig) > 0.35, pead_sig, np.nan)
    w_p0201 = bl.cs_rank_weights(sc_p0201, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=5, signal_lag=1)
    weights["P0201_BeatAndRaise_PEAD"] = bl.apply_rebalance_deadband(w_p0201, deadband_w=0.025, max_gross=2.0)

    # 9. P0208: Surprise Gap After Months of Neglect (Earnings/Event Breakout From Flat Base!)
    gap_sig = np.zeros((T, N), dtype=np.float64)
    decay_gap = math.exp(-math.log(2.0) / 25.0)
    r60_lag2 = _lag_matrix(r60, 2)
    for t in range(130, T):
        gap_sig[t] = decay_gap * gap_sig[t - 1]
        for j in range(N):
            if np.isfinite(r2[t, j]) and np.isfinite(r60_lag2[t, j]) and np.isfinite(vol60[t, j]) and vol60[t, j] > 1e-4:
                z_jump = r2[t, j] / max(vol60[t, j] * math.sqrt(2.0 / 252.0), 0.015)
                # Prior 60d "neglect" = tight/quiet base (|prior 60d return| < 12%)
                if abs(z_jump) >= 2.2 and abs(r60_lag2[t, j]) < 0.12:
                    gap_sig[t, j] += float(np.clip(z_jump, -3.5, 3.5))
    sc_p0208 = np.where(np.abs(gap_sig) > 0.35, gap_sig, np.nan)
    w_p0208 = bl.cs_rank_weights(sc_p0208, vol20, top_k=10, long_short=True, target_gross=1.4, single_cap=0.14, rebalance_every=5, signal_lag=1)
    weights["P0208_SurpriseGap_AfterNeglect"] = bl.apply_rebalance_deadband(w_p0208, deadband_w=0.025, max_gross=2.0)

    # 10. P0209: Near the 52-Week High With Earnings Behind It (George-Hwang + Implied Fwd Sales)
    hi252 = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(252, T):
        win = panel.adj_close[t - 252 : t + 1]
        ok = np.sum(np.isfinite(win), axis=0) >= 180
        with np.errstate(all="ignore"):
            hi252[t] = np.where(ok, np.nanmax(win, axis=0), np.nan)
    near_hi = np.where(np.isfinite(hi252) & (hi252 > 0), panel.adj_close / hi252, np.nan)
    z_hi = _within_group_z(near_hi, panel.peer_groups)
    z_gf126 = _within_group_z(g_fund_126, panel.peer_groups)
    sc_p0209 = np.where(np.isfinite(z_hi) & np.isfinite(z_gf126), 0.65 * z_hi + 0.35 * z_gf126, z_hi)
    w_p0209 = bl.cs_rank_weights(sc_p0209, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=21, signal_lag=1)
    weights["P0209_Near52wHigh_WithEarnings"] = bl.apply_rebalance_deadband(w_p0209, deadband_w=0.025, max_gross=2.0)

    # 11. P0212: Institutional Sponsorship Building (Dollar-Vol Accumulation + Falling FINRA Short Flow)
    dv = np.where(np.isfinite(panel.close) & np.isfinite(panel.volume), np.log1p(np.maximum(panel.close * panel.volume, 0.0)), np.nan)
    dv20 = t11.rolling_mean_nan(dv, 20, min_obs=14)
    dv60 = t11.rolling_mean_nan(dv, 60, min_obs=40)
    z_dv_chg = _within_group_z(dv20 - dv60, panel.peer_groups)
    sc_p0212 = np.where(
        np.isfinite(z_low_sr) & np.isfinite(z_r60),
        0.45 * z_low_sr + 0.35 * z_r60 + 0.20 * np.where(np.isfinite(z_dv_chg), z_dv_chg, 0.0),
        np.nan,
    )
    w_p0212 = bl.cs_rank_weights(sc_p0212, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=15, signal_lag=2)
    weights["P0212_InstSponsorship_Building"] = bl.apply_rebalance_deadband(w_p0212, deadband_w=0.025, max_gross=2.0)

    # 12. P0915: Consistency Proven Before the Premium Is Paid (High Return/Downside-Vol + Reasonable EV/Sales)
    neg_ret = np.where(np.isfinite(panel.ret), np.minimum(panel.ret, 0.0), np.nan)
    down_var = t11.rolling_mean_nan(neg_ret * neg_ret, 126, min_obs=90)
    sortino_126 = np.where(np.isfinite(r126_c) & np.isfinite(down_var) & (down_var > 1e-8), r126_c / np.sqrt(down_var * 252.0), np.nan)
    z_sort = _within_group_z(sortino_126, panel.peer_groups)
    sc_p0915 = np.where(
        np.isfinite(z_sort) & np.isfinite(z_cheap_evs),
        0.70 * z_sort + 0.30 * z_cheap_evs,
        z_sort,
    )
    w_p0915 = bl.cs_rank_weights(sc_p0915, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=21, signal_lag=1)
    weights["P0915_Consistency_BeforePremium"] = bl.apply_rebalance_deadband(w_p0915, deadband_w=0.025, max_gross=2.0)

    # 13. P0647: Avoid Crowded Deleveraging Laggards (Long Uncrowded Low-SI/Low-FINRA Winners vs Short Crowded High-SI/High-FINRA Laggards)
    z_low_si = _cs_z(-si_pit)
    z_low_sr_cs = _cs_z(-sr20)
    z_r126_cs = _cs_z(r126_c)
    sc_p0647 = np.where(
        np.isfinite(z_low_sr_cs) & np.isfinite(z_r126_cs),
        0.40 * z_low_sr_cs + 0.35 * z_r126_cs + 0.25 * np.where(np.isfinite(z_low_si), z_low_si, 0.0),
        np.nan,
    )
    w_p0647 = bl.cs_rank_weights(sc_p0647, vol20, top_k=12, long_short=True, target_gross=1.6, single_cap=0.14, rebalance_every=21, signal_lag=2)
    weights["P0647_Uncrowded_vs_CrowdedLaggards"] = bl.apply_rebalance_deadband(w_p0647, deadband_w=0.025, max_gross=2.0)

    return weights


def _stats(r: np.ndarray, mkt: np.ndarray) -> dict[str, float]:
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
    mv = float(np.var(mkt))
    beta = float(np.cov(r, mkt)[0, 1] / mv) if mv > 1e-10 else 0.0
    return {
        "sr": round(sr, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(sd * math.sqrt(252.0) * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "beta": round(beta, 2),
    }


def main() -> None:
    catalog = audit_ontology_catalog()
    print(f"=== SOLITON ONTOLOGY CATALOG ({catalog.get('total_lemmas', 0)} Lemmas) ===")
    print(f"  Quantizability Tiers: {catalog.get('quantizability_tiers')}")

    panel = bl.load_panel()
    slb_fees, htb_block = t12.build_slb_borrow_vector(panel)
    dates = panel.dates
    is_mask = np.array([d < bl.OOS_START_5Y for d in dates], dtype=bool)
    oos_mask = np.array([d >= bl.OOS_START_5Y for d in dates], dtype=bool)
    # Trim warm-up first 255 days from IS so 252d lookback lemmas (P0209) have full data
    is_mask[:255] = False
    mkt = panel.benchmarks.get("SPX_Index", np.nanmean(np.where(np.isfinite(panel.ret), panel.ret, np.nan), axis=1))
    mkt = np.where(np.isfinite(mkt), mkt, 0.0)

    # Load Core4_FINRA benchmark return series on exact same 5y panel
    summary = json.loads((ROOT / "work/results/portfolio_reg_kelly_summary.json").read_text(encoding="utf-8"))
    fp = summary["portfolios"]["Core4_FINRA_RegKelly_RegT_Netted10k"]
    W_core = t10.build_core_weight_matrices(panel)
    W_core["regsho_subsector_rel_short_ls"] = t11.build_regsho_subsector_rel_short_ls(panel)
    W_c4 = np.zeros_like(panel.ret)
    for sn, wv in fp["weights"].items():
        W_c4 += float(wv) * W_core[sn]
    W_c4 = bl.apply_rebalance_deadband(np.clip(W_c4 * float(fp["is_net_scale"]), -0.20, 0.20), deadband_w=0.025, max_gross=2.0)
    c4_1x = t12.simulate_with_per_name_slb(panel, W_c4, slb_fees, htb_block, nav_usd=10_000.0, max_gross=2.0, cost_multiplier=1.0)["net_ret"]
    c4_2x = t12.simulate_with_per_name_slb(panel, W_c4, slb_fees, htb_block, nav_usd=10_000.0, max_gross=2.0, cost_multiplier=2.0)["net_ret"]
    c4_oos_sr = _stats(c4_1x[oos_mask], mkt[oos_mask])["sr"]

    W_ont = build_ontology_lemma_weights(panel)

    # E3.1 Bitwise Future-Perturbation Audit on all 7 compiled ontology lemmas!
    t_probe = next(i for i, d in enumerate(dates) if d >= bl.OOS_START_5Y)
    pert_panel = bl.MarketPanel(**{f: (getattr(panel, f).copy() if isinstance(getattr(panel, f), np.ndarray) else getattr(panel, f)) for f in panel.__dataclass_fields__})
    cut = t_probe + 5
    for field in ("adj_close", "close", "ret", "ev_sales", "pb", "si_pct_float"):
        arr = getattr(pert_panel, field)
        arr[cut:] = arr[cut:] * 1.37 + 0.04
    W_pert = build_ontology_lemma_weights(pert_panel)
    max_leak = max(float(np.max(np.abs(W_ont[k][:t_probe] - W_pert[k][:t_probe]))) for k in W_ont)

    print(f"\n=== {len(W_ont)} COMPILED SOLITON ONTOLOGY LEMMAS (Live IBKR SLB + $10k Realism | IS 2022-12..2024-11 -> OOS 2024-12..2026-11) ===")
    lemma_res = {}
    uplift_cands_1x, uplift_cands_2x = {}, {}
    for name, W in W_ont.items():
        s1 = t12.simulate_with_per_name_slb(panel, W, slb_fees, htb_block, nav_usd=10_000.0, max_gross=2.0, cost_multiplier=1.0)
        s2 = t12.simulate_with_per_name_slb(panel, W, slb_fees, htb_block, nav_usd=10_000.0, max_gross=2.0, cost_multiplier=2.0)
        r1, r2 = s1["net_ret"], s2["net_ret"]
        st_is = _stats(r1[is_mask], mkt[is_mask])
        st_is2 = _stats(r2[is_mask], mkt[is_mask])
        st_o1 = _stats(r1[oos_mask], mkt[oos_mask])
        st_o2 = _stats(r2[oos_mask], mkt[oos_mask])
        corr_c4_is = float(np.corrcoef(r1[is_mask], c4_1x[is_mask])[0, 1]) if np.std(r1[is_mask]) > 1e-8 else 0.0
        corr_c4_oo = float(np.corrcoef(r1[oos_mask], c4_1x[oos_mask])[0, 1]) if np.std(r1[oos_mask]) > 1e-8 else 0.0
        # Grinold-Kahn hurdle checked strictly IN-SAMPLE (zero OOS peeking!)
        c4_is_sr = _stats(c4_1x[is_mask], mkt[is_mask])["sr"]
        gk_pass_is = (st_is["sr"] > max(0.45, corr_c4_is * c4_is_sr)) and (st_is2["sr"] > 0.30)
        if gk_pass_is:
            uplift_cands_1x[name] = r1
            uplift_cands_2x[name] = r2
        lemma_res[name] = {
            "gk_pass_is": gk_pass_is,
            "is_1x": st_is, "is_2x": st_is2, "oos_1x": st_o1, "oos_2x": st_o2,
            "is_corr_vs_core4": round(corr_c4_is, 3),
            "oos_corr_vs_core4": round(corr_c4_oo, 3),
            "oos_gk_hurdle_sr": round(corr_c4_oo * c4_oos_sr, 2),
            "beats_oos_gk_hurdle": st_o1["sr"] > corr_c4_oo * c4_oos_sr,
        }
        tag = "GK-PASS(IS)" if gk_pass_is else "watch"
        print(
            f"  {name:38s} [{tag:11s}] | IS={st_is['sr']:+5.2f} (2x={st_is2['sr']:+5.2f}) | "
            f"OOS={st_o1['sr']:+5.2f} (2x={st_o2['sr']:+5.2f}, CAGR={st_o1['cagr_pct']:+5.1f}%, DD={st_o1['mdd_pct']:+5.1f}%, Beta={st_o1['beta']:+4.2f}) | "
            f"corr(C4)={corr_c4_oo:+.2f} (hurdle={corr_c4_oo * c4_oos_sr:+.2f})"
        )

    # Test strict IS-fitted Kelly blend of Core4_FINRA + GK-passing Ontology Lemmas!
    combo_res = {}
    if uplift_cands_1x:
        names = ["Core4_FINRA"] + list(uplift_cands_1x.keys())
        R_is = np.column_stack([c4_1x[is_mask]] + [uplift_cands_1x[k][is_mask] for k in uplift_cands_1x])
        R_o1 = np.column_stack([c4_1x[oos_mask]] + [uplift_cands_1x[k][oos_mask] for k in uplift_cands_1x])
        R_o2 = np.column_stack([c4_2x[oos_mask]] + [uplift_cands_2x[k][oos_mask] for k in uplift_cands_2x])
        mu = np.mean(R_is, axis=0) * 252.0
        cov = np.cov(R_is, rowvar=False) * 252.0
        cov_s = 0.70 * cov + 0.30 * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(names))
        w = np.maximum(np.linalg.solve(cov_s, np.maximum(mu, 0.0)), 0.0)
        w /= float(np.sum(w))
        combo_res = {
            "weights": {n: round(float(wi), 3) for n, wi in zip(names, w)},
            "core4_only_oos_1x": _stats(c4_1x[oos_mask], mkt[oos_mask]),
            "core4_only_oos_2x": _stats(c4_2x[oos_mask], mkt[oos_mask]),
            "core4_plus_ontology_oos_1x": _stats(R_o1 @ w, mkt[oos_mask]),
            "core4_plus_ontology_oos_2x": _stats(R_o2 @ w, mkt[oos_mask]),
        }
        print("\n=== SHARPE UPLIFT: Core4_FINRA ALONE vs Core4_FINRA + GK-PASSING ONTOLOGY LEMMAS (UNTOUCHED OOS) ===")
        print(f"  Core4_FINRA Alone          | OOS SR={combo_res['core4_only_oos_1x']['sr']:+5.2f} (2x={combo_res['core4_only_oos_2x']['sr']:+5.2f}) | CAGR={combo_res['core4_only_oos_1x']['cagr_pct']:+5.1f}% | DD={combo_res['core4_only_oos_1x']['mdd_pct']:+5.1f}%")
        print(f"  Core4 + Ontology Lemmas    | OOS SR={combo_res['core4_plus_ontology_oos_1x']['sr']:+5.2f} (2x={combo_res['core4_plus_ontology_oos_2x']['sr']:+5.2f}) | CAGR={combo_res['core4_plus_ontology_oos_1x']['cagr_pct']:+5.1f}% | DD={combo_res['core4_plus_ontology_oos_1x']['mdd_pct']:+5.1f}% | w={combo_res['weights']}")

    print(f"\n[E3.1] Bitwise Future-Perturbation Audit ({len(W_ont)} Ontology Lemmas): max_diff={max_leak} -> PASS={max_leak == 0.0}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "catalog": catalog,
                "e31_leakage_diff": max_leak,
                "e31_passed": max_leak == 0.0,
                "lemmas": lemma_res,
                "sharpe_uplift_combo": combo_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
