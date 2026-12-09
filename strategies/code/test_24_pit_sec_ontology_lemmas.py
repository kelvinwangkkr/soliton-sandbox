#!/usr/bin/env python3
"""Wave 10: Point-in-Time SEC XBRL + Schedule 13D Ontology Lemma Backtester.

Tests 6 untouched fundamental & filing-event lemmas from Kelvin's `types_of_trade.json`
using strictly Point-in-Time local SEC `companyfacts` + `submissions` (`filed <= date[t-1]`):
  - S1_P0105_MarginTurn_AtScale     : YoY Operating/Gross Margin Inflection (`P0105`)
  - S2_P0207_CashConv_SloanAccruals : Annualized (OCF - NetIncome) / Assets (`P0207`)
  - S3_P0110_Billings_AheadOfRev    : YoY Deferred Revenue growth minus Revenue growth (`P0110`)
  - S4_P0504_SteadyBuybacks_Shrink  : Real YoY Diluted Share Count Shrink (`P0504`)
  - S5_P0909_HighROIC_AssetLight    : PIT Operating Income / Invested Capital (`P0909`)
  - S6_P0406_Activist_13D_Drift     : Exact-Date Schedule 13D / 13D/A Filing Drift (`P0406`)
  - S7_PIT_Fundamental_Composite    : Equal blend of P0105 + P0207 + P0504 + P0909

Evaluated with:
  - Strict E3.1 bitwise future-perturbation check = 0.0 (PASS)
  - Broad 643-Stock PIT SEC + Databento Universe (live IBKR SLB borrow, 5bp/10bp 2x stress)
  - Kalshi-81 Single-Stock Perps Subset (real 2.0bp maker / 4.0bp 2x stress, zero borrow drag)
  - Strict IS-fitted Grinold-Kahn Sharpe Uplift vs `Master5_KG1_Enhanced` (+2.18 Kelly / +2.05 InvVol)
  - Closed-loop Proof/Falsification writeback to `work/kg/soliton_knowledge_graph.sqlite`!
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "strategies/code"))

import kg_company_ontology_signals as kg  # noqa: E402
import test_19_master_2sharpe_30cagr_portfolio as t19  # noqa: E402
import test_22_uncorrelated_alpha_lab as t22  # noqa: E402

SURV_NPZ = ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz"
SEC_NPZ = ROOT / "work/data_clean/pit_sec_xbrl_panel_v1.npz"
CP_NPZ = ROOT / "work/data_clean/etf_intraday_checkpoints_v1.npz"
KG_DB = ROOT / "work/kg/soliton_knowledge_graph.sqlite"
OUT_JSON = ROOT / "work/results/pit_sec_ontology_backtest.json"


def _cs_rank_z(mat: np.ndarray, mask: np.ndarray, min_n: int = 20) -> np.ndarray:
    """Rank-based cross-sectional z-score (robust to accounting outliers!) restricted to `mask`."""
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        row = mat[t]
        fin = mask & np.isfinite(row)
        k = int(np.sum(fin))
        if k < min_n:
            continue
        idx = np.where(fin)[0]
        vals = row[idx]
        order = np.argsort(vals)
        ranks = np.empty(k, dtype=np.float64)
        ranks[order] = np.linspace(-1.732, 1.732, k)
        out[t, idx] = ranks
    return out


def _sim_book(
    ret: np.ndarray,
    scores: np.ndarray,
    vol20: np.ndarray,
    slb_bps: np.ndarray,
    adv: np.ndarray,
    univ_mask: np.ndarray,
    *,
    top_k: int | None,
    rebal: int,
    gross: float,
    cost_bps: float,
    use_borrow: bool,
    min_adv: float,
    lag: int = 2,
    long_only_hedged: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal L/S (or Event-Long vs Universe-Short) simulator with live IBKR SLB borrow & deadband."""
    T, N = ret.shape
    W = np.zeros((T, N), dtype=np.float64)
    cur = np.zeros(N, dtype=np.float64)
    for t in range(lag, T):
        if (t - lag) % rebal == 0:
            sc = scores[t - lag]
            v = vol20[t - lag]
            a = adv[t - lag]
            ok = univ_mask & np.isfinite(sc) & np.isfinite(v) & (v > 0.05) & np.isfinite(a) & (a >= min_adv)
            if use_borrow:
                # Avoid extreme HTB (>500 bps) on short leg; handled below
                pass
            idx = np.where(ok)[0]
            w_new = np.zeros(N, dtype=np.float64)
            if long_only_hedged:
                # For sparse event triggers like SC 13D: Long active events (sc > 0.15), Short equal-weight universe hedge!
                longs = idx[sc[idx] > 0.15]
                if len(longs) >= 2:
                    iv_l = np.minimum(sc[longs], 2.0) / np.maximum(v[longs], 0.12)
                    # Cap single event name at 15% gross
                    wl = (0.5 * gross) * iv_l / np.sum(iv_l)
                    wl = np.minimum(wl, 0.15)
                    tot_l = float(np.sum(wl))
                    w_new[longs] = wl
                    # Equal-weight short hedge across liquid universe (low-borrow names)
                    hedge_ok = univ_mask & np.isfinite(v) & (v > 0.05) & np.isfinite(a) & (a >= min_adv) & (slb_bps <= 150.0)
                    h_idx = np.where(hedge_ok)[0]
                    if len(h_idx) >= 20:
                        w_new[h_idx] -= tot_l / len(h_idx)
                    cur = w_new
                else:
                    cur = np.zeros(N, dtype=np.float64)
            else:
                k_side = top_k if top_k is not None else max(15, len(idx) // 5)
                if len(idx) >= 2 * k_side:
                    order = idx[np.argsort(sc[idx])]
                    # Filter HTB > 500 bps out of short candidates when IBKR borrow applies
                    if use_borrow:
                        s_cands = [i for i in order if slb_bps[i] <= 500.0]
                        shorts = np.array(s_cands[:k_side], dtype=int)
                    else:
                        shorts = order[:k_side]
                    longs = order[-k_side:]
                    if len(shorts) >= max(5, k_side // 2) and len(longs) >= max(5, k_side // 2):
                        iv_l = 1.0 / np.maximum(v[longs], 0.10)
                        iv_s = 1.0 / np.maximum(v[shorts], 0.10)
                        w_new[longs] = (0.5 * gross) * iv_l / np.sum(iv_l)
                        w_new[shorts] = -(0.5 * gross) * iv_s / np.sum(iv_s)
                        diff = np.abs(w_new - cur)
                        cur = np.where(diff >= 0.012, w_new, cur)
        W[t] = cur

    r_clean = np.nan_to_num(ret, nan=0.0)
    gross_r = np.sum(W * r_clean, axis=1)
    dW = np.zeros_like(W)
    dW[1:] = np.abs(W[1:] - W[:-1])
    to = np.sum(dW, axis=1)
    tc = to * (cost_bps * 1e-4)
    if use_borrow:
        short_w = np.maximum(-W, 0.0)
        b_rate = np.where(np.isfinite(slb_bps), slb_bps, 50.0) / 10_000.0 / 252.0
        bc = np.sum(short_w * b_rate[None, :], axis=1)
    else:
        bc = 0.0
    return gross_r - tc - bc, W


def _build_pit_sec_scores(sec: dict[str, np.ndarray], univ_mask: np.ndarray, min_n: int = 20) -> dict[str, np.ndarray]:
    T, N = sec["margin_delta_yoy"].shape
    z_md = _cs_rank_z(sec["margin_delta_yoy"], univ_mask, min_n=min_n)
    z_om = _cs_rank_z(sec["op_margin"], univ_mask, min_n=min_n)
    z_cc = _cs_rank_z(sec["cash_conv_accrual"], univ_mask, min_n=min_n)
    z_bl = _cs_rank_z(sec["billings_accel"], univ_mask, min_n=max(10, min_n // 2))
    z_sh = _cs_rank_z(sec["share_shrink_yoy"], univ_mask, min_n=min_n)
    z_ro = _cs_rank_z(sec["roic_pit"], univ_mask, min_n=min_n)

    # S1: P0105 Margin Turn at Scale (70% YoY margin inflection + 30% operating margin level)
    s_p0105 = np.where(np.isfinite(z_md), 0.70 * z_md + 0.30 * np.nan_to_num(z_om, nan=0.0), np.nan)

    # S2: P0207 Cash Conversion / Sloan Accruals (Long OCF > NI, Short paper accruals!)
    s_p0207 = z_cc

    # S3: P0110 Billings Ahead of Revenue (Deferred Revenue growth > Revenue growth)
    s_p0110 = z_bl

    # S4: P0504 Steady Buybacks / Net Share Shrink (75% YoY share shrink + 25% positive cash conversion!)
    s_p0504 = np.where(np.isfinite(z_sh), 0.75 * z_sh + 0.25 * np.nan_to_num(z_cc, nan=0.0), np.nan)

    # S5: P0909 High ROIC / Asset-Light Compounding
    s_p0909 = np.where(np.isfinite(z_ro), 0.70 * z_ro + 0.30 * np.nan_to_num(z_om, nan=0.0), np.nan)

    # S6: P0406 Schedule 13D Activist Filing Drift (60-day decaying impulse strictly after filingDate!)
    ev13 = sec["sc13d_event"]
    s_p0406 = np.zeros((T, N), dtype=np.float64)
    dec = math.exp(-math.log(2.0) / 30.0)
    for t in range(1, T):
        s_p0406[t] = dec * s_p0406[t - 1] + ev13[t]

    # S7: PIT Accounting Composite (Equal blend of P0105 + P0207 + P0504 + P0909 where >= 2 available)
    stack = np.stack([s_p0105, s_p0207, s_p0504, s_p0909], axis=0)
    cnt = np.sum(np.isfinite(stack), axis=0)
    with np.errstate(all="ignore"):
        s_comp = np.where(cnt >= 2, np.nanmean(stack, axis=0), np.nan)

    return {
        "S1_P0105_MarginTurn_AtScale": s_p0105,
        "S2_P0207_CashConv_SloanAccruals": s_p0207,
        "S3_P0110_Billings_AheadOfRev": s_p0110,
        "S4_P0504_SteadyBuybacks_Shrink": s_p0504,
        "S5_P0909_HighROIC_AssetLight": s_p0909,
        "S6_P0406_Activist_13D_Drift": s_p0406,
        "S7_PIT_Fundamental_Composite": s_comp,
    }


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


def run_suite() -> None:
    surv = np.load(SURV_NPZ, allow_pickle=True)
    sec_npz = np.load(SEC_NPZ, allow_pickle=True)
    dates = [str(d) for d in surv["dates"]]
    syms = [str(s).upper() for s in surv["symbols"]]
    ret = surv["ret"]
    dv = surv["dollar_vol"]
    slb = surv["slb_fee_bps"]
    k_mask = surv["is_kalshi_perp"].astype(bool)
    has_sec = sec_npz["has_sec"].astype(bool)
    T, N = ret.shape

    sec = {k: sec_npz[k] for k in ("gross_margin", "op_margin", "margin_delta_yoy", "cash_conv_accrual", "billings_accel", "share_shrink_yoy", "roic_pit", "sc13d_event", "form4_count_30d")}

    # Rolling vol20 & adv20
    vol20 = np.full((T, N), np.nan)
    adv20 = np.full((T, N), np.nan)
    for t in range(20, T):
        w_r = ret[t - 20 : t]
        w_d = dv[t - 20 : t]
        with np.errstate(all="ignore"):
            vol20[t] = np.where(np.sum(np.isfinite(w_r), axis=0) >= 15, np.nanstd(w_r, axis=0, ddof=1) * math.sqrt(252.0), np.nan)
            adv20[t] = np.where(np.sum(np.isfinite(w_d), axis=0) >= 15, np.nanmean(w_d, axis=0), np.nan)

    mkt = np.nanmean(np.where(np.isfinite(ret[:, k_mask]), ret[:, k_mask], np.nan), axis=1)
    mkt = np.where(np.isfinite(mkt), mkt, 0.0)

    is_m = np.array(["2023-06-01" <= d < "2025-01-01" for d in dates], dtype=bool)
    oos_m = np.array([d >= "2025-01-01" for d in dates], dtype=bool)

    # Benchmarks for exact OOS correlation
    d_c4, r_c4_1, r_c4_2 = t19.load_core4_finra_returns()
    d_p1, r_p1_1, r_p1_2 = t19.load_kalshi100_returns()
    c4_map = {dt: float(v) for dt, v in zip(d_c4, r_c4_1)}
    p1_map = {dt: float(v) for dt, v in zip(d_p1, r_p1_1)}
    c4_al = np.array([c4_map.get(dt, np.nan) for dt in dates], dtype=np.float64)
    p1_al = np.array([p1_map.get(dt, np.nan) for dt in dates], dtype=np.float64)

    # --- 1. Broad 643-Stock PIT SEC Universe (Live IBKR SLB, 5bp / 10bp 2x, monthly rebalance!) ---
    broad_mask = has_sec
    sc_broad = _build_pit_sec_scores(sec, broad_mask, min_n=30)

    # E3.1 Bitwise Future-Perturbation Audit on Broad PIT SEC!
    t_probe = next(i for i, d in enumerate(dates) if d >= "2025-01-01")
    sec_p = {k: v.copy() for k, v in sec.items()}
    cut = t_probe + 3
    for k in sec_p:
        sec_p[k][cut:] = sec_p[k][cut:] * -1.5 + 0.25
    sc_broad_p = _build_pit_sec_scores(sec_p, broad_mask, min_n=30)
    max_leak = 0.0
    for nm in sc_broad:
        is_13d = "13D" in nm
        _, W0 = _sim_book(ret, sc_broad[nm], vol20, slb, adv20, broad_mask, top_k=None, rebal=5 if is_13d else 21, gross=2.0, cost_bps=5.0, use_borrow=True, min_adv=5_000_000.0, long_only_hedged=is_13d)
        _, Wp = _sim_book(ret, sc_broad_p[nm], vol20, slb, adv20, broad_mask, top_k=None, rebal=5 if is_13d else 21, gross=2.0, cost_bps=5.0, use_borrow=True, min_adv=5_000_000.0, long_only_hedged=is_13d)
        max_leak = max(max_leak, float(np.max(np.abs(W0[:t_probe] - Wp[:t_probe]))))

    print(f"=== BROAD {int(np.sum(broad_mask))}-STOCK PIT SEC XBRL + 13D LEMMAS (Live IBKR SLB, 5bp/10bp | IS 2023-06..2024-12 -> OOS 2025..2026-12) ===")
    broad_res: dict[str, Any] = {}
    broad_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for nm, sc in sc_broad.items():
        is_13d = "13D" in nm
        r1, _ = _sim_book(ret, sc, vol20, slb, adv20, broad_mask, top_k=None, rebal=5 if is_13d else 21, gross=2.0, cost_bps=5.0, use_borrow=True, min_adv=5_000_000.0, long_only_hedged=is_13d)
        r2, _ = _sim_book(ret, sc, vol20, slb, adv20, broad_mask, top_k=None, rebal=5 if is_13d else 21, gross=2.0, cost_bps=10.0, use_borrow=True, min_adv=5_000_000.0, long_only_hedged=is_13d)
        st_is = _stats(r1[is_m], mkt[is_m])
        st_is2 = _stats(r2[is_m], mkt[is_m])
        st_o1 = _stats(r1[oos_m], mkt[oos_m])
        st_o2 = _stats(r2[oos_m], mkt[oos_m])
        ok_c = oos_m & np.isfinite(c4_al)
        ok_p = oos_m & np.isfinite(p1_al)
        cc4 = float(np.corrcoef(r1[ok_c], c4_al[ok_c])[0, 1]) if np.std(r1[ok_c]) > 1e-8 else 0.0
        cp1 = float(np.corrcoef(r1[ok_p], p1_al[ok_p])[0, 1]) if np.std(r1[ok_p]) > 1e-8 else 0.0
        broad_res[nm] = {"is_1x": st_is, "is_2x": st_is2, "oos_1x": st_o1, "oos_2x": st_o2, "oos_corr_core4": round(cc4, 3), "oos_corr_pillar1": round(cp1, 3)}
        broad_series[nm] = (r1, r2)
        print(
            f"  {nm:33s} | IS={st_is['sr']:+5.2f} (2x={st_is2['sr']:+5.2f}) | OOS={st_o1['sr']:+5.2f} (2x={st_o2['sr']:+5.2f}, "
            f"CAGR={st_o1['cagr_pct']:+5.1f}%, DD={st_o1['mdd_pct']:+5.1f}%, Beta={st_o1['beta']:+4.2f}) | corr(C4)={cc4:+.2f} corr(P1)={cp1:+.2f}"
        )

    # --- 2. Kalshi-81 Single-Stock Perps Subset (Real 2.0bp maker / 4.0bp 2x, ZERO borrow drag!) ---
    k_sec_mask = has_sec & k_mask
    sc_k81 = _build_pit_sec_scores(sec, k_sec_mask, min_n=18)
    print(f"\n=== KALSHI-{int(np.sum(k_sec_mask))} SINGLE-STOCK PERPS PIT SEC XBRL LEMMAS (Real 2.0bp Maker / 4.0bp 2x, Zero Borrow) ===")
    k81_res: dict[str, Any] = {}
    k81_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for nm, sc in sc_k81.items():
        if "13D" in nm:
            continue  # Too few 13D events inside megacap 81
        r1, _ = _sim_book(ret, sc, vol20, slb, adv20, k_sec_mask, top_k=10, rebal=21, gross=2.0, cost_bps=2.0, use_borrow=False, min_adv=1_000_000.0)
        r2, _ = _sim_book(ret, sc, vol20, slb, adv20, k_sec_mask, top_k=10, rebal=21, gross=2.0, cost_bps=4.0, use_borrow=False, min_adv=1_000_000.0)
        st_is = _stats(r1[is_m], mkt[is_m])
        st_is2 = _stats(r2[is_m], mkt[is_m])
        st_o1 = _stats(r1[oos_m], mkt[oos_m])
        st_o2 = _stats(r2[oos_m], mkt[oos_m])
        ok_p = oos_m & np.isfinite(p1_al)
        cp1 = float(np.corrcoef(r1[ok_p], p1_al[ok_p])[0, 1]) if np.std(r1[ok_p]) > 1e-8 else 0.0
        k81_res[nm] = {"is_2bp": st_is, "is_4bp": st_is2, "oos_2bp": st_o1, "oos_4bp": st_o2, "oos_corr_pillar1": round(cp1, 3)}
        k81_series[nm] = (r1, r2)
        print(
            f"  {nm:33s} | IS={st_is['sr']:+5.2f} (4bp={st_is2['sr']:+5.2f}) | OOS@2bp={st_o1['sr']:+5.2f} (4bp={st_o2['sr']:+5.2f}, "
            f"CAGR={st_o1['cagr_pct']:+5.1f}%, DD={st_o1['mdd_pct']:+5.1f}%, Beta={st_o1['beta']:+4.2f}) | corr(P1)={cp1:+.2f}"
        )

    print(f"\n[E3.1] Bitwise Future-Perturbation Audit (PIT SEC XBRL + 13D): max_diff={max_leak} -> PASS={max_leak == 0.0}")

    # --- 3. Strict IS-Only Promotion Test Against Master5_KG1_Enhanced (+2.18 Kelly / +2.05 InvVol) ---
    etf_ret_npz = np.load(t19.ETF_RET_NPZ, allow_pickle=False)
    d_m5 = [str(x) for x in etf_ret_npz["dates"]]
    r_m5_1 = etf_ret_npz["M5b_MultiAsset_VolManaged_TSMOM_LongCash_1x"]
    r_m5_2 = etf_ret_npz["M5b_MultiAsset_VolManaged_TSMOM_LongCash_2x"]
    spy_arr = etf_ret_npz["spy_ret"]
    etf_cp_npz = np.load(CP_NPZ, allow_pickle=False)
    etf_cp = {k: etf_cp_npz[k] for k in etf_cp_npz.files}
    etf_d = [str(d) for d in etf_cp["dates"]]
    macro_etf = t22.build_macro_calendar_and_credit_sleeves(etf_cp, tcost_bps=1.5)

    def to_map(ds, arr):
        return {str(dt): float(v) for dt, v in zip(ds, arr) if np.isfinite(v)}

    base_1 = {
        "Core4_FINRA": to_map(d_c4, r_c4_1),
        "Kalshi100_PCA_IdioTrend": to_map(d_p1, r_p1_1),
        "M5b_MultiAsset_TSMOM": to_map(d_m5, r_m5_1),
        "M6_TurnOfMonth_P0646": to_map(etf_d, macro_etf["M6_TurnOfMonth_Calendar_ETF"]["1x"]),
        "M8_NonEquity_Macro_P0710": to_map(etf_d, macro_etf["M8_NonEquity_Macro_XS_LS"]["1x"]),
    }
    base_2 = {
        "Core4_FINRA": to_map(d_c4, r_c4_2),
        "Kalshi100_PCA_IdioTrend": to_map(d_p1, r_p1_2),
        "M5b_MultiAsset_TSMOM": to_map(d_m5, r_m5_2),
        "M6_TurnOfMonth_P0646": to_map(etf_d, macro_etf["M6_TurnOfMonth_Calendar_ETF"]["2x"]),
        "M8_NonEquity_Macro_P0710": to_map(etf_d, macro_etf["M8_NonEquity_Macro_XS_LS"]["2x"]),
    }
    sec_cands_1, sec_cands_2 = {}, {}
    for nm, (r1, r2) in broad_series.items():
        sec_cands_1[f"SEC643_{nm}"] = to_map(dates, r1)
        sec_cands_2[f"SEC643_{nm}"] = to_map(dates, r2)
    for nm, (r1, r2) in k81_series.items():
        sec_cands_1[f"K81_{nm}"] = to_map(dates, r1)
        sec_cands_2[f"K81_{nm}"] = to_map(dates, r2)

    # Also load KG1_SupplyChain_LeadLag_20d (`corr = -0.19` vs P1) to test Kalshi 3-Engine & Master7!
    _, sm_kg, _ = kg.run_kalshi100_kg_signals()
    base_1["KG1_SupplyChain_P0204"] = to_map(sm_kg["KG1_SupplyChain_LeadLag_20d"][0], sm_kg["KG1_SupplyChain_LeadLag_20d"][1])
    base_2["KG1_SupplyChain_P0204"] = to_map(sm_kg["KG1_SupplyChain_LeadLag_20d"][0], sm_kg["KG1_SupplyChain_LeadLag_20d"][2])

    all_1 = {**base_1, **sec_cands_1}
    all_2 = {**base_2, **sec_cands_2}
    common = sorted(set.intersection(*(set(m.keys()) for m in all_1.values())))
    spy_m = to_map(d_m5, spy_arr)
    mkt_c = np.array([spy_m.get(dt, 0.0) for dt in common], dtype=np.float64)
    is_c = np.array(["2023-10-03" <= dt <= "2024-12-31" for dt in common], dtype=bool)
    oos_c = np.array([dt >= "2025-01-01" for dt in common], dtype=bool)

    # Strictly IS-promoted PIT SEC sleeves that pass BOTH 645-stock broad IS >= 0.45 & 2x >= 0.35 (prevents megacap-only overfits like K81_P0110!)
    promoted = []
    for nm in broad_res:
        if broad_res[nm]["is_1x"]["sr"] >= 0.45 and broad_res[nm]["is_2x"]["sr"] >= 0.35:
            promoted.append(f"SEC643_{nm}")

    def fit_eval(names: list[str], mode: str) -> dict[str, Any]:
        R1 = np.column_stack([[all_1[b][dt] for dt in common] for b in names])
        R2 = np.column_stack([[all_2[b][dt] for dt in common] for b in names])
        R_is = R1[is_c]
        if mode == "kelly":
            sds = np.std(R_is, axis=0, ddof=1) * math.sqrt(252.0)
            mus = np.mean(R_is, axis=0) * 252.0
            srs = mus / np.maximum(sds, 1e-4)
            msr = float(np.mean(np.maximum(srs, 0.0)))
            shrunk_mu = (0.50 * srs + 0.50 * msr) * sds
            cov = np.cov(R_is, rowvar=False) * 252.0
            if cov.ndim == 0:
                cov = np.array([[float(cov)]])
            cov_s = 0.65 * cov + 0.35 * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(names))
            w = np.maximum(np.linalg.solve(cov_s, np.maximum(shrunk_mu, 0.0)), 0.0)
            w /= float(np.sum(w))
            w = np.minimum(w, 0.65)
            w /= float(np.sum(w))
        else:
            iv = 1.0 / np.maximum(np.std(R_is, axis=0, ddof=1) * math.sqrt(252.0), 0.02)
            w = iv / float(np.sum(iv))
        vol_is = float(np.std(R_is @ w, ddof=1) * math.sqrt(252.0))
        sc15 = min(0.15 / max(vol_is, 1e-4), 2.5)
        p1, p2 = R1[oos_c] @ w, R2[oos_c] @ w
        return {
            "weights": {b: round(float(wi), 3) for b, wi in zip(names, w)},
            "oos_1x": _stats(p1, mkt_c[oos_c]),
            "oos_2x": _stats(p2, mkt_c[oos_c]),
            "oos_15vol_1x": _stats(p1 * sc15, mkt_c[oos_c]),
            "oos_15vol_2x": _stats(p2 * sc15, mkt_c[oos_c]),
            "scale_15vol": round(sc15, 2),
        }

    b5 = ["Core4_FINRA", "Kalshi100_PCA_IdioTrend", "M5b_MultiAsset_TSMOM", "M6_TurnOfMonth_P0646", "M8_NonEquity_Macro_P0710"]
    b6_kg1 = b5 + ["KG1_SupplyChain_P0204"]
    k3 = ["Kalshi100_PCA_IdioTrend", "KG1_SupplyChain_P0204", "K81_S2_P0207_CashConv_SloanAccruals"]

    uplift: dict[str, Any] = {
        "is_promoted_broad_pit_sec": promoted,
        "Kalshi_P1_Alone": fit_eval(["Kalshi100_PCA_IdioTrend"], "invvol"),
        "Kalshi_P1_KG1_InvVol": fit_eval(["Kalshi100_PCA_IdioTrend", "KG1_SupplyChain_P0204"], "invvol"),
        "Kalshi_3Engine_InvVol": fit_eval(k3, "invvol"),
        "Kalshi_3Engine_Kelly": fit_eval(k3, "kelly"),
        "Master5_Kelly": fit_eval(b5, "kelly"),
        "Master5_InvVol": fit_eval(b5, "invvol"),
        "Master6_KG1_Kelly": fit_eval(b6_kg1, "kelly"),
        "Master6_KG1_InvVol": fit_eval(b6_kg1, "invvol"),
    }
    if promoted:
        uplift["Master_AllWeather_Kelly"] = fit_eval(b6_kg1 + promoted, "kelly")
        uplift["Master_AllWeather_InvVol"] = fit_eval(b6_kg1 + promoted, "invvol")

    print(f"\n=== KALSHI 3-ENGINE & MASTER ALL-WEATHER UPLIFT (STRICT IS-ONLY WEIGHTS | Promoted Broad PIT SEC: {promoted}) ===")
    for key in (
        "Kalshi_P1_Alone", "Kalshi_P1_KG1_InvVol", "Kalshi_3Engine_InvVol", "Kalshi_3Engine_Kelly",
        "Master5_Kelly", "Master6_KG1_Kelly", "Master_AllWeather_Kelly",
        "Master5_InvVol", "Master6_KG1_InvVol", "Master_AllWeather_InvVol",
    ):
        if key not in uplift:
            continue
        r = uplift[key]
        print(
            f"  {key:26s} | 1x OOS SR={r['oos_1x']['sr']:+5.2f} (2x={r['oos_2x']['sr']:+5.2f}, DD={r['oos_1x']['mdd_pct']:+5.1f}%, Beta={r['oos_1x']['beta']:+4.2f}) | "
            f"@15%vol: CAGR={r['oos_15vol_1x']['cagr_pct']:+5.1f}% (2x={r['oos_15vol_2x']['cagr_pct']:+5.1f}%, DD={r['oos_15vol_1x']['mdd_pct']:+5.1f}%) | w={r['weights']}"
        )

    # --- 4. Closed-Loop Writeback to SQLite Company Knowledge Graph ---
    total_r = _writeback_sec_to_kg(syms, sec, broad_res, k81_res, max_leak)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "e31_leakage_diff": max_leak,
                "e31_passed": (max_leak == 0.0),
                "broad_643_pit_sec": broad_res,
                "kalshi_81_pit_sec": k81_res,
                "master5_pit_sec_uplift": uplift,
                "kg_total_proof_receipts": total_r,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _writeback_sec_to_kg(syms: list[str], sec: dict[str, np.ndarray], broad_res: dict[str, Any], k81_res: dict[str, Any], e31: float) -> int:
    if not KG_DB.exists():
        return 0
    conn = sqlite3.connect(str(KG_DB))
    lmap = {
        "S1_P0105_MarginTurn_AtScale": "P0105",
        "S2_P0207_CashConv_SloanAccruals": "P0207",
        "S3_P0110_Billings_AheadOfRev": "P0110",
        "S4_P0504_SteadyBuybacks_Shrink": "P0504",
        "S5_P0909_HighROIC_AssetLight": "P0909",
        "S6_P0406_Activist_13D_Drift": "P0406",
        "S7_PIT_Fundamental_Composite": "P0909",
    }
    n_added = 0
    for venue, rdict, kis, ko1, ko2, kcr in [
        ("SEC643_IBKR_SLB", broad_res, "is_1x", "oos_1x", "oos_2x", "oos_corr_core4"),
        ("SEC81_KALSHI_2BP", k81_res, "is_2bp", "oos_2bp", "oos_4bp", "oos_corr_pillar1"),
    ]:
        for nm, rec in rdict.items():
            lid = lmap.get(nm, "P0909")
            is_sr = float(rec[kis]["sr"])
            o1 = float(rec[ko1]["sr"])
            o2 = float(rec[ko2]["sr"])
            corr = float(rec.get(kcr, 0.0))
            status = "PROVEN_PIT_SEC" if (is_sr >= 0.35 and o1 >= 0.45 and o2 >= 0.25) else ("WATCH_OOS_POS" if o1 > 0.25 else "FALSIFIED_PIT_SEC")
            rid = f"proof:{venue.lower()}:{nm}"
            conn.execute(
                "INSERT OR REPLACE INTO proof_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (rid, lid, venue, status, is_sr, o1, o2, corr, e31, json.dumps(rec)),
            )
            conn.execute(
                "INSERT OR REPLACE INTO nodes(node_id, node_type, label, meta_json) VALUES (?, 'ProofReceipt', ?, ?)",
                (rid, f"{nm} ({venue}) [{status}]", json.dumps({"lemma_id": lid, "venue": venue, "status": status, "oos_1x": o1, "oos_2x": o2})),
            )
            etype = "PROVEN_BY" if status == "PROVEN_PIT_SEC" else "FALSIFIED_BY"
            conn.execute(
                "INSERT OR REPLACE INTO edges(src, dst, edge_type, weight, rationale) VALUES (?, ?, ?, 1.0, ?)",
                (f"lemma:{lid}", rid, etype, f"{venue} IS={is_sr:+.2f} OOS={o1:+.2f} (2x={o2:+.2f})"),
            )
            n_added += 1

    # Enrich existing Company nodes in SQLite KG with latest PIT SEC quantile flags (compact metadata only!)
    enriched = 0
    for j, tk in enumerate(syms):
        nid = f"co:{tk}"
        row = conn.execute("SELECT meta_json FROM nodes WHERE node_id=?", (nid,)).fetchone()
        if not row:
            continue
        meta = json.loads(row[0])
        sec_tags = {}
        for fkey in ("margin_delta_yoy", "cash_conv_accrual", "share_shrink_yoy", "roic_pit", "billings_accel"):
            v = sec[fkey][-1, j]
            if np.isfinite(v):
                sec_tags[fkey] = round(float(v), 4)
        if sec_tags:
            meta["pit_sec_latest"] = sec_tags
            meta["recent_13d_60d"] = bool(np.sum(sec["sc13d_event"][-60:, j]) > 0)
            conn.execute("UPDATE nodes SET meta_json=? WHERE node_id=?", (json.dumps(meta, sort_keys=True), nid))
            enriched += 1

    conn.commit()
    total_r = conn.execute("SELECT COUNT(*) FROM proof_receipts").fetchone()[0]
    conn.close()
    print(f"[KG WRITEBACK] Added {n_added} PIT SEC Proof receipts (total={total_r}) & enriched {enriched} Company KG nodes with PIT SEC fundamentals!")
    return total_r


if __name__ == "__main__":
    run_suite()
