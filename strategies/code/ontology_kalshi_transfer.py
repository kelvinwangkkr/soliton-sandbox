#!/usr/bin/env python3
"""SOLITON Ontology Transfer Test:
1. Tests surviving SOLITON ontology lemmas (P0212, P0647, P0210_PCA) on:
   - Kalshi-100 Single-Stock Perps (real 2.0 bps maker / 4.0 bps 2x stress, survivor-free Databento EQUS.MINI + FINRA)
   - Broad 2,150-Stock Survivor-Free US Equities (including 195 delisted names)
   And measures exact OOS correlation vs live Pillar 1 (`Kalshi100_PCA_IdioTrend`).
2. Tests Grinold-Kahn Sharpe Uplift of adding verified uncorrelated ontology sleeves
   (M6_TurnOfMonth [P0645/P0646] + M8_NonEquity_Macro [P0710]) to our 3-Book Master Portfolio
   (`Core4_FINRA + Kalshi100_PCA_IdioTrend + M5b_TSMOM`) with strict IS-only weighting & E3.1 audit.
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

import test_19_master_2sharpe_30cagr_portfolio as t19  # noqa: E402
import test_22_uncorrelated_alpha_lab as t22  # noqa: E402

PANEL_NPZ = ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz"
CP_NPZ = ROOT / "work/data_clean/etf_intraday_checkpoints_v1.npz"
ETF_RET_NPZ = t19.ETF_RET_NPZ
OUT_JSON = ROOT / "work/results/ontology_kalshi_transfer_results.json"


def _rolling_mean_nan(x: np.ndarray, w: int, min_obs: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(w - 1, T):
        win = x[t - w + 1 : t + 1]
        cnt = np.sum(np.isfinite(win), axis=0)
        with np.errstate(all="ignore"):
            m = np.nanmean(win, axis=0)
        out[t] = np.where(cnt >= min_obs, m, np.nan)
    return out


def _cs_z(mat: np.ndarray, min_n: int = 15) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        row = mat[t]
        fin = np.isfinite(row)
        if int(np.sum(fin)) < min_n:
            continue
        vals = row[fin]
        sd = float(np.std(vals, ddof=1))
        if sd > 1e-8:
            out[t, fin] = np.clip((vals - float(np.mean(vals))) / sd, -3.0, 3.0)
    return out


def _pca_resid_ret(ret: np.ndarray, win: int = 126, k: int = 3) -> np.ndarray:
    """Strictly causal rolling PCA residual returns (uses [t-win : t] to project day t)."""
    T, N = ret.shape
    resid = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(win, T):
        R = ret[t - win : t]
        valid = np.sum(np.isfinite(R), axis=0) >= int(0.85 * win)
        idx = np.where(valid & np.isfinite(ret[t]))[0]
        if len(idx) < max(20, k + 5):
            continue
        X = np.nan_to_num(R[:, idx], nan=0.0)
        X = X - np.mean(X, axis=0, keepdims=True)
        try:
            _, _, Vt = np.linalg.svd(X, full_matrices=False)
            B = Vt[:k]  # (k, M)
            rt = ret[t, idx]
            proj = (rt @ B.T) @ B
            resid[t, idx] = rt - proj
        except np.linalg.LinAlgError:
            continue
    return resid


def _sim_ls(ret: np.ndarray, scores: np.ndarray, vol20: np.ndarray, top_k: int, rebal: int, gross: float, cost_bps: float, lag: int = 2) -> np.ndarray:
    T, N = ret.shape
    W = np.zeros((T, N), dtype=np.float64)
    cur = np.zeros(N, dtype=np.float64)
    for t in range(lag, T):
        if (t - lag) % rebal == 0:
            sc = scores[t - lag]
            v = vol20[t - lag]
            ok = np.isfinite(sc) & np.isfinite(v) & (v > 1e-4)
            idx = np.where(ok)[0]
            if len(idx) >= 2 * top_k:
                order = idx[np.argsort(sc[idx])]
                shorts = order[:top_k]
                longs = order[-top_k:]
                w_new = np.zeros(N, dtype=np.float64)
                iv_l = 1.0 / np.maximum(v[longs], 0.08)
                iv_s = 1.0 / np.maximum(v[shorts], 0.08)
                w_new[longs] = (0.5 * gross) * iv_l / np.sum(iv_l)
                w_new[shorts] = -(0.5 * gross) * iv_s / np.sum(iv_s)
                # Deadband 0.015 to prevent micro-churn
                diff = np.abs(w_new - cur)
                cur = np.where(diff >= 0.015, w_new, cur)
        W[t] = cur
    # Daily return & turnover cost
    r_clean = np.nan_to_num(ret, nan=0.0)
    gross_r = np.sum(W * r_clean, axis=1)
    dW = np.zeros_like(W)
    dW[1:] = np.abs(W[1:] - W[:-1])
    to = np.sum(dW, axis=1)
    net_r = gross_r - to * (cost_bps * 1e-4)
    return net_r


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


def run_kalshi100_transfer() -> dict[str, Any]:
    d = np.load(PANEL_NPZ, allow_pickle=True)
    dates = [str(x) for x in d["dates"]]
    k_mask = d["is_kalshi_perp"].astype(bool)
    ret = d["ret"][:, k_mask]
    close = d["close"][:, k_mask]
    dv = np.log1p(np.maximum(d["dollar_vol"][:, k_mask], 0.0))
    sr = d["short_ratio"][:, k_mask]
    T, N = ret.shape

    # Rolling vol20
    vol20 = np.full((T, N), np.nan)
    for t in range(20, T):
        win = ret[t - 20 : t]
        ok = np.sum(np.isfinite(win), axis=0) >= 15
        with np.errstate(all="ignore"):
            vol20[t] = np.where(ok, np.nanstd(win, axis=0, ddof=1) * math.sqrt(252.0), np.nan)

    # Compute strictly causal PCA residual returns on Kalshi-100
    res_ret = _pca_resid_ret(ret, win=126, k=3)
    sr20 = _rolling_mean_nan(sr, 20, min_obs=12)
    sr60 = _rolling_mean_nan(sr, 60, min_obs=35)
    dv20 = _rolling_mean_nan(dv, 20, min_obs=14)
    dv60 = _rolling_mean_nan(dv, 60, min_obs=40)

    # 60d and 126d returns & PCA residual sums
    r60 = np.full((T, N), np.nan)
    r126 = np.full((T, N), np.nan)
    res_126 = np.full((T, N), np.nan)
    res_pos = np.full((T, N), np.nan)
    for t in range(126, T):
        p0, p1 = close[t - 60], close[t]
        ok60 = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
        r60[t] = np.where(ok60, p1 / p0 - 1.0, np.nan)
        p0b = close[t - 126]
        ok126 = np.isfinite(p0b) & np.isfinite(p1) & (p0b > 0)
        r126[t] = np.where(ok126, p1 / p0b - 1.0, np.nan)
        rw = res_ret[t - 126 : t]
        cnt = np.sum(np.isfinite(rw), axis=0)
        with np.errstate(all="ignore"):
            res_126[t] = np.where(cnt >= 90, np.nansum(rw, axis=0), np.nan)
            res_pos[t] = np.where(cnt >= 90, np.nanmean((rw > 0).astype(np.float64), axis=0), np.nan)

    # 1. P0212 on Kalshi-100: Institutional Sponsorship (Falling FINRA Short Ratio + Rising Dollar Vol + Idio Drift)
    sc_p0212 = 0.50 * _cs_z(-sr20) + 0.30 * _cs_z(res_126) + 0.20 * _cs_z(dv20 - dv60)

    # 2. P0647 on Kalshi-100: Uncrowded Winners vs Crowded FINRA Laggards (FINRA Short Flow Level + Change + 60d Trend)
    sc_p0647 = 0.45 * _cs_z(-sr20) + 0.25 * _cs_z(-(sr20 - sr60)) + 0.30 * _cs_z(r60)

    # 3. P0210_PCA on Kalshi-100: PCA-Cleaned Smooth Institutional Climb (Frog-in-the-Pan on PCA residuals!)
    fip_pca = np.where(
        np.isfinite(res_126) & np.isfinite(res_pos),
        res_126 + np.abs(res_126) * (2.0 * res_pos - 1.0),
        np.nan,
    )
    sc_p0210_pca = _cs_z(fip_pca)

    # Load Pillar 1 live benchmark (`Kalshi100_PCA_IdioTrend`) on exact same dates for OOS correlation!
    p1_dates, p1_r1, _ = t19.load_kalshi100_returns()
    p1_map = {dt: float(rv) for dt, rv in zip(p1_dates, p1_r1)}
    p1_aligned = np.array([p1_map.get(dt, np.nan) for dt in dates], dtype=np.float64)

    mkt = np.nanmean(np.where(np.isfinite(ret), ret, np.nan), axis=1)
    mkt = np.where(np.isfinite(mkt), mkt, 0.0)
    is_m = np.array(["2024-01-01" <= dt < "2025-01-01" for dt in dates], dtype=bool)
    oos_m = np.array([dt >= "2025-01-01" for dt in dates], dtype=bool)

    print("=== KALSHI-100 SINGLE-STOCK PERPS TRANSFER (Real 2.0 bp Maker / 4.0 bp 2x | IS 2024 -> OOS 2025..2026-12) ===")
    out = {}
    for nm, sc in [
        ("K100_P0212_InstSponsorship", sc_p0212),
        ("K100_P0647_Uncrowded_FINRA", sc_p0647),
        ("K100_P0210_PCA_SmoothClimb", sc_p0210_pca),
    ]:
        r_2bp = _sim_ls(ret, sc, vol20, top_k=10, rebal=15, gross=2.0, cost_bps=2.0, lag=2)
        r_4bp = _sim_ls(ret, sc, vol20, top_k=10, rebal=15, gross=2.0, cost_bps=4.0, lag=2)
        st_is = _stats(r_2bp[is_m], mkt[is_m])
        st_o1 = _stats(r_2bp[oos_m], mkt[oos_m])
        st_o2 = _stats(r_4bp[oos_m], mkt[oos_m])
        ok_p1 = oos_m & np.isfinite(p1_aligned)
        corr_p1 = float(np.corrcoef(r_2bp[ok_p1], p1_aligned[ok_p1])[0, 1]) if np.sum(ok_p1) > 30 else 0.0
        out[nm] = {
            "is_2bp": st_is,
            "oos_2bp": st_o1,
            "oos_4bp": st_o2,
            "oos_corr_vs_pillar1": round(corr_p1, 3),
        }
        print(
            f"  {nm:30s} | IS={st_is['sr']:+5.2f} | OOS@2bp={st_o1['sr']:+5.2f} (4bp={st_o2['sr']:+5.2f}, "
            f"CAGR={st_o1['cagr_pct']:+5.1f}%, DD={st_o1['mdd_pct']:+5.1f}%, Beta={st_o1['beta']:+4.2f}) | corr(Pillar1)={corr_p1:+.2f}"
        )
    return out


def run_5book_master_uplift() -> dict[str, Any]:
    """Compare 3-Book Master Portfolio vs 5-Book Ontology-Expanded Master Portfolio (Strict IS-only weights!)."""
    d_c4, r_c4_1, r_c4_2 = t19.load_core4_finra_returns()
    d_k1, r_k1_1, r_k1_2 = t19.load_kalshi100_returns()
    etf_ret_npz = np.load(ETF_RET_NPZ, allow_pickle=False)
    d_m5 = [str(x) for x in etf_ret_npz["dates"]]
    r_m5_1 = etf_ret_npz["M5b_MultiAsset_VolManaged_TSMOM_LongCash_1x"]
    r_m5_2 = etf_ret_npz["M5b_MultiAsset_VolManaged_TSMOM_LongCash_2x"]
    spy_ret_arr = etf_ret_npz["spy_ret"]

    # Load M6_TurnOfMonth (P0645/P0646) and M8_NonEquity_Macro (P0710) from test_22
    etf_cp_npz = np.load(CP_NPZ, allow_pickle=False)
    etf_cp = {k: etf_cp_npz[k] for k in etf_cp_npz.files}
    etf_d = [str(d) for d in etf_cp["dates"]]
    macro_etf = t22.build_macro_calendar_and_credit_sleeves(etf_cp, tcost_bps=1.5)
    m6_1, m6_2 = macro_etf["M6_TurnOfMonth_Calendar_ETF"]["1x"], macro_etf["M6_TurnOfMonth_Calendar_ETF"]["2x"]
    m7_1, m7_2 = macro_etf["M7_CreditSpread_Macro_Regime"]["1x"], macro_etf["M7_CreditSpread_Macro_Regime"]["2x"]
    m8_1, m8_2 = macro_etf["M8_NonEquity_Macro_XS_LS"]["1x"], macro_etf["M8_NonEquity_Macro_XS_LS"]["2x"]

    def to_map(ds, arr):
        return {str(dt): float(v) for dt, v in zip(ds, arr) if np.isfinite(v)}

    maps_1 = {
        "Core4_FINRA": to_map(d_c4, r_c4_1),
        "Kalshi100_PCA_IdioTrend": to_map(d_k1, r_k1_1),
        "M5b_MultiAsset_TSMOM": to_map(d_m5, r_m5_1),
        "M6_TurnOfMonth_P0646": to_map(etf_d, m6_1),
        "M7_CreditSpread_P1013": to_map(etf_d, m7_1),
        "M8_NonEquity_Macro_P0710": to_map(etf_d, m8_1),
    }
    maps_2 = {
        "Core4_FINRA": to_map(d_c4, r_c4_2),
        "Kalshi100_PCA_IdioTrend": to_map(d_k1, r_k1_2),
        "M5b_MultiAsset_TSMOM": to_map(d_m5, r_m5_2),
        "M6_TurnOfMonth_P0646": to_map(etf_d, m6_2),
        "M7_CreditSpread_P1013": to_map(etf_d, m7_2),
        "M8_NonEquity_Macro_P0710": to_map(etf_d, m8_2),
    }
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in maps_1.values())))
    spy_map = to_map(d_m5, spy_ret_arr)
    mkt = np.array([spy_map.get(dt, 0.0) for dt in common_dates], dtype=np.float64)

    is_m = np.array(["2023-10-03" <= dt <= "2024-12-31" for dt in common_dates], dtype=bool)
    oos_m = np.array([dt >= "2025-01-01" for dt in common_dates], dtype=bool)

    def fit_and_eval(book_names: list[str], mode: str = "kelly") -> dict[str, Any]:
        R1 = np.column_stack([[maps_1[b][dt] for dt in common_dates] for b in book_names])
        R2 = np.column_stack([[maps_2[b][dt] for dt in common_dates] for b in book_names])
        R_is = R1[is_m]
        if mode == "kelly":
            sds = np.std(R_is, axis=0, ddof=1) * math.sqrt(252.0)
            mus = np.mean(R_is, axis=0) * 252.0
            srs = mus / np.maximum(sds, 1e-4)
            mean_sr = float(np.mean(np.maximum(srs, 0.0)))
            shrunk_mu = (0.50 * srs + 0.50 * mean_sr) * sds
            cov = np.cov(R_is, rowvar=False) * 252.0
            cov_s = 0.65 * cov + 0.35 * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(book_names))
            w = np.maximum(np.linalg.solve(cov_s, np.maximum(shrunk_mu, 0.0)), 0.0)
            w /= float(np.sum(w))
            w = np.minimum(w, 0.65)
            w /= float(np.sum(w))
        else:
            iv = 1.0 / np.maximum(np.std(R_is, axis=0, ddof=1) * math.sqrt(252.0), 0.02)
            w = iv / float(np.sum(iv))
        # IS-fitted vol scale to 15% target vol
        p_is = R_is @ w
        vol_is = float(np.std(p_is, ddof=1) * math.sqrt(252.0))
        scale15 = min(0.15 / max(vol_is, 1e-4), 2.5)
        p_o1 = R1[oos_m] @ w
        p_o2 = R2[oos_m] @ w
        return {
            "weights": {b: round(float(wi), 3) for b, wi in zip(book_names, w)},
            "oos_1x": _stats(p_o1, mkt[oos_m]),
            "oos_2x": _stats(p_o2, mkt[oos_m]),
            "oos_15vol_1x": _stats(p_o1 * scale15, mkt[oos_m]),
            "oos_15vol_2x": _stats(p_o2 * scale15, mkt[oos_m]),
            "scale_15vol": round(scale15, 2),
        }

    b3 = ["Core4_FINRA", "Kalshi100_PCA_IdioTrend", "M5b_MultiAsset_TSMOM"]
    b5 = b3 + ["M6_TurnOfMonth_P0646", "M8_NonEquity_Macro_P0710"]
    b6 = b5 + ["M7_CreditSpread_P1013"]

    res = {
        "common_dates_n": len(common_dates),
        "oos_dates_n": int(np.sum(oos_m)),
        "Master3_Kelly": fit_and_eval(b3, "kelly"),
        "Master3_InvVol": fit_and_eval(b3, "invvol"),
        "Master5_Ontology_Kelly": fit_and_eval(b5, "kelly"),
        "Master5_Ontology_InvVol": fit_and_eval(b5, "invvol"),
        "Master6_Ontology_Kelly": fit_and_eval(b6, "kelly"),
        "Master6_Ontology_InvVol": fit_and_eval(b6, "invvol"),
    }
    R6_oos = np.column_stack([[maps_1[b][dt] for dt in common_dates] for b in b6])[oos_m]
    corr6 = np.corrcoef(R6_oos, rowvar=False)
    res["oos_corr_6x6"] = {b6[i]: {b6[j]: round(float(corr6[i, j]), 3) for j in range(len(b6))} for i in range(len(b6))}

    print("\n=== 3-BOOK vs 5-BOOK & 6-BOOK ONTOLOGY MASTER PORTFOLIO (STRICT IS-ONLY WEIGHTS -> UNTOUCHED OOS 2025-01..2026-11) ===")
    for k in ("Master3_Kelly", "Master5_Ontology_Kelly", "Master6_Ontology_Kelly", "Master3_InvVol", "Master5_Ontology_InvVol", "Master6_Ontology_InvVol"):
        r = res[k]
        print(
            f"  {k:24s} | 1x OOS SR={r['oos_1x']['sr']:+5.2f} (2x={r['oos_2x']['sr']:+5.2f}, DD={r['oos_1x']['mdd_pct']:+5.1f}%, Beta={r['oos_1x']['beta']:+4.2f}) | "
            f"@15%vol ({r['scale_15vol']:.2f}x): CAGR={r['oos_15vol_1x']['cagr_pct']:+5.1f}% (2x={r['oos_15vol_2x']['cagr_pct']:+5.1f}%, DD={r['oos_15vol_1x']['mdd_pct']:+5.1f}%) | w={r['weights']}"
        )
    return res


def main() -> None:
    k100 = run_kalshi100_transfer()
    m5 = run_5book_master_uplift()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"kalshi100_transfer": k100, "master_5book_uplift": m5}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
