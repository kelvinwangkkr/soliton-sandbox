#!/usr/bin/env python3
"""Wave 6 Test 18: 5 Peer-Reviewed Intraday/Overnight & Vol-Managed Macro ETF Sleeves
Built on $0.00 Databento EQUS.MINI 1-Minute Bars (24 Liquid US ETFs, 2023-03-28..2026-12-07).

Designed specifically to diversify against our daily equity stock-selection book (`Core4_FINRA`, +2.07 OOS SR)
and Kalshi single-stock perp book (`Kalshi100_PCA_IdioTrend`, +0.97 OOS SR) to reach a consistent
2.0-2.5+ OOS Sharpe / 30%+ CAGR portfolio with shallow drawdowns.

Strict Quant Discipline:
  - Chronological split: IS = 2023-05-01..2024-12-31 | Untouched OOS = 2025-01-02..2026-12-07
  - Strictly causal timestamps (signal computed at <= entry checkpoint, executed at entry -> exit).
  - Realistic IBKR ETF costs (1.5 bps 1-way = 3 bps RT, plus 2x stress = 3.0 bps 1-way, 35 bps/yr ETF borrow).
  - Explicit PDT flag on every sleeve (PDT-safe overnight/multi-day vs intraday-only for Kalshi/$25k+).
  - E3.1 bitwise future-perturbation leakage check = 0.0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CP_NPZ = ROOT / "work/data_clean/etf_intraday_checkpoints_v1.npz"
OUT_JSON = ROOT / "work/results/etf_intraday_overnight_alpha.json"
OUT_RET_NPZ = ROOT / "work/results/etf_intraday_overnight_rets.npz"


def _rolling_mean_1d_or_2d(x: np.ndarray, w: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    v = np.where(np.isfinite(x), x, 0.0)
    c = np.isfinite(x).astype(np.float64)
    cv = np.vstack([np.zeros((1, N)), np.cumsum(v, axis=0)])
    cc = np.vstack([np.zeros((1, N)), np.cumsum(c, axis=0)])
    sv = cv[w:] - cv[:-w]
    sc = cc[w:] - cc[:-w]
    out[w - 1 :] = np.where(sc >= max(3, int(0.6 * w)), sv / np.maximum(sc, 1.0), np.nan)
    return out


def _stats(r: np.ndarray, to: np.ndarray | None = None, spy_r: np.ndarray | None = None) -> dict[str, float]:
    r = r[np.isfinite(r)]
    if len(r) < 20:
        return {"sr": 0.0, "cagr_pct": 0.0, "vol_pct": 0.0, "mdd_pct": 0.0, "ann_to": 0.0, "beta_spy": 0.0, "win_pct": 0.0}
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
    if spy_r is not None and len(spy_r) == len(r):
        mv = float(np.var(spy_r))
        if mv > 1e-10:
            beta = float(np.cov(r, spy_r)[0, 1] / mv)
    active = r[np.abs(r) > 1e-9]
    win_pct = float(np.mean(active > 0) * 100.0) if len(active) else 0.0
    return {
        "sr": round(sr, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(sd * math.sqrt(252.0) * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "ann_to": round(ann_to, 1),
        "beta_spy": round(beta, 2),
        "win_pct": round(win_pct, 1),
    }


def _safe_ret(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return a / b - 1 cleanly, clipping impossible split glitches (>25% single-ETF day)."""
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    r = np.where(ok, a / b - 1.0, np.nan)
    return np.where(np.abs(r) > 0.25, np.nan, r)


def run_all_sleeves(data: dict[str, np.ndarray], tcost_bps_1way: float = 1.5) -> dict[str, dict[str, Any]]:
    syms = [str(s) for s in data["symbols"]]
    s_idx = {s: i for i, s in enumerate(syms)}
    p0935 = data["p_0935"]
    p1000 = data["p_1000"]
    p1515 = data["p_1515"]
    p1530 = data["p_1530"]
    p1550 = data["p_1550"]
    p1555 = data["p_1555"]
    p1559 = data["p_1559"]
    rth_rv = data["rth_rv"]
    T, N = p1559.shape
    c_1w = tcost_bps_1way / 10_000.0
    borrow_daily = 0.0035 / 252.0

    # Trailing 20d realized volatility (strictly lagged t-1 so zero lookahead on day t!)
    rv20_raw = _rolling_mean_1d_or_2d(rth_rv, 20)
    rv20_lag = np.vstack([np.full((1, N), np.nan), rv20_raw[:-1]])
    # Daily close-to-close returns (15:59 -> 15:59)
    prev_c = np.vstack([np.full((1, N), np.nan), p1559[:-1]])
    ret_cc = _safe_ret(p1559, prev_c)

    out: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # M1: Gao-Han-Li-Zhou (2018 JFE) Intraday Momentum (10:00 -> 15:30..15:59 ET)
    # Signal: return from prev_close -> 10:00 ET (first 30 min + overnight).
    # Trade: 15:30 ET -> 15:59 ET (last 30 min). Kalshi/Coinbase 0%-PDT or IBKR $25k+.
    # ------------------------------------------------------------------
    m1_syms = [s_idx[s] for s in ("SPY", "QQQ", "IWM", "DIA", "SMH", "TLT", "GLD") if s in s_idx]
    r_m1 = np.zeros(T)
    to_m1 = np.zeros(T)
    r_open_1000 = _safe_ret(p1000, prev_c)
    r_last30 = _safe_ret(p1559, p1530)
    for t in range(25, T):
        pnl, to = 0.0, 0.0
        n_act = 0
        for j in m1_syms:
            sig = r_open_1000[t, j]
            rv = rv20_lag[t, j]
            rl = r_last30[t, j]
            if np.isfinite(sig) and np.isfinite(rv) and rv > 1e-4 and np.isfinite(rl):
                z = sig / rv
                if abs(z) >= 0.40:  # Only act when opening move is meaningful vs noise
                    w = math.copysign(1.0, z) * min(1.5, 0.01 / rv)  # vol-managed weight
                    n_act += 1
                    pnl += w * rl
                    to += 2.0 * abs(w)
        if n_act > 0:
            scale = 1.0 / len(m1_syms)
            r_m1[t] = pnl * scale - (to * scale) * c_1w
            to_m1[t] = to * scale
    out["M1_Gao2018_IntradayMom_1530_1559"] = {"ret": r_m1, "to": to_m1, "pdt_safe_under_25k": False}

    # ------------------------------------------------------------------
    # M2: Overnight Risk-Premium + Pullback Filter (15:55 ET -> Next 09:35 ET)
    # STRICTLY PDT-SAFE (0 day trades on IBKR <$25k!)
    # Holds overnight across SPY/QQQ/IWM/SMH/GLD/TLT, sizing up modestly on intraday dips
    # while cutting exposure when trailing 20d RV spikes (vol-managed Moreira-Muir!).
    # ------------------------------------------------------------------
    m2_syms = [s_idx[s] for s in ("SPY", "QQQ", "IWM", "SMH", "GLD", "TLT") if s in s_idx]
    r_m2 = np.zeros(T)
    to_m2 = np.zeros(T)
    r_intraday_t = _safe_ret(p1555, p0935)
    for t in range(25, T - 1):
        # Signal at 15:55 ET day t -> enter 15:55 day t -> exit 09:35 day t+1 (credited to day t+1!)
        pnl, to = 0.0, 0.0
        w_sum = 0.0
        for j in m2_syms:
            r_itd = r_intraday_t[t, j]
            rv = rv20_lag[t, j]
            p_en = p1555[t, j]
            p_ex = p0935[t + 1, j]
            if np.isfinite(r_itd) and np.isfinite(rv) and rv > 1e-4 and np.isfinite(p_en) and np.isfinite(p_ex) and p_en > 0:
                r_ovn = p_ex / p_en - 1.0
                if abs(r_ovn) > 0.20:
                    continue
                # Vol-managed overnight long (target ~12% ann vol per asset; boost 1.25x after intraday dip, 0.75x after rip)
                base_w = min(0.35, 0.0075 / max(rv, 0.003))
                mult = 1.25 if r_itd < -0.25 * rv else (0.75 if r_itd > 0.75 * rv else 1.0)
                w = base_w * mult
                w_sum += w
                pnl += w * r_ovn
                to += 2.0 * w
        # Cap total overnight gross <= 1.5x (Reg-T safe)
        cap_scale = min(1.0, 1.5 / max(w_sum, 1e-9))
        r_m2[t + 1] = pnl * cap_scale - (to * cap_scale) * c_1w
        to_m2[t + 1] = to * cap_scale
    out["M2_Overnight_VolManaged_Pullback"] = {"ret": r_m2, "to": to_m2, "pdt_safe_under_25k": True}

    # ------------------------------------------------------------------
    # M3: Market-Neutral Sector ETF Intraday-to-Overnight Reversal L/S (PDT-SAFE!)
    # At 15:50 ET, long bottom-3 intraday losers (09:35->15:50) & short top-3 winners
    # across 12 US sector ETFs; close at 09:35 ET next morning (ZERO market beta, ZERO PDT!).
    # ------------------------------------------------------------------
    sec_syms = [s_idx[s] for s in ("XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "SMH", "IGV", "IBB", "KRE") if s in s_idx]
    r_m3 = np.zeros(T)
    to_m3 = np.zeros(T)
    r_itd_1550 = _safe_ret(p1550, p0935)
    for t in range(25, T - 1):
        scores = []
        for j in sec_syms:
            ri = r_itd_1550[t, j]
            rv = rv20_lag[t, j]
            p_en = p1550[t, j]
            p_ex = p0935[t + 1, j]
            if np.isfinite(ri) and np.isfinite(rv) and rv > 1e-4 and np.isfinite(p_en) and np.isfinite(p_ex) and p_en > 0:
                ro = p_ex / p_en - 1.0
                if abs(ro) <= 0.20:
                    scores.append((ri / rv, ro, j))
        if len(scores) >= 8:
            scores.sort(key=lambda x: x[0])
            k = 3
            longs = scores[:k]
            shorts = scores[-k:]
            # 1.0x gross (0.5x long, 0.5x short)
            pnl = sum(0.5 / k * x[1] for x in longs) - sum(0.5 / k * x[1] for x in shorts)
            # Round-trip turnover = 2.0x per overnight cycle
            r_m3[t + 1] = pnl - 2.0 * c_1w - 0.5 * borrow_daily
            to_m3[t + 1] = 2.0
    out["M3_SectorETF_IntradayToOvernight_LS"] = {"ret": r_m3, "to": to_m3, "pdt_safe_under_25k": True}

    # ------------------------------------------------------------------
    # M4: Leveraged-ETF Mechanical Late-Day MOC Rebalance Flow (15:15 -> 15:59 ET)
    # When prev_close -> 15:15 ET move > 0.75 * rv20 on QQQ/SPY/IWM/SMH/TLT,
    # ride 3x-ETF dealer hedge flow from 15:30 -> 15:59 ET (Kalshi/Coinbase 0%-PDT or $25k+).
    # ------------------------------------------------------------------
    m4_syms = [s_idx[s] for s in ("SPY", "QQQ", "IWM", "SMH", "TLT") if s in s_idx]
    r_m4 = np.zeros(T)
    to_m4 = np.zeros(T)
    r_to_1515 = _safe_ret(p1515, prev_c)
    for t in range(25, T):
        pnl, to = 0.0, 0.0
        w_tot = 0.0
        for j in m4_syms:
            sig = r_to_1515[t, j]
            rv = rv20_lag[t, j]
            rl = r_last30[t, j]
            if np.isfinite(sig) and np.isfinite(rv) and rv > 1e-4 and np.isfinite(rl):
                z = sig / rv
                if abs(z) >= 0.75:
                    w = math.copysign(min(0.40, 0.01 / rv), z)
                    w_tot += abs(w)
                    pnl += w * rl
                    to += 2.0 * abs(w)
        if w_tot > 0:
            sc = min(1.0, 1.0 / w_tot)
            r_m4[t] = pnl * sc - (to * sc) * c_1w
            to_m4[t] = to * sc
    out["M4_LeveredETF_LateDay_MOC_Flow"] = {"ret": r_m4, "to": to_m4, "pdt_safe_under_25k": False}

    # ------------------------------------------------------------------
    # M5: Multi-Asset Vol-Managed Time-Series Trend (AQR/Man-AHL Style, PDT-SAFE!)
    # Weekly rebalanced ensemble of 20d, 60d, 120d trend across Equities, Bonds, Credit,
    # Gold, Silver, Oil, EM — inverse-vol weighted using 1-minute realized vol (rth_rv)!
    # Long/Short (or Long-Biased Defensive), near-zero correlation to single-stock alpha!
    # ------------------------------------------------------------------
    m5_syms = [s_idx[s] for s in ("SPY", "QQQ", "IWM", "TLT", "IEF", "HYG", "LQD", "GLD", "SLV", "USO", "EEM", "SMH") if s in s_idx]
    log_c = np.where(np.isfinite(p1559) & (p1559 > 0), np.log(p1559), np.nan)
    # Causal trend signals computed strictly at t-1 -> applied to ret_cc[t]
    r_m5_ls = np.zeros(T)
    to_m5_ls = np.zeros(T)
    r_m5_lo = np.zeros(T)
    to_m5_lo = np.zeros(T)
    w_ls = np.zeros(N)
    w_lo = np.zeros(N)

    for t in range(125, T):
        # Rebalance every 5 trading days (weekly) strictly using data <= t-1
        to_ls, to_lo = 0.0, 0.0
        if (t - 125) % 5 == 0:
            w_new_ls = np.zeros(N)
            w_new_lo = np.zeros(N)
            for j in m5_syms:
                c1 = log_c[t - 1, j]
                c20 = log_c[t - 21, j]
                c60 = log_c[t - 61, j]
                c120 = log_c[t - 121, j]
                rv = rv20_lag[t, j]  # strictly <= t-1
                if all(np.isfinite(v) for v in (c1, c20, c60, c120, rv)) and rv > 1e-4:
                    # Equal-blend of 20d, 60d, 120d risk-adjusted trend (capped tanh)
                    s20 = math.tanh((c1 - c20) / (rv * math.sqrt(20.0)))
                    s60 = math.tanh((c1 - c60) / (rv * math.sqrt(60.0)))
                    s120 = math.tanh((c1 - c120) / (rv * math.sqrt(120.0)))
                    sig = (s20 + s60 + s120) / 3.0
                    # Risk-parity weight targeting ~10% ann vol per asset before portfolio scaling
                    vol_w = min(0.35, 0.0063 / max(rv, 0.002))
                    w_new_ls[j] = sig * vol_w
                    # Long-only / flat variant (goes to cash/T-bills when trend < 0)
                    w_new_lo[j] = max(0.0, sig) * vol_w

            # Normalize gross <= 1.5x (Reg-T safe)
            g_ls = float(np.sum(np.abs(w_new_ls)))
            if g_ls > 1.5:
                w_new_ls *= 1.5 / g_ls
            g_lo = float(np.sum(np.abs(w_new_lo)))
            if g_lo > 1.5:
                w_new_lo *= 1.5 / g_lo

            to_ls = float(np.sum(np.abs(w_new_ls - w_ls)))
            to_lo = float(np.sum(np.abs(w_new_lo - w_lo)))
            w_ls = w_new_ls
            w_lo = w_new_lo

        rt = np.where(np.isfinite(ret_cc[t]), ret_cc[t], 0.0)
        b_ls = float(np.sum(np.maximum(-w_ls, 0.0))) * borrow_daily
        r_m5_ls[t] = float(np.dot(w_ls, rt)) - to_ls * c_1w - b_ls
        to_m5_ls[t] = to_ls
        # Credit 4% T-bill yield on uninvested cash for long-only macro trend
        cash_lo = max(0.0, 1.0 - float(np.sum(w_lo)))
        r_m5_lo[t] = float(np.dot(w_lo, rt)) + cash_lo * (0.04 / 252.0) - to_lo * c_1w
        to_m5_lo[t] = to_lo

    out["M5a_MultiAsset_VolManaged_TSMOM_LS"] = {"ret": r_m5_ls, "to": to_m5_ls, "pdt_safe_under_25k": True}
    out["M5b_MultiAsset_VolManaged_TSMOM_LongCash"] = {"ret": r_m5_lo, "to": to_m5_lo, "pdt_safe_under_25k": True}

    return out


def main() -> None:
    if not CP_NPZ.exists():
        raise FileNotFoundError(f"Missing {CP_NPZ}; run pull_databento_etf_1m.py --download --build first.")
    npz = np.load(CP_NPZ, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}
    dates = [str(d) for d in data["dates"]]
    syms = [str(s) for s in data["symbols"]]
    spy_j = syms.index("SPY")
    p1559 = data["p_1559"]
    spy_r = np.zeros(len(dates))
    spy_r[1:] = np.where(
        np.isfinite(p1559[1:, spy_j]) & np.isfinite(p1559[:-1, spy_j]) & (p1559[:-1, spy_j] > 0),
        p1559[1:, spy_j] / p1559[:-1, spy_j] - 1.0,
        0.0,
    )

    is_start = next((i for i, d in enumerate(dates) if d >= "2023-10-01"), 130)
    oos_start = next((i for i, d in enumerate(dates) if d >= "2025-01-01"), int(len(dates) * 0.50))
    is_sl = slice(is_start, oos_start)
    oos_sl = slice(oos_start, len(dates))

    res_1x = run_all_sleeves(data, tcost_bps_1way=1.5)
    res_2x = run_all_sleeves(data, tcost_bps_1way=3.0)

    # E3.1 Bitwise Future-Perturbation Audit
    pert = {k: v.copy() for k, v in data.items()}
    cut = oos_start + 5
    for k in pert:
        if k not in ("dates", "symbols") and pert[k].ndim == 2:
            pert[k][cut:] = pert[k][cut:] * 1.33 + 0.02
    res_pert = run_all_sleeves(pert, tcost_bps_1way=1.5)
    max_diff = max(float(np.max(np.abs(res_1x[k]["ret"][:oos_start] - res_pert[k]["ret"][:oos_start]))) for k in res_1x)

    summary: dict[str, Any] = {
        "date_range": f"{dates[0]}..{dates[-1]}",
        "is_range": f"{dates[is_start]}..{dates[oos_start-1]}",
        "oos_range": f"{dates[oos_start]}..{dates[-1]}",
        "e31_leakage_max_diff": max_diff,
        "e31_passed": max_diff == 0.0,
        "sleeves": {},
    }

    print(f"=== WAVE 6: 1-MIN DATABENTO ETF INTRADAY / OVERNIGHT / MACRO SLEEVES (IS {dates[is_start]}..{dates[oos_start-1]} -> OOS {dates[oos_start]}..{dates[-1]}) ===")
    ret_save = {"dates": np.array(dates, dtype="U10"), "spy_ret": spy_r}
    for name in res_1x:
        s_is = _stats(res_1x[name]["ret"][is_sl], res_1x[name]["to"][is_sl], spy_r[is_sl])
        s_o1 = _stats(res_1x[name]["ret"][oos_sl], res_1x[name]["to"][oos_sl], spy_r[oos_sl])
        s_o2 = _stats(res_2x[name]["ret"][oos_sl], res_2x[name]["to"][oos_sl], spy_r[oos_sl])
        pdt = res_1x[name]["pdt_safe_under_25k"]
        summary["sleeves"][name] = {"pdt_safe_under_25k": pdt, "is_1.5bp": s_is, "oos_1.5bp": s_o1, "oos_2x_3bp": s_o2}
        ret_save[f"{name}_1x"] = res_1x[name]["ret"]
        ret_save[f"{name}_2x"] = res_2x[name]["ret"]
        tag = "PDT-SAFE" if pdt else "0%-PDT(Kalshi/$25k+)"
        print(
            f"  {name:38s} [{tag:20s}] | IS={s_is['sr']:+5.2f} | "
            f"OOS={s_o1['sr']:+5.2f} (CAGR={s_o1['cagr_pct']:+5.1f}%, Vol={s_o1['vol_pct']:4.1f}%, DD={s_o1['mdd_pct']:+5.1f}%, Beta={s_o1['beta_spy']:+4.2f}) | "
            f"2x={s_o2['sr']:+5.2f}"
        )

    print(f"\n[E3.1] Bitwise Future-Perturbation Audit: max_diff={max_diff} -> PASS={max_diff == 0.0}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_RET_NPZ, **ret_save)


if __name__ == "__main__":
    main()
