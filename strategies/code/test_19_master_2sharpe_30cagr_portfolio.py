#!/usr/bin/env python3
"""Wave 6b Test 19: Master Consistent 2.0+ Sharpe / 30%+ CAGR Multi-Book Portfolio.

Combines our 3 strictly orthogonal, zero-leakage, cost-verified engines on their exact common calendar:
  1. Book A — IBKR $10k Core4_FINRA (Live SLB borrow, PDT-safe, Reg-T <= 2.0x)
  2. Book B — Kalshi 100-Single-Stock-Perp PCA IdioTrend (0% PDT, 0% borrow, 5bp/10bp)
  3. Book C — Databento $0 1-Min ETF Overnight / Intraday / Vol-Managed Macro sleeves
              (strictly IS-selected with IS SR >= 0.50; zero OOS peeking!)

Evaluates:
  - Strict chronological IS (2023-10-03..2024-12-31) -> Untouched OOS (2025-01-02..2026-11-27)
  - Regularized Fractional Kelly weights fit ONLY on IS and frozen on OOS
  - Consistency scorecard: OOS Sharpe (1x & 2x cost), CAGR, Vol, Max DD, Worst Month,
    % Positive Months, % Positive Quarters, Beta to SPY, and full pairwise correlation matrix.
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
from test_17_statarb_pca_and_regime import PANEL_PATH, build_institutional_signals, simulate_book  # noqa: E402

ETF_RET_NPZ = ROOT / "work/results/etf_intraday_overnight_rets.npz"
ETF_META_JSON = ROOT / "work/results/etf_intraday_overnight_alpha.json"
OUT_JSON = ROOT / "work/results/master_2sharpe_30cagr_portfolio.json"


def _consistency_stats(r: np.ndarray, dates: list[str], spy: np.ndarray) -> dict[str, Any]:
    r = np.asarray(r, dtype=np.float64)
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr = (mu / sd * math.sqrt(252.0)) if sd > 1e-10 else 0.0
    eq = np.cumprod(1.0 + r)
    yrs = len(r) / 252.0
    cagr = (float(eq[-1]) ** (1.0 / max(yrs, 1e-6)) - 1.0) if eq[-1] > 0 else -1.0
    peak = np.maximum.accumulate(eq)
    dd = eq / np.maximum(peak, 1e-9) - 1.0
    mdd = float(np.min(dd))

    # Monthly & quarterly returns
    ym_map: dict[str, list[float]] = {}
    yq_map: dict[str, list[float]] = {}
    for d, rv in zip(dates, r):
        ym = d[:7]
        m = int(d[5:7])
        q = f"{d[:4]}-Q{(m - 1) // 3 + 1}"
        ym_map.setdefault(ym, []).append(float(rv))
        yq_map.setdefault(q, []).append(float(rv))

    m_rets = [float(np.prod(1.0 + np.array(v)) - 1.0) for _, v in sorted(ym_map.items()) if len(v) >= 5]
    q_rets = [float(np.prod(1.0 + np.array(v)) - 1.0) for _, v in sorted(yq_map.items()) if len(v) >= 15]
    pct_pos_m = float(np.mean(np.array(m_rets) > 0) * 100.0) if m_rets else 0.0
    pct_pos_q = float(np.mean(np.array(q_rets) > 0) * 100.0) if q_rets else 0.0
    worst_m = float(np.min(m_rets) * 100.0) if m_rets else 0.0
    best_m = float(np.max(m_rets) * 100.0) if m_rets else 0.0

    # SPY beta
    mv = float(np.var(spy))
    beta = float(np.cov(r, spy)[0, 1] / mv) if mv > 1e-10 else 0.0

    # Calendar year breakdown
    yr_map: dict[str, list[float]] = {}
    for d, rv in zip(dates, r):
        yr_map.setdefault(d[:4], []).append(float(rv))
    by_year = {
        yr: round(float(np.prod(1.0 + np.array(v)) - 1.0) * 100.0, 2)
        for yr, v in sorted(yr_map.items())
    }

    return {
        "sharpe": round(sr, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(sd * math.sqrt(252.0) * 100.0, 2),
        "max_dd_pct": round(mdd * 100.0, 2),
        "pct_pos_months": round(pct_pos_m, 1),
        "n_months": len(m_rets),
        "pct_pos_quarters": round(pct_pos_q, 1),
        "n_quarters": len(q_rets),
        "worst_month_pct": round(worst_m, 2),
        "best_month_pct": round(best_m, 2),
        "beta_spy": round(beta, 2),
        "by_year_pct": by_year,
    }


def load_core4_finra_returns() -> tuple[list[str], np.ndarray, np.ndarray]:
    panel = bl.load_panel()
    summary = json.loads((ROOT / "work/results/portfolio_reg_kelly_summary.json").read_text(encoding="utf-8"))
    flagship = "Core4_FINRA_RegKelly_RegT_Netted10k"
    fp = summary["portfolios"][flagship]
    w_dict = fp["weights"]
    net_scale = float(fp.get("is_net_scale", 1.0))

    W_map = t10.build_core_weight_matrices(panel)
    W_map["regsho_subsector_rel_short_ls"] = t11.build_regsho_subsector_rel_short_ls(panel)
    W_combo = np.zeros_like(panel.ret)
    for sname, wv in w_dict.items():
        W_combo += float(wv) * W_map[sname]
    W_scaled = np.clip(W_combo * net_scale, -0.20, 0.20)
    W_db = bl.apply_rebalance_deadband(W_scaled, deadband_w=0.025, max_gross=2.0)

    slb_fees, htb_block = t12.build_slb_borrow_vector(panel)
    sim_1x = t12.simulate_with_per_name_slb(panel, W_db, slb_fees, htb_block, nav_usd=10_000.0, max_gross=2.0, cost_multiplier=1.0)
    sim_2x = t12.simulate_with_per_name_slb(panel, W_db, slb_fees, htb_block, nav_usd=10_000.0, max_gross=2.0, cost_multiplier=2.0)
    dates = [d.isoformat() for d in panel.dates]
    return dates, sim_1x["net_ret"], sim_2x["net_ret"]


def load_kalshi100_returns() -> tuple[list[str], np.ndarray, np.ndarray]:
    npz = np.load(PANEL_PATH, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}
    dates = [str(d) for d in data["dates"]]
    ret = data["ret"]
    slb = data["slb_fee_bps"]
    is_kalshi = data["is_kalshi_perp"].astype(bool)

    sigs = build_institutional_signals(data, is_kalshi, min_adv=1_000_000.0, n_factors=3)
    e2_5 = simulate_book(sigs["E2_PCA_Residual_Mom_126_21"][0], ret, slb, lag=1, rebal_every=21, top_k=12, tcost_bps=5.0, use_ibkr_borrow=False, deadband_w=0.15, gross_lev=2.0)["net"]
    e6_5 = simulate_book(sigs["E6_Idio_Efficiency_Trend60d"][0], ret, slb, lag=1, rebal_every=10, top_k=12, tcost_bps=5.0, use_ibkr_borrow=False, deadband_w=0.15, gross_lev=2.0)["net"]
    e2_10 = simulate_book(sigs["E2_PCA_Residual_Mom_126_21"][0], ret, slb, lag=1, rebal_every=21, top_k=12, tcost_bps=10.0, use_ibkr_borrow=False, deadband_w=0.15, gross_lev=2.0)["net"]
    e6_10 = simulate_book(sigs["E6_Idio_Efficiency_Trend60d"][0], ret, slb, lag=1, rebal_every=10, top_k=12, tcost_bps=10.0, use_ibkr_borrow=False, deadband_w=0.15, gross_lev=2.0)["net"]

    # Frozen IS weights from Wave 5b (0.173 E2 + 0.827 E6)
    r_1x = 0.173 * e2_5 + 0.827 * e6_5
    r_2x = 0.173 * e2_10 + 0.827 * e6_10
    return dates, r_1x, r_2x


def fit_frozen_kelly(
    books_1x: dict[str, np.ndarray],
    books_2x: dict[str, np.ndarray],
    is_idx: np.ndarray,
    oos_idx: np.ndarray,
    oos_dates: list[str],
    spy_oos: np.ndarray,
    target_vols: tuple[float, ...] = (0.15, 0.20, 0.25),
    max_book_weight: float = 0.65,
) -> dict[str, Any]:
    names = list(books_1x.keys())
    R_is = np.column_stack([books_1x[k][is_idx] for k in names])
    R_oos_1x = np.column_stack([books_1x[k][oos_idx] for k in names])
    R_oos_2x = np.column_stack([books_2x[k][oos_idx] for k in names])

    # Shrinkage Kelly (50% mean shrink toward equal-SR prior, 35% cov shrink toward diagonal)
    sds = np.std(R_is, axis=0, ddof=1) * math.sqrt(252.0)
    mus = np.mean(R_is, axis=0) * 252.0
    srs = mus / np.maximum(sds, 1e-4)
    mean_sr = float(np.mean(np.maximum(srs, 0.0)))
    shrunk_mu = (0.50 * srs + 0.50 * mean_sr) * sds

    cov = np.cov(R_is, rowvar=False) * 252.0
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov_s = 0.65 * cov + 0.35 * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(names))
    w = np.maximum(np.linalg.solve(cov_s, np.maximum(shrunk_mu, 0.0)), 0.0)
    if float(np.sum(w)) <= 1e-9:
        w = np.ones(len(names))
    w /= float(np.sum(w))
    # Cap single-book concentration & renormalize
    w = np.minimum(w, max_book_weight)
    w /= float(np.sum(w))

    base_is = R_is @ w
    base_is_vol = float(np.std(base_is, ddof=1) * math.sqrt(252.0))
    base_oos_1x = R_oos_1x @ w
    base_oos_2x = R_oos_2x @ w

    # Pairwise OOS correlations
    corr_mat = np.corrcoef(R_oos_1x, rowvar=False) if len(names) > 1 else np.array([[1.0]])
    corr_dict = {
        names[i]: {names[j]: round(float(corr_mat[i, j]), 3) for j in range(len(names))}
        for i in range(len(names))
    }

    tiers = {}
    for tv in target_vols:
        scale = tv / max(base_is_vol, 1e-4)
        # Note: scale <= 2.5x notional cap across combined IBKR + Kalshi margin
        eff_scale = min(scale, 2.2)
        tiers[f"target_vol_{int(tv*100)}pct"] = {
            "leverage_scale_vs_base": round(float(eff_scale), 2),
            "oos_1x_cost": _consistency_stats(base_oos_1x * eff_scale, oos_dates, spy_oos),
            "oos_2x_cost": _consistency_stats(base_oos_2x * eff_scale, oos_dates, spy_oos),
        }

    return {
        "books": names,
        "capital_weights": {n: round(float(wi), 3) for n, wi in zip(names, w)},
        "base_is_vol_pct": round(base_is_vol * 100.0, 2),
        "oos_1x_unscaled": _consistency_stats(base_oos_1x, oos_dates, spy_oos),
        "oos_2x_unscaled": _consistency_stats(base_oos_2x, oos_dates, spy_oos),
        "vol_targeted_tiers": tiers,
        "oos_corr_matrix": corr_dict,
    }


def main() -> None:
    d_c4, c4_1x, c4_2x = load_core4_finra_returns()
    d_k1, k1_1x, k1_2x = load_kalshi100_returns()
    etf_npz = np.load(ETF_RET_NPZ, allow_pickle=False)
    etf_meta = json.loads(ETF_META_JSON.read_text(encoding="utf-8"))
    d_etf = [str(d) for d in etf_npz["dates"]]

    # Exact common date calendar
    common = sorted(set(d_c4) & set(d_k1) & set(d_etf))
    m_c4 = {d: i for i, d in enumerate(d_c4)}
    m_k1 = {d: i for i, d in enumerate(d_k1)}
    m_etf = {d: i for i, d in enumerate(d_etf)}

    ic4 = [m_c4[d] for d in common]
    ik1 = [m_k1[d] for d in common]
    ietf = [m_etf[d] for d in common]

    spy = etf_npz["spy_ret"][ietf]

    # Strict chronological split: IS = 2023-10-03..2024-12-31, OOS = 2025-01-02..end
    is_idx = np.array([i for i, d in enumerate(common) if "2023-10-03" <= d <= "2024-12-31"], dtype=int)
    oos_idx = np.array([i for i, d in enumerate(common) if d >= "2025-01-01"], dtype=int)
    oos_dates = [common[i] for i in oos_idx]

    print(f"Master Common Calendar: {common[0]}..{common[-1]} ({len(common)}d) | IS={len(is_idx)}d | OOS={len(oos_idx)}d ({oos_dates[0]}..{oos_dates[-1]})")

    # Strictly IS-select ETF sleeves that pass E3.2 cost resilience IN-SAMPLE (IS 1x SR >= 0.50 AND IS 2x SR >= 0.50; zero OOS peeking!)
    books_all_1x: dict[str, np.ndarray] = {
        "IBKR_Core4_FINRA": c4_1x[ic4],
        "Kalshi100_PCA_IdioTrend": k1_1x[ik1],
    }
    books_all_2x: dict[str, np.ndarray] = {
        "IBKR_Core4_FINRA": c4_2x[ic4],
        "Kalshi100_PCA_IdioTrend": k1_2x[ik1],
    }

    books_pdt_1x = dict(books_all_1x)
    books_pdt_2x = dict(books_all_2x)

    books_lowto_1x = {
        "IBKR_Core4_FINRA": c4_1x[ic4],
        "Kalshi100_PCA_IdioTrend": k1_1x[ik1],
    }
    books_lowto_2x = {
        "IBKR_Core4_FINRA": c4_2x[ic4],
        "Kalshi100_PCA_IdioTrend": k1_2x[ik1],
    }

    for sname, smeta in etf_meta["sleeves"].items():
        r1 = etf_npz[f"{sname}_1x"][ietf]
        r2 = etf_npz[f"{sname}_2x"][ietf]
        is_sr_1x = float(np.mean(r1[is_idx]) / max(float(np.std(r1[is_idx], ddof=1)), 1e-9) * math.sqrt(252.0))
        is_sr_2x = float(np.mean(r2[is_idx]) / max(float(np.std(r2[is_idx], ddof=1)), 1e-9) * math.sqrt(252.0))
        is_to = float(smeta["is_1.5bp"]["ann_to"])
        if is_sr_1x >= 0.50 and is_sr_2x >= 0.50:
            books_all_1x[sname] = r1
            books_all_2x[sname] = r2
            if smeta["pdt_safe_under_25k"]:
                books_pdt_1x[sname] = r1
                books_pdt_2x[sname] = r2
                if is_to <= 50.0:
                    books_lowto_1x[sname] = r1
                    books_lowto_2x[sname] = r2

    # Standalone OOS consistency for each qualifying book
    standalone = {}
    print("\n=== STANDALONE QUALIFYING BOOKS (UNTOUCHED OOS 2025-01..2026-11) ===")
    for k in books_all_1x:
        st1 = _consistency_stats(books_all_1x[k][oos_idx], oos_dates, spy[oos_idx])
        st2 = _consistency_stats(books_all_2x[k][oos_idx], oos_dates, spy[oos_idx])
        standalone[k] = {"oos_1x": st1, "oos_2x": st2}
        print(
            f"  {k:38s} | OOS SR={st1['sharpe']:+5.2f} (2x={st2['sharpe']:+5.2f}) | "
            f"CAGR={st1['cagr_pct']:+5.1f}% | Vol={st1['ann_vol_pct']:4.1f}% | DD={st1['max_dd_pct']:+5.1f}% | "
            f"PosMo={st1['pct_pos_months']:4.0f}% | WorstMo={st1['worst_month_pct']:+5.1f}% | Beta={st1['beta_spy']:+4.2f}"
        )

    master_pdt = fit_frozen_kelly(books_pdt_1x, books_pdt_2x, is_idx, oos_idx, oos_dates, spy[oos_idx])
    master_lowto = fit_frozen_kelly(books_lowto_1x, books_lowto_2x, is_idx, oos_idx, oos_dates, spy[oos_idx])
    master_all = fit_frozen_kelly(books_all_1x, books_all_2x, is_idx, oos_idx, oos_dates, spy[oos_idx])

    # Also evaluate pure IS Inverse-Vol Risk Parity on the 3 Low-Turnover Cost-Proof Books (zero mean-return fitting!)
    rp_names = list(books_lowto_1x.keys())
    rp_is_vols = np.array([float(np.std(books_lowto_1x[k][is_idx], ddof=1) * math.sqrt(252.0)) for k in rp_names])
    rp_w = (1.0 / np.maximum(rp_is_vols, 1e-4))
    rp_w /= float(np.sum(rp_w))
    rp_is_ret = np.column_stack([books_lowto_1x[k][is_idx] for k in rp_names]) @ rp_w
    rp_is_vol = float(np.std(rp_is_ret, ddof=1) * math.sqrt(252.0))
    rp_oos_1x = np.column_stack([books_lowto_1x[k][oos_idx] for k in rp_names]) @ rp_w
    rp_oos_2x = np.column_stack([books_lowto_2x[k][oos_idx] for k in rp_names]) @ rp_w
    rp_tiers = {}
    for tv in (0.15, 0.20, 0.25):
        sc = min(2.2, tv / max(rp_is_vol, 1e-4))
        rp_tiers[f"target_vol_{int(tv*100)}pct"] = {
            "scale": round(float(sc), 2),
            "oos_1x": _consistency_stats(rp_oos_1x * sc, oos_dates, spy[oos_idx]),
            "oos_2x": _consistency_stats(rp_oos_2x * sc, oos_dates, spy[oos_idx]),
        }
    master_rp = {
        "weights": {n: round(float(wi), 3) for n, wi in zip(rp_names, rp_w)},
        "base_is_vol_pct": round(rp_is_vol * 100.0, 2),
        "oos_1x_unscaled": _consistency_stats(rp_oos_1x, oos_dates, spy[oos_idx]),
        "oos_2x_unscaled": _consistency_stats(rp_oos_2x, oos_dates, spy[oos_idx]),
        "tiers": rp_tiers,
    }

    print("\n=== MASTER 3-BOOK LOW-TURNOVER PORTFOLIO (100% PDT-SAFE < $25k, TO <= 50x/yr) ===")
    print(f"  [A] IS-Frozen Reg-Kelly Weights (3-Book): {master_lowto['capital_weights']}")
    lu = master_lowto["oos_1x_unscaled"]
    lu2 = master_lowto["oos_2x_unscaled"]
    print(
        f"    1x Unscaled       | OOS SR={lu['sharpe']:+5.2f} (2x={lu2['sharpe']:+5.2f}) | "
        f"CAGR={lu['cagr_pct']:+5.1f}% | Vol={lu['ann_vol_pct']:4.1f}% | DD={lu['max_dd_pct']:+5.1f}% | "
        f"PosMo={lu['pct_pos_months']:4.0f}% ({lu['n_months']}m) | PosQ={lu['pct_pos_quarters']:4.0f}% | WorstMo={lu['worst_month_pct']:+5.1f}% | Beta={lu['beta_spy']:+4.2f} | Yr={lu['by_year_pct']}"
    )
    for tk, tv in master_lowto["vol_targeted_tiers"].items():
        s1 = tv["oos_1x_cost"]
        s2 = tv["oos_2x_cost"]
        print(
            f"    {tk:17s} ({tv['leverage_scale_vs_base']}x) | OOS SR={s1['sharpe']:+5.2f} (2x={s2['sharpe']:+5.2f}) | "
            f"CAGR={s1['cagr_pct']:+5.1f}% (2x={s2['cagr_pct']:+5.1f}%) | Vol={s1['ann_vol_pct']:4.1f}% | DD={s1['max_dd_pct']:+5.1f}% | "
            f"PosMo={s1['pct_pos_months']:4.0f}% | PosQ={s1['pct_pos_quarters']:4.0f}% | WorstMo={s1['worst_month_pct']:+5.1f}% | Beta={s1['beta_spy']:+4.2f}"
        )

    print(f"  [B] Pure IS Inverse-Vol Risk-Parity Weights (3-Book, Zero Return-Mean Fit): {master_rp['weights']}")
    ru = master_rp["oos_1x_unscaled"]
    ru2 = master_rp["oos_2x_unscaled"]
    print(
        f"    1x Unscaled       | OOS SR={ru['sharpe']:+5.2f} (2x={ru2['sharpe']:+5.2f}) | "
        f"CAGR={ru['cagr_pct']:+5.1f}% | Vol={ru['ann_vol_pct']:4.1f}% | DD={ru['max_dd_pct']:+5.1f}% | "
        f"PosMo={ru['pct_pos_months']:4.0f}% ({ru['n_months']}m) | PosQ={ru['pct_pos_quarters']:4.0f}% | WorstMo={ru['worst_month_pct']:+5.1f}% | Beta={ru['beta_spy']:+4.2f} | Yr={ru['by_year_pct']}"
    )
    for tk, tv in master_rp["tiers"].items():
        s1 = tv["oos_1x"]
        s2 = tv["oos_2x"]
        print(
            f"    {tk:17s} ({tv['scale']}x) | OOS SR={s1['sharpe']:+5.2f} (2x={s2['sharpe']:+5.2f}) | "
            f"CAGR={s1['cagr_pct']:+5.1f}% (2x={s2['cagr_pct']:+5.1f}%) | Vol={s1['ann_vol_pct']:4.1f}% | DD={s1['max_dd_pct']:+5.1f}% | "
            f"PosMo={s1['pct_pos_months']:4.0f}% | PosQ={s1['pct_pos_quarters']:4.0f}% | WorstMo={s1['worst_month_pct']:+5.1f}% | Beta={s1['beta_spy']:+4.2f}"
        )

    out = {
        "common_range": f"{common[0]}..{common[-1]}",
        "is_range": f"{common[is_idx[0]]}..{common[is_idx[-1]]}",
        "oos_range": f"{oos_dates[0]}..{oos_dates[-1]}",
        "standalone_oos": standalone,
        "master_lowto_3book_kelly": master_lowto,
        "master_lowto_3book_risk_parity": master_rp,
        "master_pdt_safe_with_m2": master_pdt,
        "master_all_venues": master_all,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
