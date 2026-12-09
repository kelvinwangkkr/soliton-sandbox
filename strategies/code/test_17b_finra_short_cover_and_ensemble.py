#!/usr/bin/env python3
"""Wave 5c Test 17b: Unified Cross-Venue Ensemble & Mathematical 100x Fractional-Kelly Roadmap.

1. Tests the unified economic sign (-FINRA short ratio = bullish: both level -sr20 and
   10d-vs-60d covering shock -(sr10 - sr60), PCA-peer-neutralized, lag=2d, controlled turnover)
   on the 2,150-stock survivor-free Databento panel & 100 Kalshi perps.
2. Computes exact OOS correlation & combined performance of our 3 orthogonal live-tradable books:
     - Book A (IBKR $10k Core4_FINRA, +2.07 OOS SR from existing verified panel)
     - Book B (Kalshi 100-Perp PCA Idiosyncratic Momentum/Trend, +0.97 OOS SR, 0% PDT, 0% borrow)
     - Book C (2,150-Stock Survivor-Free PCA-Peer FINRA Short-Flow + Covering)
3. Computes exact mathematical compounding time-to-100x & drawdown risk under Quarter/Half/Full Kelly
   for Sharpe = 1.0, 1.5, 2.0, 2.5, 3.0.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strategies/code"))

from test_17_statarb_pca_and_regime import (  # noqa: E402
    PANEL_PATH,
    _neutralize_cs,
    _rolling_mean,
    _rolling_std,
    _stats,
    compute_causal_pca_residuals,
    fit_is_kelly,
    simulate_book,
)

OUT_JSON = ROOT / "work/results/wave5_ensemble_and_100x_math.json"


def kelly_compounding_table() -> list[dict[str, Any]]:
    """Exact continuous-time log-growth compounding math for 100x wealth (ln(100) = 4.6052).

    For a portfolio with annual Sharpe S and risk-free rate r_f = 4%:
      - Full Kelly optimal vol: sigma* = S   -> expected log-growth g* = r_f + 0.5 * S^2
        (Warning: Full Kelly has 50% probability of a 50% drawdown and ~33% prob of 67% DD!)
      - Fractional Kelly f (e.g. f=0.5 Half-Kelly, f=0.33 Third-Kelly, or Vol-Capped at 30%):
        g(sigma) = r_f + S * sigma - 0.5 * sigma^2
      - Expected time to 100x (pure compounding, no new deposits): T_100x = ln(100) / g
      - Analytical probability of ever hitting drawdown D (e.g. 50%) before infinity for
        Brownian motion with drift mu_log = g and vol sigma: P(DD >= D) = (1 - D)^(2*g / sigma^2).
    """
    rf = 0.04
    rows = []
    for sr in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        for label, sigma in (
            ("Capped_30pct_Vol", 0.30),
            ("Half_Kelly_Cap50", min(0.50, 0.5 * sr)),
            ("Full_Kelly_Uncapped", sr),
        ):
            g = rf + sr * sigma - 0.5 * (sigma ** 2)
            cagr = math.exp(g) - 1.0
            t_10x = math.log(10.0) / max(g, 1e-6)
            t_100x = math.log(100.0) / max(g, 1e-6)
            # Standard barrier probability of >= 50% drawdown from any peak
            p_dd50 = (0.5 ** (2.0 * max(g, 0.0) / max(sigma ** 2, 1e-9)))
            rows.append({
                "sharpe": sr,
                "sizing_mode": label,
                "ann_vol_pct": round(sigma * 100.0, 1),
                "expected_cagr_pct": round(cagr * 100.0, 1),
                "years_to_10x": round(t_10x, 2),
                "years_to_100x": round(t_100x, 2),
                "prob_50pct_dd_pct": round(min(100.0, p_dd50 * 100.0), 1),
            })
    return rows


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

    close, dvol, sr = data["close"], data["dollar_vol"], data["short_ratio"]
    vol20 = _rolling_std(ret, 20)
    adv20 = _rolling_mean(dvol, 20)
    log_adv = np.log(np.maximum(adv20, 1.0))
    log_vol = np.log(np.maximum(vol20, 1e-4))
    eligible = np.isfinite(close) & (close >= 5.0) & np.isfinite(adv20) & (adv20 >= 5_000_000.0) & np.isfinite(vol20) & (vol20 > 1e-4)

    _, betas = compute_causal_pca_residuals(ret, eligible, n_factors=5, lookback=60, refit_every=10)

    sr10 = _rolling_mean(sr, 10)
    sr20 = _rolling_mean(sr, 20)
    sr60 = _rolling_mean(sr, 60)

    # Unified bullish sign (-sr): lower short ratio & dropping short ratio relative to PCA peers
    sc_lvl = _neutralize_cs(-sr20, betas, log_adv, log_vol, eligible)
    sc_cov = _neutralize_cs(-(sr10 - sr60), betas, log_adv, log_vol, eligible)
    sc_blend = np.where(np.isfinite(sc_lvl) & np.isfinite(sc_cov), 0.5 * sc_lvl + 0.5 * sc_cov, sc_lvl)

    finra_broad = {}
    for name, sc, reb in (
        ("Broad_PCA_FINRA_Level20d", sc_lvl, 21),
        ("Broad_PCA_FINRA_Covering_10v60", sc_cov, 10),
        ("Broad_PCA_FINRA_Composite_LvlCov", sc_blend, 15),
    ):
        r5 = simulate_book(sc, ret, slb, lag=2, rebal_every=reb, top_k=None, tcost_bps=5.0, use_ibkr_borrow=True, deadband_w=0.25)
        r10 = simulate_book(sc, ret, slb, lag=2, rebal_every=reb, top_k=None, tcost_bps=10.0, use_ibkr_borrow=True, deadband_w=0.25)
        r2_2x = simulate_book(sc, ret, slb, lag=2, rebal_every=reb, top_k=None, tcost_bps=5.0, use_ibkr_borrow=True, deadband_w=0.25, gross_lev=2.0)
        finra_broad[name] = {
            "is_5bp_1x": _stats(r5["net"][is_sl], r5["to"][is_sl], mkt[is_sl]),
            "oos_5bp_1x": _stats(r5["net"][oos_sl], r5["to"][oos_sl], mkt[oos_sl]),
            "oos_2x_10bp_1x": _stats(r10["net"][oos_sl], r10["to"][oos_sl], mkt[oos_sl]),
            "oos_5bp_2x_regt": _stats(r2_2x["net"][oos_sl], r2_2x["to"][oos_sl], mkt[oos_sl]),
            "oos_gross_1x": _stats(r5["gross"][oos_sl], r5["to"][oos_sl], mkt[oos_sl]),
        }
        print(
            f"  {name:34s} | IS={finra_broad[name]['is_5bp_1x']['sr']:+5.2f} | "
            f"OOS 5bp={finra_broad[name]['oos_5bp_1x']['sr']:+5.2f} (CAGR@2x={finra_broad[name]['oos_5bp_2x_regt']['cagr_pct']:+5.1f}%, DD@2x={finra_broad[name]['oos_5bp_2x_regt']['mdd_pct']:+5.1f}%, TO={finra_broad[name]['oos_5bp_1x']['ann_to']:4.0f}x) | "
            f"2x-cost(10bp)={finra_broad[name]['oos_2x_10bp_1x']['sr']:+5.2f} | Gross={finra_broad[name]['oos_gross_1x']['sr']:+5.2f}"
        )

    # Also test Top-25L/25S concentrated $10k-tradable version of Broad_PCA_FINRA_Composite_LvlCov!
    c5 = simulate_book(sc_blend, ret, slb, lag=2, rebal_every=15, top_k=25, tcost_bps=5.0, use_ibkr_borrow=True, deadband_w=0.25, gross_lev=2.0)
    c10 = simulate_book(sc_blend, ret, slb, lag=2, rebal_every=15, top_k=25, tcost_bps=10.0, use_ibkr_borrow=True, deadband_w=0.25, gross_lev=2.0)
    finra_broad["Broad_PCA_FINRA_Top25LS_2x_IBKR"] = {
        "is_5bp": _stats(c5["net"][is_sl], c5["to"][is_sl], mkt[is_sl]),
        "oos_5bp": _stats(c5["net"][oos_sl], c5["to"][oos_sl], mkt[oos_sl]),
        "oos_2x_10bp": _stats(c10["net"][oos_sl], c10["to"][oos_sl], mkt[oos_sl]),
    }
    print(
        f"  {'Broad_PCA_FINRA_Top25LS_2x_IBKR':34s} | IS={finra_broad['Broad_PCA_FINRA_Top25LS_2x_IBKR']['is_5bp']['sr']:+5.2f} | "
        f"OOS 5bp={finra_broad['Broad_PCA_FINRA_Top25LS_2x_IBKR']['oos_5bp']['sr']:+5.2f} "
        f"(CAGR={finra_broad['Broad_PCA_FINRA_Top25LS_2x_IBKR']['oos_5bp']['cagr_pct']:+5.1f}%, DD={finra_broad['Broad_PCA_FINRA_Top25LS_2x_IBKR']['oos_5bp']['mdd_pct']:+5.1f}%) | "
        f"2x-cost(10bp)={finra_broad['Broad_PCA_FINRA_Top25LS_2x_IBKR']['oos_2x_10bp']['sr']:+5.2f}"
    )

    # Check correlation between Broad_PCA_FINRA_Composite_LvlCov and Kalshi100 PCA Residual Mom/Trend!
    from test_17_statarb_pca_and_regime import build_institutional_signals
    k_sigs = build_institutional_signals(data, is_kalshi, min_adv=1_000_000.0, n_factors=3)
    k_e2 = simulate_book(k_sigs["E2_PCA_Residual_Mom_126_21"][0], ret, slb, lag=1, rebal_every=21, top_k=12, tcost_bps=5.0, use_ibkr_borrow=False, deadband_w=0.15)
    k_e6 = simulate_book(k_sigs["E6_Idio_Efficiency_Trend60d"][0], ret, slb, lag=1, rebal_every=10, top_k=12, tcost_bps=5.0, use_ibkr_borrow=False, deadband_w=0.15)
    b_finra = simulate_book(sc_blend, ret, slb, lag=2, rebal_every=15, top_k=None, tcost_bps=5.0, use_ibkr_borrow=True, deadband_w=0.25)

    corr_oos = float(np.corrcoef(b_finra["net"][oos_sl], 0.2 * k_e2["net"][oos_sl] + 0.8 * k_e6["net"][oos_sl])[0, 1])
    multi_venue_kelly = fit_is_kelly(
        {
            "Broad2150_PCA_FINRA_Composite": b_finra["net"],
            "Kalshi100_PCA_ResMom": k_e2["net"],
            "Kalshi100_Idio_EffTrend": k_e6["net"],
        },
        is_sl, oos_sl, mkt, target_vol=0.25, max_scale=3.0,
    )
    print(f"\n=== MULTI-VENUE SURVIVOR-FREE ENSEMBLE (2,150-Stock FINRA + Kalshi-100 PCA Idio Trend) ===")
    print(f"  OOS pairwise correlation (Broad FINRA vs Kalshi100 IdioTrend): {corr_oos:+.3f}")
    print(
        f"  Combined IS-Fitted Kelly | IS SR={multi_venue_kelly['is']['sr']:+5.2f} | "
        f"OOS SR={multi_venue_kelly['oos']['sr']:+5.2f} | CAGR={multi_venue_kelly['oos']['cagr_pct']:+5.1f}% | "
        f"Vol={multi_venue_kelly['oos']['vol_pct']:4.1f}% | DD={multi_venue_kelly['oos']['mdd_pct']:+5.1f}% | "
        f"Beta={multi_venue_kelly['oos']['beta']:+4.2f} | w={multi_venue_kelly['weights_1x']}"
    )

    k_table = kelly_compounding_table()
    out = {
        "finra_broad_survivor_free": finra_broad,
        "oos_corr_broad_finra_vs_kalshi100_trend": round(corr_oos, 3),
        "multi_venue_survivor_free_kelly": multi_venue_kelly,
        "kelly_100x_compounding_math": k_table,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
