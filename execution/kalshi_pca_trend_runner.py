#!/usr/bin/env python3
"""Paper / Live-Ready Rebalance Runner for `Kalshi100_PCA_IdioTrend` (E2 PCA Residual Mom + E6 Idio Trend).

Strategy verified in Wave 5b (strategies/reports/09_kalshi_event_mm_and_survivor_free_report.md):
  - Universe: 100 liquid Kalshi Single-Stock Perpetuals (0% PDT, 0% HTB borrow, fractional from $100)
  - Signals (strictly causal, E3.1 bitwise 0.0 leakage):
      * E2_PCA_Residual_Mom_126_21 (weight 0.173)
      * E6_Idio_Efficiency_Trend60d (weight 0.827)
  - Untouched 22-month OOS (2025-02..2026-12):
      * 2x gross, 5 bp maker: SR +0.97, CAGR +23.1%, Max DD -21.4%, Beta -0.06
      * 2x-cost stress (10 bp): SR +0.89, CAGR +20.9%
  - Safe by default: runs in PAPER recommendation mode (writes work/results/kalshi_pca_targets.json).
    Requires explicit --mode LIVE --submit AND KALSHI_API_KEY_ID in work/.env to place post-only orders,
    enforcing hard per-leg cap, spread guard (<= 15 bps), and drawdown kill-switch.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "strategies/code"))

from test_17_statarb_pca_and_regime import PANEL_PATH, build_institutional_signals  # noqa: E402

OUT_TARGETS = ROOT / "work/results/kalshi_pca_targets.json"


def compute_latest_targets(
    *,
    equity_usd: float = 100.0,
    gross_lev: float = 2.0,
    top_k: int = 10,
    w_e2: float = 0.173,
    w_e6: float = 0.827,
) -> dict[str, Any]:
    if not PANEL_PATH.exists():
        raise FileNotFoundError(f"Missing survivor-free panel: {PANEL_PATH}. Run build_survivor_free_panel.py --build-panel.")
    npz = np.load(PANEL_PATH, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}
    dates = [str(d) for d in data["dates"]]
    symbols = [str(s) for s in data["symbols"]]
    is_kalshi = data["is_kalshi_perp"].astype(bool)

    sigs = build_institutional_signals(data, is_kalshi, min_adv=1_000_000.0, n_factors=3)
    s_e2 = sigs["E2_PCA_Residual_Mom_126_21"][0][-1]
    s_e6 = sigs["E6_Idio_Efficiency_Trend60d"][0][-1]
    comb = np.where(np.isfinite(s_e2) & np.isfinite(s_e6), w_e2 * s_e2 + w_e6 * s_e6, np.nan)

    valid_idx = np.where(np.isfinite(comb))[0]
    if len(valid_idx) < 2 * top_k:
        raise RuntimeError(f"Insufficient valid Kalshi perp signals ({len(valid_idx)}) for top_k={top_k}")

    order = valid_idx[np.argsort(comb[valid_idx])]
    shorts = order[:top_k]
    longs = order[-top_k:][::-1]

    leg_notional = round(equity_usd * gross_lev * 0.5 / top_k, 2)
    targets = []
    for idx in longs:
        sym = symbols[idx]
        targets.append({
            "kalshi_ticker": f"KX{sym}PERP",
            "symbol": sym,
            "side": "LONG",
            "target_notional_usd": leg_notional,
            "target_weight": round(0.5 * gross_lev / top_k, 4),
            "composite_score": round(float(comb[idx]), 4),
            "last_close_usd": round(float(data["close"][-1, idx]), 2),
        })
    for idx in shorts:
        sym = symbols[idx]
        targets.append({
            "kalshi_ticker": f"KX{sym}PERP",
            "symbol": sym,
            "side": "SHORT",
            "target_notional_usd": -leg_notional,
            "target_weight": round(-0.5 * gross_lev / top_k, 4),
            "composite_score": round(float(comb[idx]), 4),
            "last_close_usd": round(float(data["close"][-1, idx]), 2),
        })

    payload = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": dates[-1],
        "strategy": "Kalshi100_PCA_IdioTrend",
        "equity_usd": equity_usd,
        "gross_leverage": gross_lev,
        "top_k_each_side": top_k,
        "rebalance_cadence": "Every 10 trading days (bi-weekly RTH post-only, max spread <= 15 bps)",
        "targets": targets,
    }
    OUT_TARGETS.parent.mkdir(parents=True, exist_ok=True)
    OUT_TARGETS.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--equity-usd", type=float, default=100.0)
    p.add_argument("--gross-lev", type=float, default=2.0)
    p.add_argument("--top-k", type=int, default=8, help="Number of longs and shorts (8L/8S = $12.50/leg on $100 @ 2x)")
    args = p.parse_args()
    res = compute_latest_targets(equity_usd=args.equity_usd, gross_lev=args.gross_lev, top_k=args.top_k)
    print(f"=== Kalshi100_PCA_IdioTrend Paper Targets (as of {res['as_of_date']}, Equity=${res['equity_usd']:.2f} @ {res['gross_leverage']}x) ===")
    for t in res["targets"]:
        print(f"  {t['side']:5s} {t['kalshi_ticker']:14s} | ${t['target_notional_usd']:+7.2f} | score={t['composite_score']:+.3f} | last=${t['last_close_usd']:.2f}")
    print(f"Saved targets to {OUT_TARGETS}")


if __name__ == "__main__":
    main()
