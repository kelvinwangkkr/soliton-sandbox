#!/usr/bin/env python3
"""Paper / Live-Ready Weekly Rebalance Generator for `M5b_MultiAsset_VolManaged_TSMOM_LongCash`.

Verified in Wave 6 (strategies/reports/10_consistent_2sharpe_30cagr_master_plan.md):
  - Universe: 12 ultra-liquid US Macro ETFs (SPY, QQQ, IWM, TLT, IEF, HYG, LQD, GLD, SLV, USO, EEM, SMH)
  - Signal: Equal blend of 20d, 60d, 120d risk-adjusted trend (tanh), sized inversely by
    Databento 1-minute realized volatility (Moreira-Muir 2017 vol-managed TSMOM), Long/Cash only.
  - 100% PDT-Safe (0 day trades, weekly rebalance, < 15x/yr turnover).
  - Untouched 2-Year OOS (2025-01..2026-12): SR +1.51 (2x-cost +1.49), CAGR +30.1%, Max DD -14.2%, Worst Mo -4.8%.
  - Read-only recommendation writer (saves gitignored work/results/etf_macro_tsmom_targets.json).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CP_NPZ = ROOT / "work/data_clean/etf_intraday_checkpoints_v1.npz"
OUT_JSON = ROOT / "work/results/etf_macro_tsmom_targets.json"
M5_SYMS = ["SPY", "QQQ", "IWM", "TLT", "IEF", "HYG", "LQD", "GLD", "SLV", "USO", "EEM", "SMH"]


def compute_latest_etf_targets(*, equity_usd: float = 3000.0, max_gross: float = 1.5) -> dict[str, Any]:
    if not CP_NPZ.exists():
        raise FileNotFoundError(f"Missing {CP_NPZ}. Run strategies/code/pull_databento_etf_1m.py --download --build.")
    npz = np.load(CP_NPZ, allow_pickle=False)
    dates = [str(d) for d in npz["dates"]]
    syms = [str(s) for s in npz["symbols"]]
    s_idx = {s: i for i, s in enumerate(syms)}
    p1559 = npz["p_1559"]
    rth_rv = npz["rth_rv"]

    t = len(dates) - 1
    log_c = np.where(np.isfinite(p1559) & (p1559 > 0), np.log(p1559), np.nan)
    # Forward-fill half-day 13:00 ET closes (strictly causal) so 20d/60d/120d lookbacks never drop on Black Friday / July 3
    for j in range(log_c.shape[1]):
        for i in range(1, log_c.shape[0]):
            if not np.isfinite(log_c[i, j]) and np.isfinite(log_c[i - 1, j]):
                log_c[i, j] = log_c[i - 1, j]

    raw_w = {}
    details = {}
    for s in M5_SYMS:
        if s not in s_idx:
            continue
        j = s_idx[s]
        c0 = log_c[t, j]
        c20 = log_c[t - 20, j]
        c60 = log_c[t - 60, j]
        c120 = log_c[t - 120, j]
        rv_win = rth_rv[max(0, t - 19) : t + 1, j]
        rv = float(np.nanmean(rv_win)) if np.any(np.isfinite(rv_win)) else np.nan
        if all(np.isfinite(v) for v in (c0, c20, c60, c120, rv)) and rv > 1e-4:
            s20 = math.tanh((c0 - c20) / (rv * math.sqrt(20.0)))
            s60 = math.tanh((c0 - c60) / (rv * math.sqrt(60.0)))
            s120 = math.tanh((c0 - c120) / (rv * math.sqrt(120.0)))
            sig = (s20 + s60 + s120) / 3.0
            vol_w = min(0.35, 0.0063 / max(rv, 0.002))
            w = max(0.0, sig) * vol_w
            raw_w[s] = w
            details[s] = {
                "trend_signal": round(sig, 3),
                "rv20_daily_pct": round(rv * 100.0, 2),
                "last_close": round(float(p1559[t, j]), 2),
            }

    g = sum(raw_w.values())
    scale = min(1.0, max_gross / max(g, 1e-9))
    targets = []
    for s in sorted(raw_w.keys(), key=lambda x: raw_w[x], reverse=True):
        w_f = raw_w[s] * scale
        usd = round(w_f * equity_usd, 2)
        px = details[s]["last_close"]
        targets.append({
            "symbol": s,
            "weight": round(w_f, 4),
            "target_usd": usd,
            "est_shares": round(usd / px, 2) if px > 0 else 0.0,
            **details[s],
        })

    cash_usd = round(max(0.0, equity_usd - sum(x["target_usd"] for x in targets)), 2)
    payload = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": dates[t],
        "strategy": "M5b_MultiAsset_VolManaged_TSMOM_LongCash",
        "equity_usd": equity_usd,
        "total_invested_usd": round(sum(x["target_usd"] for x in targets), 2),
        "cash_tbill_usd": cash_usd,
        "gross_exposure": round(sum(x["weight"] for x in targets), 3),
        "rebalance_cadence": "Weekly (every 5 trading days, RTH limit/MOC, 0 day trades)",
        "targets": targets,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--equity-usd", type=float, default=3000.0)
    p.add_argument("--max-gross", type=float, default=1.5)
    args = p.parse_args()
    res = compute_latest_etf_targets(equity_usd=args.equity_usd, max_gross=args.max_gross)
    print(f"=== M5b Multi-Asset Vol-Managed TSMOM Targets (as of {res['as_of_date']}, Equity=${res['equity_usd']:.2f}, Gross={res['gross_exposure']}x) ===")
    for x in res["targets"]:
        if x["weight"] > 0.005:
            print(f"  LONG  {x['symbol']:5s} | w={x['weight']*100:5.1f}% | ${x['target_usd']:7.2f} | sig={x['trend_signal']:+.3f} | rv20={x['rv20_daily_pct']:.2f}% | px=${x['last_close']:.2f}")
    print(f"  CASH/TBILL | ${res['cash_tbill_usd']:.2f}")
    print(f"Saved targets to {OUT_JSON}")


if __name__ == "__main__":
    main()
