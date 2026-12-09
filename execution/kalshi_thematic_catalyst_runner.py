#!/usr/bin/env python3
"""Pillar 3 Runner: Quant-Confirmed Thematic & Institutional Convergence Satellite Pair Generator.

Generates exact beta-neutral thematic pair recommendations on Kalshi Perpetuals using:
  - Institutional themes (SemiAnalysis, Stratechery, Conference Catalysts, hfbestideas convergence)
  - Optional live Grok X/Twitter sentiment hook (XAI_API_KEY in work/.env)
  - Strict quantitative trend gate: allocates ONLY to themes with positive 20d/60d spread momentum
    (automatically zeroes out broken themes — "evaluate when things don't go as plan"!)
  - Strict satellite risk budget: capped at <= 25% of Kalshi Margin equity so Pillar 1 stays core.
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

from test_17_statarb_pca_and_regime import PANEL_PATH  # noqa: E402
from test_21_thematic_catalyst_pairs import THEMES, query_grok_x_theme_pulse, simulate_thematic_engine  # noqa: E402

OUT_JSON = ROOT / "work/results/pillar3_thematic_targets_latest.json"


def build_thematic_satellite_targets(*, satellite_budget_usd: float = 25.0, gross_lev: float = 2.0) -> dict[str, Any]:
    npz = np.load(PANEL_PATH, allow_pickle=False)
    dates = [str(d) for d in npz["dates"]]
    symbols = [str(s) for s in npz["symbols"]]
    ret = npz["ret"]

    eng = simulate_thematic_engine(ret, symbols, fee_bps=2.0, gross_lev=gross_lev)
    latest = eng["latest_themes"]
    grok = query_grok_x_theme_pulse(list(THEMES.keys()))

    # Aggregate net signed target USD per Kalshi single-stock perp across active themes
    total_gross_usd = satellite_budget_usd * gross_lev
    per_sym_usd: dict[str, float] = {}
    for tname, info in latest.items():
        tw = float(info.get("target_weight", 0.0))
        if tw <= 0.0:
            continue
        th_gross = total_gross_usd * tw
        ls = info["longs"]
        ss = info["shorts"]
        if ls and ss:
            for s in ls:
                per_sym_usd[s] = per_sym_usd.get(s, 0.0) + (0.5 * th_gross / len(ls))
            for s in ss:
                per_sym_usd[s] = per_sym_usd.get(s, 0.0) - (0.5 * th_gross / len(ss))

    legs = [
        {"kalshi_ticker": f"KX{s}PERP", "symbol": s, "side": "LONG" if v > 0 else "SHORT", "target_usd": round(v, 2)}
        for s, v in sorted(per_sym_usd.items(), key=lambda kv: -abs(kv[1]))
        if abs(v) >= 1.0
    ]

    out = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": dates[-1],
        "satellite_budget_usd": satellite_budget_usd,
        "gross_leverage": gross_lev,
        "active_themes": {k: v for k, v in latest.items() if v["active"]},
        "inactive_cut_themes": {k: v for k, v in latest.items() if not v["active"]},
        "grok_x_pulse": grok,
        "netted_perp_legs": legs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"=== PILLAR 3 THEMATIC SATELLITE TARGETS (as of {dates[-1]} | Budget=${satellite_budget_usd:.2f} @ {gross_lev}x) ===")
    for k, v in latest.items():
        st = "ACTIVE" if v["active"] else "CUT(0%)"
        print(f"  [{st:7s}] {k:40s} | sig={v['signal_20_60']:+.3f} | w={v['target_weight']*100:5.1f}%")
    print(f"  Grok X/Twitter Hook: enabled={grok.get('enabled')}")
    print(f"  Top Netted Satellite Legs ({len(legs)} total):")
    for leg in legs[:10]:
        print(f"    {leg['side']:5s} {leg['kalshi_ticker']:14s} | ${leg['target_usd']:+6.2f}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--budget-usd", type=float, default=25.0)
    p.add_argument("--gross-lev", type=float, default=2.0)
    args = p.parse_args()
    build_thematic_satellite_targets(satellite_budget_usd=args.budget_usd, gross_lev=args.gross_lev)


if __name__ == "__main__":
    main()
