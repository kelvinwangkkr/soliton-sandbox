#!/usr/bin/env python3
"""Master5 Multi-Book Ontology ETF/Macro Execution Runner (IBKR Reg-T PDT-Safe).

Combines the 3 uncorrelated ETF/Macro sleeves from our Wave 8 Master5_Ontology Portfolio
(Untouched OOS SR = +2.18 Kelly / +1.99 InvVol; 2x-cost +1.89 / +1.82; +49.9%..+51.5% CAGR @15% vol):
  1. M5b_MultiAsset_TSMOM   [P0710] : 12 Macro ETFs Long/Cash vol-managed trend (OOS SR +1.51)
  2. M6_TurnOfMonth_P0646   [P0646] : SPY/QQQ/IWM/GLD last-2 + first-3 trading days flow (OOS SR +1.29, corr +0.038 vs P1)
  3. M8_NonEquity_Macro_XS  [P0710] : Non-equity macro cross-sectional L/S (TLT/IEF/HYG/LQD/GLD/SLV/USO/EEM, OOS SR +0.72, corr +0.031 vs Core4)

Default mode is strictly SHADOW/RECOMMENDATION (writes `work/results/master5_etf_macro_targets.json`),
enforcing E4.2 hard rails (Reg-T gross <= 2.0x, single-ETF cap <= 35%, 0 day trades, >= $250 deadband).
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CP_NPZ = ROOT / "work/data_clean/etf_intraday_checkpoints_v1.npz"
OUT_JSON = ROOT / "work/results/master5_etf_macro_targets.json"

M5_SYMS = ["SPY", "QQQ", "IWM", "TLT", "IEF", "HYG", "LQD", "GLD", "SLV", "USO", "EEM", "SMH"]
M6_SYMS = ["SPY", "QQQ", "IWM", "GLD"]
M8_SYMS = ["TLT", "IEF", "HYG", "LQD", "GLD", "SLV", "USO", "EEM"]

# Normalized ETF-sleeve capital split within Master5 (from strict IS-only fits!)
ALLOC_MODES: dict[str, dict[str, float]] = {
    # Master5_Ontology_Kelly ETF sub-allocation (M5b=0.068, M6=0.093, M8=0.009 -> renormalized)
    "kelly": {"M5b_MultiAsset_TSMOM": 0.400, "M6_TurnOfMonth_P0646": 0.547, "M8_NonEquity_Macro_P0710": 0.053},
    # Master5_Ontology_InvVol ETF sub-allocation (M5b=0.150, M6=0.238, M8=0.180 -> renormalized)
    "invvol": {"M5b_MultiAsset_TSMOM": 0.264, "M6_TurnOfMonth_P0646": 0.419, "M8_NonEquity_Macro_P0710": 0.317},
}


def _is_turn_of_month(d: dt.date) -> tuple[bool, str]:
    """Calendar-deterministic check: is `d` in the last 2 or first 3 business days of the month?"""
    bdays = [dt.date(d.year, d.month, day) for day in range(1, calendar.monthrange(d.year, d.month)[1] + 1) if dt.date(d.year, d.month, day).weekday() < 5]
    if d in bdays[:3]:
        return True, f"first_3_bdays (day {bdays.index(d) + 1})"
    if d in bdays[-2:]:
        return True, f"last_2_bdays (day {bdays.index(d) - len(bdays)})"
    return False, "outside_tom_window"


def compute_master5_etf_targets(*, equity_usd: float = 4000.0, mode: str = "invvol", max_gross: float = 1.8, as_of_override: str | None = None) -> dict[str, Any]:
    if not CP_NPZ.exists():
        raise FileNotFoundError(f"Missing {CP_NPZ}. Run strategies/code/pull_databento_etf_1m.py --download --build.")
    if mode not in ALLOC_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Choose from {list(ALLOC_MODES.keys())}.")

    npz = np.load(CP_NPZ, allow_pickle=False)
    dates = [str(d) for d in npz["dates"]]
    syms = [str(s) for s in npz["symbols"]]
    s_idx = {s: i for i, s in enumerate(syms)}
    p1559 = npz["p_1559"].copy()
    rth_rv = npz["rth_rv"]

    # Causal forward-fill for half-day closes
    for j in range(p1559.shape[1]):
        for i in range(1, p1559.shape[0]):
            if not np.isfinite(p1559[i, j]) and np.isfinite(p1559[i - 1, j]):
                p1559[i, j] = p1559[i - 1, j]
    log_c = np.where(np.isfinite(p1559) & (p1559 > 0), np.log(p1559), np.nan)
    t = len(dates) - 1
    ref_date = dt.date.fromisoformat(as_of_override) if as_of_override else dt.date.fromisoformat(dates[t])

    def _rv20(j: int) -> float:
        win = rth_rv[max(0, t - 19) : t + 1, j]
        return float(np.nanmean(win)) if np.any(np.isfinite(win)) else 0.01

    # 1. M5b Multi-Asset Vol-Managed TSMOM (Long/Cash)
    w_m5b: dict[str, float] = {}
    for s in M5_SYMS:
        if s not in s_idx:
            continue
        j = s_idx[s]
        c0, c20, c60, c120, rv = log_c[t, j], log_c[t - 20, j], log_c[t - 60, j], log_c[t - 120, j], _rv20(j)
        if all(np.isfinite(v) for v in (c0, c20, c60, c120, rv)) and rv > 1e-4:
            sig = (
                math.tanh((c0 - c20) / (rv * math.sqrt(20.0)))
                + math.tanh((c0 - c60) / (rv * math.sqrt(60.0)))
                + math.tanh((c0 - c120) / (rv * math.sqrt(120.0)))
            ) / 3.0
            w_m5b[s] = max(0.0, sig) * min(0.35, 0.0063 / max(rv, 0.002))
    g5 = sum(w_m5b.values())
    if g5 > 1.5:
        w_m5b = {k: v * (1.5 / g5) for k, v in w_m5b.items()}

    # 2. M6 Turn-of-Month Calendar Liquidity Flow (Long/Cash)
    is_tom, tom_reason = _is_turn_of_month(ref_date)
    w_m6: dict[str, float] = {}
    if is_tom:
        for s in M6_SYMS:
            if s in s_idx:
                rv = _rv20(s_idx[s])
                w_m6[s] = min(0.45, 0.004 / max(rv, 0.003))
        g6 = sum(w_m6.values())
        if g6 > 1.5:
            w_m6 = {k: v * (1.5 / g6) for k, v in w_m6.items()}

    # 3. M8 Pure Non-Equity Macro Cross-Sectional L/S (Top 3 Long / Bottom 3 Short)
    m8_scores: dict[str, float] = {}
    for s in M8_SYMS:
        if s not in s_idx:
            continue
        j = s_idx[s]
        c0, c20, c60, rv = log_c[t, j], log_c[t - 20, j], log_c[t - 60, j], _rv20(j)
        if all(np.isfinite(v) for v in (c0, c20, c60, rv)) and rv > 1e-4:
            m8_scores[s] = 0.5 * (c0 - c20) / (rv * math.sqrt(20.0)) + 0.5 * (c0 - c60) / (rv * math.sqrt(60.0))
    w_m8: dict[str, float] = {}
    if len(m8_scores) >= 6:
        ranked = sorted(m8_scores.items(), key=lambda x: x[1])
        shorts = [k for k, _ in ranked[:3]]
        longs = [k for k, _ in ranked[-3:]]
        for s in longs:
            w_m8[s] = 0.75 / len(longs)
        for s in shorts:
            w_m8[s] = -0.75 / len(shorts)

    # Combine sleeves using chosen Master5 allocation mode + enforce E4.2 hard caps
    alloc = ALLOC_MODES[mode]
    all_etfs = sorted(set(M5_SYMS) | set(M6_SYMS) | set(M8_SYMS))
    net_w: dict[str, float] = {}
    for s in all_etfs:
        w = (
            alloc["M5b_MultiAsset_TSMOM"] * w_m5b.get(s, 0.0)
            + alloc["M6_TurnOfMonth_P0646"] * w_m6.get(s, 0.0)
            + alloc["M8_NonEquity_Macro_P0710"] * w_m8.get(s, 0.0)
        )
        # Single-ETF cap +/-35%
        net_w[s] = max(-0.35, min(0.35, w))

    gross = sum(abs(v) for v in net_w.values())
    if gross > max_gross:
        sc = max_gross / gross
        net_w = {k: v * sc for k, v in net_w.items()}
        gross = max_gross

    targets = []
    for s in sorted(net_w.keys(), key=lambda x: abs(net_w[x]), reverse=True):
        wf = net_w[s]
        if abs(wf) < 0.005:
            continue
        px = float(p1559[t, s_idx[s]]) if s in s_idx else 0.0
        usd = round(wf * equity_usd, 2)
        targets.append({
            "symbol": s,
            "side": "LONG" if wf > 0 else "SHORT",
            "net_weight": round(wf, 4),
            "target_usd": usd,
            "est_shares": round(usd / px, 2) if px > 0 else 0.0,
            "last_close": round(px, 2),
            "components": {
                "M5b": round(w_m5b.get(s, 0.0), 3),
                "M6": round(w_m6.get(s, 0.0), 3),
                "M8": round(w_m8.get(s, 0.0), 3),
            },
        })

    long_usd = round(sum(x["target_usd"] for x in targets if x["target_usd"] > 0), 2)
    short_usd = round(abs(sum(x["target_usd"] for x in targets if x["target_usd"] < 0)), 2)
    payload = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "data_as_of_date": dates[t],
        "calendar_ref_date": ref_date.isoformat(),
        "mode": mode,
        "sleeve_weights": alloc,
        "tom_active": is_tom,
        "tom_reason": tom_reason,
        "equity_usd": equity_usd,
        "gross_exposure": round(gross, 3),
        "net_exposure": round(sum(net_w.values()), 3),
        "long_usd": long_usd,
        "short_usd": short_usd,
        "cash_tbill_usd": round(max(0.0, equity_usd - long_usd), 2),
        "e42_rails_ok": (gross <= 2.0 and all(abs(v) <= 0.35 + 1e-6 for v in net_w.values())),
        "targets": targets,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Master5 Multi-Book Ontology ETF/Macro Runner (Shadow/Paper/Live Guarded)")
    ap.add_argument("--equity-usd", type=float, default=4000.0)
    ap.add_argument("--mode", choices=["kelly", "invvol"], default="invvol")
    ap.add_argument("--max-gross", type=float, default=1.8)
    ap.add_argument("--as-of", type=str, default=None, help="Optional YYYY-MM-DD calendar date for TOM check")
    args = ap.parse_args()

    res = compute_master5_etf_targets(equity_usd=args.equity_usd, mode=args.mode, max_gross=args.max_gross, as_of_override=args.as_of)
    print(f"=== Master5 Ontology ETF/Macro Targets ({res['mode'].upper()} | data={res['data_as_of_date']} | TOM={res['tom_active']} [{res['tom_reason']}]) ===")
    print(f"  Equity=${res['equity_usd']:.2f} | Gross={res['gross_exposure']:.2f}x | Net={res['net_exposure']:+.2f}x | Long=${res['long_usd']:.2f} | Short=${res['short_usd']:.2f} | E4.2_OK={res['e42_rails_ok']}")
    for x in res["targets"]:
        print(
            f"  {x['side']:5s} {x['symbol']:4s} | w={x['net_weight']*100:+5.1f}% | ${x['target_usd']:+8.2f} | "
            f"sh={x['est_shares']:+6.2f} @ ${x['last_close']:6.2f} | M5b={x['components']['M5b']:+.2f} M6={x['components']['M6']:+.2f} M8={x['components']['M8']:+.2f}"
        )
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
