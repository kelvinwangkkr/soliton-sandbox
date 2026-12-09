#!/usr/bin/env python3
"""IS->OOS Walk-Forward Optimization of 5 Institutional Market-Making Models on Real Kalshi Perps.

Models compared head-to-head on 61,000+ real 1-min Kalshi bars across 8 liquid perps:
  1. avellaneda_stoikov   (2008)
  2. glft_infinite_horizon (2013)
  3. cartea_jaimungal_ofi  (2014)
  4. fv_funding_skew       (Fair-Value EMA Wick Capture + Funding Carry)
  5. adaptive_regime_meta  (GLFT + CJR Toxicity + Fair Value + Vol-Spike Guard)

STRICT ANTI-OVERFIT PROTOCOL:
  - Chronological 60% In-Sample (grid search over gamma, kappa, min_half_spread_bps, alpha/fv weights)
    -> Top IS config frozen and evaluated UNTOUCHED on 40% Out-of-Sample!
  - Conservative queue-through fill model (limit must be strictly traded through by >=1 bp).
  - Evaluates exact P&L across 3 Kalshi maker fee tiers: 0 bps (pro/rebate), 2 bps (mid), 5 bps (Tier 0).
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strategies/code"))

from kalshi_mm_models import MMParams, _compute_features, simulate_mm_bars  # noqa: E402


DATA_DIR = ROOT / "work/data_raw/kalshi_mm"
OUT_JSON = ROOT / "work/results/kalshi_mm_optimization.json"


def _pfloat(v: Any, default: float = np.nan) -> float:
    if v is None or v == "":
        return default
    try:
        x = float(v)
        return x if np.isfinite(x) and x > 0 and x < 1e9 else default
    except (TypeError, ValueError):
        return default


def load_kalshi_1m_series(ticker: str) -> dict[str, Any]:
    raw = json.loads((DATA_DIR / f"{ticker}.json").read_text(encoding="utf-8"))
    candles = raw.get("candlesticks", [])
    ts_list, op_l, hi_l, lo_l, cl_l, vol_l, sp_l = [], [], [], [], [], [], []
    last_px = np.nan

    for c in candles:
        ts = int(c.get("end_period_ts") or 0)
        pr = c.get("price") or {}
        bd = c.get("bid") or {}
        ak = c.get("ask") or {}

        bc = _pfloat(bd.get("close"))
        ac = _pfloat(ak.get("close"))
        mid = 0.5 * (bc + ac) if (np.isfinite(bc) and np.isfinite(ac) and ac >= bc) else np.nan

        cl = _pfloat(pr.get("close"), mid)
        if not np.isfinite(cl):
            cl = last_px
        if not np.isfinite(cl):
            continue
        op = _pfloat(pr.get("open"), cl)
        hi = _pfloat(pr.get("high"), max(op, cl))
        lo = _pfloat(pr.get("low"), min(op, cl))
        vol = _pfloat(c.get("volume"), 0.0)
        if not np.isfinite(vol):
            vol = 0.0
        sp_bps = ((ac - bc) / mid * 10_000.0) if (np.isfinite(mid) and mid > 0) else np.nan

        ts_list.append(ts)
        op_l.append(op)
        hi_l.append(max(hi, op, cl))
        lo_l.append(min(lo, op, cl))
        cl_l.append(cl)
        vol_l.append(vol)
        sp_l.append(sp_bps)
        last_px = cl

    # Average hourly funding rate from historical funding_rates
    fr_list = [float(f.get("funding_rate") or 0.0) for f in raw.get("funding_rates", []) if f.get("funding_rate") is not None]
    avg_fr = float(np.mean(fr_list)) if fr_list else 0.0

    meta = raw.get("market_meta") or {}
    op_a = np.array(op_l, dtype=float)
    hi_a = np.array(hi_l, dtype=float)
    lo_a = np.array(lo_l, dtype=float)
    cl_a = np.array(cl_l, dtype=float)
    vol_a = np.array(vol_l, dtype=float)
    return {
        "ticker": ticker,
        "asset_class": meta.get("asset_class", "Unknown"),
        "tick_size": float(meta.get("tick_size") or 0.0001),
        "timestamps": np.array(ts_list, dtype=np.int64),
        "open": op_a,
        "high": hi_a,
        "low": lo_a,
        "close": cl_a,
        "volume": vol_a,
        "feats": _compute_features(cl_a, hi_a, lo_a, vol_a),
        "median_spread_bps": round(float(np.nanmedian(sp_l)), 2) if sp_l and np.any(np.isfinite(sp_l)) else -1.0,
        "avg_funding_hourly": avg_fr,
    }


def build_param_grid(model: str, maker_fee_bps: float) -> list[MMParams]:
    """Disciplined, compact IS hyperparameter grid anchored above maker fee floor."""
    gammas = [0.15, 0.50, 1.50]
    kappas = [1.0, 3.0]
    # Floor spreads scaled cleanly to cover round-trip fee + adverse selection
    floors = sorted({max(maker_fee_bps + 2.0, 4.0), max(maker_fee_bps + 8.0, 10.0), max(maker_fee_bps + 18.0, 22.0)})
    grid: list[MMParams] = []
    if model in ("avellaneda_stoikov", "glft_infinite_horizon"):
        for g, k, fl in itertools.product(gammas, kappas, floors):
            grid.append(MMParams(model=model, gamma=g, kappa=k, min_half_spread_bps=fl, max_inv_units=4))
    elif model == "cartea_jaimungal_ofi":
        for g, fl, aw in itertools.product([0.25, 1.0], floors, [0.4, 1.0, 1.8]):
            grid.append(MMParams(model=model, gamma=g, kappa=1.5, min_half_spread_bps=fl, alpha_weight=aw, max_inv_units=4))
    elif model == "fv_funding_skew":
        for g, fl, fvb in itertools.product([0.25, 1.0], floors, [0.35, 0.70, 1.0]):
            grid.append(MMParams(model=model, gamma=g, kappa=1.5, min_half_spread_bps=fl, fv_blend=fvb, max_inv_units=4))
    else:  # adaptive_regime_meta
        for g, fl, aw, fvb in itertools.product([0.30, 1.0], floors, [0.5, 1.2], [0.40, 0.80]):
            grid.append(
                MMParams(
                    model=model, gamma=g, kappa=1.5, min_half_spread_bps=fl,
                    alpha_weight=aw, fv_blend=fvb, max_inv_units=4, vol_pause_mult=2.5,
                )
            )
    return grid


def optimize_model_on_ticker(
    series: dict[str, Any],
    model: str,
    maker_fee_bps: float,
) -> dict[str, Any]:
    T = len(series["close"])
    split_idx = int(T * 0.60)
    grid = build_param_grid(model, maker_fee_bps)

    best_score = -1e18
    best_params = grid[0]
    best_is: dict[str, Any] = {}

    for p in grid:
        res_is = simulate_mm_bars(
            timestamps=series["timestamps"],
            open_p=series["open"],
            high=series["high"],
            low=series["low"],
            close=series["close"],
            volume=series["volume"],
            params=p,
            initial_capital_usd=100.0,
            quote_notional_usd=20.0,
            maker_fee_bps=maker_fee_bps,
            queue_penetration_bps=1.0,
            funding_rate_hourly=series["avg_funding_hourly"],
            tick_size=series["tick_size"],
            start_idx=60,
            end_idx=split_idx,
            precomputed_feats=series["feats"],
        )
        # Require minimum fill activity on IS so we don't pick a zero-trade degenerate config
        n_fills = res_is.get("n_fills", 0)
        if n_fills < 10:
            score = -1e9 + n_fills
        else:
            # Objective: Net PnL penalized by drawdown and favoring positive Sharpe
            score = res_is["net_pnl_usd"] + 0.15 * res_is["sharpe_ann"] + 0.25 * res_is["max_dd_pct"]
        if score > best_score:
            best_score = score
            best_params = p
            best_is = res_is

    # Evaluate STRICTLY FROZEN best IS params on UNTOUCHED 40% OOS
    res_oos = simulate_mm_bars(
        timestamps=series["timestamps"],
        open_p=series["open"],
        high=series["high"],
        low=series["low"],
        close=series["close"],
        volume=series["volume"],
        params=best_params,
        initial_capital_usd=100.0,
        quote_notional_usd=20.0,
        maker_fee_bps=maker_fee_bps,
        queue_penetration_bps=1.0,
        funding_rate_hourly=series["avg_funding_hourly"],
        tick_size=series["tick_size"],
        start_idx=split_idx,
        end_idx=T - 1,
        precomputed_feats=series["feats"],
    )
    return {
        "ticker": series["ticker"],
        "model": model,
        "maker_fee_bps": maker_fee_bps,
        "best_params": best_params.__dict__,
        "is": best_is,
        "oos": res_oos,
    }


def main() -> int:
    tickers = ["KXETHPERP", "KXBTCPERP", "KXUSTECH100PERP", "KXUS500PERP", "KXNVDAPERP", "KXAMDPERP", "KXMUPERP", "KXMETAPERP"]
    tickers = [t for t in tickers if (DATA_DIR / f"{t}.json").exists()]
    models = [
        "avellaneda_stoikov",
        "glft_infinite_horizon",
        "cartea_jaimungal_ofi",
        "fv_funding_skew",
        "adaptive_regime_meta",
    ]

    series_map = {t: load_kalshi_1m_series(t) for t in tickers}
    print(f"Loaded {len(series_map)} Kalshi 1-min datasets ({sum(len(s['close']) for s in series_map.values()):,} total 1-min bars)")
    for t, s in series_map.items():
        print(f"  {t:16s} | bars={len(s['close']):5d} | med_spread={s['median_spread_bps']:5.1f}bp | avg_hr_fund={s['avg_funding_hourly']*1e4:+.2f}bp")

    all_results: dict[str, Any] = {}
    for fee_bps in (5.0, 2.0, 0.0):
        print(f"\n{'='*98}")
        print(f"KALSHI PERPS MM WALK-FORWARD (60% IS -> 40% UNTOUCHED OOS) | MAKER FEE = {fee_bps:.1f} bps/side ($100 book)")
        print(f"{'='*98}")
        fee_key = f"fee_{fee_bps:.1f}bp"
        all_results[fee_key] = {}

        # Track aggregate model performance across all 8 tickers
        model_totals: dict[str, dict[str, float]] = {m: {"is_pnl": 0.0, "oos_pnl": 0.0, "oos_fills": 0.0, "oos_sr_sum": 0.0, "pos_tickers": 0} for m in models}

        for t in tickers:
            s = series_map[t]
            all_results[fee_key][t] = {}
            best_t_oos = None
            for m in models:
                r = optimize_model_on_ticker(s, m, maker_fee_bps=fee_bps)
                all_results[fee_key][t][m] = r
                is_p = r["is"].get("net_pnl_usd", 0.0)
                oos_p = r["oos"].get("net_pnl_usd", 0.0)
                oos_f = r["oos"].get("n_fills", 0)
                oos_sr = r["oos"].get("sharpe_ann", 0.0)
                model_totals[m]["is_pnl"] += is_p
                model_totals[m]["oos_pnl"] += oos_p
                model_totals[m]["oos_fills"] += oos_f
                model_totals[m]["oos_sr_sum"] += oos_sr
                if oos_p > 0:
                    model_totals[m]["pos_tickers"] += 1
                if best_t_oos is None or r["is"].get("net_pnl_usd", -999) > best_t_oos["is"].get("net_pnl_usd", -999):
                    best_t_oos = r

            assert best_t_oos is not None
            b = best_t_oos
            print(
                f"  {t:16s} | IS-Winner: {b['model']:22s} (fl={b['best_params']['min_half_spread_bps']:4.1f}bp, g={b['best_params']['gamma']:4.2f}) | "
                f"IS=${b['is']['net_pnl_usd']:+6.2f} (SR={b['is']['sharpe_ann']:+5.1f}, n={b['is']['n_fills']:4d}) -> "
                f"OOS=${b['oos']['net_pnl_usd']:+6.2f} ({b['oos']['total_return_pct']:+5.2f}%, SR={b['oos']['sharpe_ann']:+5.1f}, "
                f"DD={b['oos']['max_dd_pct']:5.1f}%, n={b['oos']['n_fills']:4d}, {b['oos']['net_bps_per_fill']:+5.1f}bp/fill)"
            )

        print(f"\n  --- MODEL LEADERBOARD ACROSS ALL {len(tickers)} PERPS (Fee = {fee_bps:.1f} bps/side, $800 total capital = $100/perp) ---")
        for m, tot in sorted(model_totals.items(), key=lambda kv: kv[1]["oos_pnl"], reverse=True):
            avg_sr = tot["oos_sr_sum"] / max(len(tickers), 1)
            print(
                f"    {m:24s} | Sum IS PnL=${tot['is_pnl']:+7.2f} | Sum OOS PnL=${tot['oos_pnl']:+7.2f} "
                f"(avg OOS SR={avg_sr:+5.2f}, profitable={int(tot['pos_tickers'])}/{len(tickers)}, OOS fills={int(tot['oos_fills']):5d})"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved optimization results (gitignored): {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
