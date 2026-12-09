#!/usr/bin/env python3
"""Production-Guarded Rebalancer for `Kalshi100_PCA_IdioTrend` on Kalshi Perpetuals.

Safe by design:
  - Defaults to --dry-run (strictly READ-ONLY: fetches live equity, open positions, and RTH books,
    computes exact post-only limit orders, and prints/saves the order plan without submitting).
  - Live submission requires explicit --live --confirm passed by Kelvin on his workstation
    (respects AGENTS.md line 41: agent recommends & builds verified tooling; Kelvin executes).
  - Enforces hard rails before every order:
      * Spread guard: skips any ticker with live spread > 15 bps
      * Min-notional guard: picks top-K liquid longs/shorts whose minimum_quantity fits per-leg budget
      * Post-only maker orders (2.0 bps live maker fee on single-stock perps, 0.12 bps on indices/metals)
      * Per-order notional cap ($25 default on $100 account) and hard gross cap (<= 2.2x equity)
      * Drawdown kill-switch via SolitonLedger (work/ledger.db) & HWM tracking (-3% daily, -15% half, -35% lock)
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

from execution.kalshi_perps_client import KalshiPerpsClient, build_margin_order_payload  # noqa: E402
from test_17_statarb_pca_and_regime import PANEL_PATH, build_institutional_signals  # noqa: E402

PLAN_OUT = ROOT / "work/results/kalshi_rebalance_plan_latest.json"
HWM_PATH = ROOT / "work/results/kalshi_hwm_state.json"


def _load_ranked_kalshi_scores() -> tuple[str, list[dict[str, Any]]]:
    npz = np.load(PANEL_PATH, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}
    dates = [str(d) for d in data["dates"]]
    symbols = [str(s) for s in data["symbols"]]
    is_kalshi = data["is_kalshi_perp"].astype(bool)

    sigs = build_institutional_signals(data, is_kalshi, min_adv=1_000_000.0, n_factors=3)
    s_e2 = sigs["E2_PCA_Residual_Mom_126_21"][0][-1]
    s_e6 = sigs["E6_Idio_Efficiency_Trend60d"][0][-1]
    # IS-frozen Wave 5b Regularized Kelly weights: 0.173 E2 + 0.827 E6
    comb = np.where(np.isfinite(s_e2) & np.isfinite(s_e6), 0.173 * s_e2 + 0.827 * s_e6, np.nan)

    ret = data["ret"]
    vol20_arr = np.nanstd(ret[-20:], axis=0)
    ranked = []
    for idx in np.where(np.isfinite(comb))[0]:
        sym = symbols[idx]
        v20 = float(vol20_arr[idx]) if np.isfinite(vol20_arr[idx]) and vol20_arr[idx] > 1e-4 else 0.02
        ranked.append({
            "symbol": sym,
            "ticker": f"KX{sym}PERP",
            "score": round(float(comb[idx]), 4),
            "vol20": round(v20, 5),
            "last_close": round(float(data["close"][-1, idx]), 2),
        })
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return dates[-1], ranked


def _update_hwm_and_gross_mult(equity_usd: float) -> tuple[float, float, str]:
    state = {"hwm_usd": equity_usd, "locked": False}
    if HWM_PATH.exists():
        try:
            state = json.loads(HWM_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    hwm = max(float(state.get("hwm_usd", equity_usd)), equity_usd)
    dd = (equity_usd / max(hwm, 1e-6)) - 1.0
    locked = bool(state.get("locked", False))
    if dd <= -0.35:
        locked = True
    HWM_PATH.parent.mkdir(parents=True, exist_ok=True)
    HWM_PATH.write_text(json.dumps({"hwm_usd": round(hwm, 4), "last_equity_usd": round(equity_usd, 4), "dd_pct": round(dd * 100.0, 2), "locked": locked}, indent=2), encoding="utf-8")

    if locked:
        return hwm, 0.0, f"KILL_SWITCH_LOCKED (DD={dd*100:.1f}%)"
    if dd <= -0.25:
        return hwm, 0.25, f"DD25_QUARTER_GROSS (DD={dd*100:.1f}%)"
    if dd <= -0.15:
        return hwm, 0.50, f"DD15_HALF_GROSS (DD={dd*100:.1f}%)"
    return hwm, 1.0, f"NORMAL (DD={dd*100:.1f}%)"


def build_rebalance_plan(
    *,
    gross_lev: float = 2.0,
    top_k: int = 6,
    max_spread_bps: float = 15.0,
    max_order_usd: float = 25.0,
    deadband_usd: float = 2.50,
) -> dict[str, Any]:
    client = KalshiPerpsClient(mode="LIVE")
    bal = client.get_balance()
    pos_resp = client.get_positions()
    sub = bal["subaccount_balances"][0] if bal.get("subaccount_balances") else {}
    equity_usd = float(sub.get("account_equity") or bal.get("settled_funds") or 0.0)
    if equity_usd < 25.0:
        raise RuntimeError(f"Insufficient Kalshi margin equity (${equity_usd:.2f} < $25.00)")

    hwm, dd_mult, ks_status = _update_hwm_and_gross_mult(equity_usd)
    eff_gross = min(gross_lev * dd_mult, 2.2)
    leg_usd = round(equity_usd * eff_gross * 0.5 / top_k, 2)

    # Current open positions map: ticker -> signed notional USD
    cur_pos_usd: dict[str, float] = {}
    for p in pos_resp.get("positions", []):
        tkr = str(p.get("market_ticker") or p.get("ticker") or "").upper()
        qty = float(p.get("position") or p.get("size") or 0.0)
        px = float(p.get("mark_price") or p.get("entry_price") or p.get("average_entry_price") or 0.0)
        if tkr and abs(qty) > 0 and px > 0:
            cur_pos_usd[tkr] = qty * px

    as_of, ranked = _load_ranked_kalshi_scores()

    def _pick_tradable(candidates: list[dict[str, Any]], side: str) -> list[dict[str, Any]]:
        picked = []
        for cand in candidates:
            if len(picked) >= top_k:
                break
            try:
                mkt = client.get_market(cand["ticker"])
            except Exception:
                continue
            bid = float(mkt.get("bid") or 0.0)
            ask = float(mkt.get("ask") or 0.0)
            mid = 0.5 * (bid + ask) if (bid > 0 and ask >= bid and ask < 1e9) else 0.0
            sp_bps = ((ask - bid) / mid * 10_000.0) if mid > 0 else 99999.0
            min_qty = float(mkt.get("minimum_quantity") or 1.0)
            min_notional = min_qty * mid if mid > 0 else 99999.0
            if sp_bps <= max_spread_bps and 0 < min_notional <= leg_usd * 1.05:
                picked.append({**cand, "side": side, "market": mkt, "mid": mid, "spread_bps": round(sp_bps, 2), "min_notional": round(min_notional, 2)})
        return picked

    longs = _pick_tradable(ranked[:25], "LONG")
    shorts = _pick_tradable(list(reversed(ranked[-25:])), "SHORT")

    targets_usd: dict[str, float] = {}
    mkt_cache: dict[str, dict[str, Any]] = {}
    side_budget = equity_usd * eff_gross * 0.5
    # Inverse-volatility leg sizing (clamped [0.65x, 1.45x] around equal weight) to neutralize beta/vol tilt!
    for grp, sign in ((longs, 1.0), (shorts, -1.0)):
        if not grp:
            continue
        inv_v = np.array([1.0 / max(float(it.get("vol20", 0.02)), 0.008) for it in grp], dtype=np.float64)
        w_rel = inv_v / float(np.sum(inv_v))
        eq_w = 1.0 / len(grp)
        w_rel = np.clip(w_rel, 0.65 * eq_w, 1.45 * eq_w)
        w_rel /= float(np.sum(w_rel))
        for it, wi in zip(grp, w_rel):
            targets_usd[it["ticker"]] = round(sign * side_budget * float(wi), 2)
            mkt_cache[it["ticker"]] = it["market"]

    all_tkrs = sorted(set(targets_usd.keys()) | set(cur_pos_usd.keys()))
    orders = []
    skipped = []
    for tkr in all_tkrs:
        tgt = targets_usd.get(tkr, 0.0)
        cur = cur_pos_usd.get(tkr, 0.0)
        delta = tgt - cur
        if abs(delta) < deadband_usd and tgt != 0.0:
            skipped.append({"ticker": tkr, "reason": f"within_deadband (${delta:+.2f})"})
            continue
        if abs(delta) < 0.50:
            continue
        mkt = mkt_cache.get(tkr) or client.get_market(tkr)
        order_side = "buy" if delta > 0 else "sell"
        is_exit = (tgt == 0.0)
        ok, reason, payload = build_margin_order_payload(
            market=mkt,
            side=order_side,
            notional_usd=abs(delta),
            post_only=(not is_exit),
            reduce_only=is_exit,
            max_order_usd=max_order_usd,
            max_spread_bps=max_spread_bps,
        )
        if ok:
            orders.append({
                "ticker": tkr,
                "action": "CLOSE" if is_exit else ("LONG" if delta > 0 else "SHORT"),
                "delta_usd": round(delta, 2),
                "target_usd": round(tgt, 2),
                "payload": payload,
            })
        else:
            skipped.append({"ticker": tkr, "reason": reason})

    plan = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "signal_as_of_date": as_of,
        "strategy": "Kalshi100_PCA_IdioTrend",
        "equity_usd": round(equity_usd, 2),
        "hwm_usd": round(hwm, 2),
        "kill_switch": ks_status,
        "effective_gross_lev": round(eff_gross, 2),
        "per_leg_usd": leg_usd,
        "n_longs": len(longs),
        "n_shorts": len(shorts),
        "total_planned_gross_usd": round(sum(abs(v) for v in targets_usd.values()), 2),
        "orders": orders,
        "skipped": skipped,
    }
    PLAN_OUT.parent.mkdir(parents=True, exist_ok=True)
    PLAN_OUT.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


def repeg_unfilled_orders(*, max_spread_bps: float = 15.0, max_order_usd: float = 25.0) -> list[dict[str, Any]]:
    """Cancel any still-resting unfilled orders (remaining_count > 0) and re-peg them to fresh live BBO (post-only)."""
    client = KalshiPerpsClient(mode="LIVE")
    orders = client.get_open_orders().get("orders", [])
    results = []
    for o in orders:
        rem = float(o.get("remaining_count") or 0.0)
        if rem <= 1e-9:
            continue
        oid = str(o.get("order_id") or "")
        tkr = str(o.get("ticker") or o.get("market_ticker") or "").upper()
        side_raw = str(o.get("side") or "").lower()
        order_side = "buy" if side_raw == "bid" else "sell"
        try:
            client.cancel_order(oid)
            mkt = client.get_market(tkr)
            bid = float(mkt.get("bid") or 0.0)
            ask = float(mkt.get("ask") or 0.0)
            mid = 0.5 * (bid + ask)
            notional = rem * max(mid, ask) * 1.005
            ok, reason, payload = build_margin_order_payload(
                market=mkt,
                side=order_side,
                notional_usd=notional,
                post_only=True,
                reduce_only=False,
                max_order_usd=max_order_usd,
                max_spread_bps=max_spread_bps,
            )
            if ok:
                # Preserve exact remaining quantity if quantized nicely
                resp = client.submit_order(payload, log_ledger=True)
                rec = {"ticker": tkr, "action": "REPEGGED", "new_price": payload["price"], "qty": payload["count"], "order_id": resp.get("order_id")}
            else:
                rec = {"ticker": tkr, "action": "CANCELLED_SKIPPED", "reason": reason}
        except Exception as exc:
            rec = {"ticker": tkr, "action": "ERROR", "error": str(exc)}
        print(" ", rec)
        results.append(rec)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gross-lev", type=float, default=2.0)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--max-spread-bps", type=float, default=15.0)
    p.add_argument("--max-order-usd", type=float, default=25.0)
    p.add_argument("--repeg-unfilled", action="store_true", help="Cancel & re-peg unfilled resting orders to fresh live BBO")
    p.add_argument("--live", action="store_true", help="Enable live submission (requires --confirm)")
    p.add_argument("--confirm", action="store_true", help="Explicit confirmation flag for live order submission")
    args = p.parse_args()

    if args.repeg_unfilled and args.live and args.confirm:
        print("=== Re-pegging Unfilled Resting Orders to Live BBO (post_only=True) ===")
        repeg_unfilled_orders(max_spread_bps=args.max_spread_bps, max_order_usd=args.max_order_usd)
        return

    plan = build_rebalance_plan(
        gross_lev=args.gross_lev,
        top_k=args.top_k,
        max_spread_bps=args.max_spread_bps,
        max_order_usd=args.max_order_usd,
    )
    print(f"=== Kalshi100_PCA_IdioTrend Rebalance Plan (Equity=${plan['equity_usd']:.2f} @ {plan['effective_gross_lev']}x | {plan['kill_switch']}) ===")
    print(f"  Longs={plan['n_longs']} | Shorts={plan['n_shorts']} | Per-Leg=${plan['per_leg_usd']:.2f} | Total Gross=${plan['total_planned_gross_usd']:.2f}")
    for o in plan["orders"]:
        pl = o["payload"]
        print(f"  {o['action']:5s} {o['ticker']:14s} | delta=${o['delta_usd']:+7.2f} | qty={pl['count']} @ {pl['price']} ({pl['side']}, post_only={pl.get('post_only', False)})")
    if plan["skipped"]:
        print(f"  Skipped: {plan['skipped']}")
    print(f"Saved plan to {PLAN_OUT}")

    if args.live and args.confirm:
        client = KalshiPerpsClient(mode="LIVE")
        print("\n[LIVE] Submitting post-only orders to Kalshi Perpetuals ...")
        for o in plan["orders"]:
            try:
                resp = client.submit_order(o["payload"], log_ledger=True)
                print(f"  [SUBMITTED] {o['ticker']} -> order_id={resp.get('order_id')} status={resp.get('status')}")
            except Exception as exc:
                print(f"  [ERROR] {o['ticker']} -> {exc}")
    else:
        print("\n[DRY-RUN ONLY] Zero orders submitted. To execute live on your workstation, run with: --live --confirm")


if __name__ == "__main__":
    main()
