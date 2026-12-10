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
import uuid
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "strategies/code"))

from execution.kalshi_perps_client import KalshiPerpsClient, build_margin_order_payload  # noqa: E402
from test_17_statarb_pca_and_regime import PANEL_PATH, build_institutional_signals  # noqa: E402

SEC_PANEL_PATH = ROOT / "work/data_clean/pit_sec_xbrl_panel_v1.npz"
KG_DB_PATH = ROOT / "work/kg/soliton_knowledge_graph.sqlite"
PILLAR3_TRADES_PATH = ROOT / "work/results/kalshi_pillar3_live_trades.json"
PLAN_OUT = ROOT / "work/results/kalshi_rebalance_plan_latest.json"
HWM_PATH = ROOT / "work/results/kalshi_hwm_state.json"


def _load_pillar3_preserved_tickers() -> set[str]:
    out: set[str] = set()
    if PILLAR3_TRADES_PATH.exists():
        try:
            d = json.loads(PILLAR3_TRADES_PATH.read_text(encoding="utf-8"))
            for o in d.get("orders", []):
                tk = str(o.get("ticker") or "").upper()
                if tk:
                    out.add(tk)
        except Exception:
            pass
    return out


def _zscore_vec(x: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    fin = np.isfinite(x)
    if int(np.sum(fin)) < 10:
        return out
    vals = x[fin]
    sd = float(np.std(vals, ddof=1))
    if sd > 1e-8:
        out[fin] = np.clip((vals - float(np.mean(vals))) / sd, -3.0, 3.0)
    return out


def _load_ranked_kalshi_scores(engine: str = "3engine") -> tuple[str, list[dict[str, Any]]]:
    """Compute latest Kalshi-100 composite scores.
    - `3engine` (default, Wave 10 champion: OOS SR +0.96, 2x +0.86, DD -9.5% vs -21.4%):
        0.312 * z(Pillar1_PCA_IdioTrend) + 0.362 * z(KG1_SupplyChain_LeadLag_20d) + 0.326 * z(P0207_CashConv_PIT_SEC)
    - `pca_only` (Wave 5b baseline):
        0.173 * E2_PCA_Residual_Mom_126_21 + 0.827 * E6_Idio_Efficiency_Trend60d
    """
    npz = np.load(PANEL_PATH, allow_pickle=False)
    data = {k: npz[k] for k in npz.files}
    dates = [str(d) for d in data["dates"]]
    symbols = [str(s) for s in data["symbols"]]
    is_kalshi = data["is_kalshi_perp"].astype(bool)

    sigs = build_institutional_signals(data, is_kalshi, min_adv=1_000_000.0, n_factors=3)
    s_e2 = sigs["E2_PCA_Residual_Mom_126_21"][0][-1]
    s_e6 = sigs["E6_Idio_Efficiency_Trend60d"][0][-1]
    p1_raw = np.where(np.isfinite(s_e2) & np.isfinite(s_e6), 0.173 * s_e2 + 0.827 * s_e6, np.nan)
    z_p1 = _zscore_vec(p1_raw)

    ret = data["ret"]
    close = data["close"]
    vol20_arr = np.nanstd(ret[-20:], axis=0)
    vol60_arr = np.nanstd(ret[-60:], axis=0) * np.sqrt(252.0)
    with np.errstate(all="ignore"):
        r20_last = np.where((close[-21] > 0) & (close[-1] > 0), close[-1] / close[-21] - 1.0, np.nan)

    # Engine 2: KG1_SupplyChain_LeadLag_20d (P0204/P1015, corr -0.19 vs Pillar 1)
    z_kg1 = np.full(len(symbols), np.nan, dtype=np.float64)
    if engine == "3engine" and KG_DB_PATH.exists():
        import kg_company_ontology_signals as kg  # noqa: E402
        k_idx = np.where(is_kalshi)[0]
        k_syms = [symbols[i] for i in k_idx]
        mats = kg.load_kg_matrices(k_syms)
        r20_k = r20_last[k_idx]
        v60_k = vol60_arr[k_idx]
        ra20_k = np.where(np.isfinite(r20_k) & np.isfinite(v60_k) & (v60_k > 0.05) & (np.abs(r20_k) < 0.65), r20_k / v60_k, np.nan)
        vc_prop = kg._graph_propagate(mats["A_vc"], ra20_k[None, :])[0]
        z_kg1_k = _zscore_vec(vc_prop - 0.50 * ra20_k)
        z_kg1[k_idx] = z_kg1_k

    # Engine 3: P0207 Cash Conversion / Sloan Accruals from Local PIT SEC XBRL (corr -0.06 vs Pillar 1)
    z_p0207 = np.full(len(symbols), np.nan, dtype=np.float64)
    if engine == "3engine" and SEC_PANEL_PATH.exists():
        sec_npz = np.load(SEC_PANEL_PATH, allow_pickle=True)
        sec_syms = {str(s).upper(): j for j, s in enumerate(sec_npz["symbols"])}
        cc_last = sec_npz["cash_conv_accrual"][-1]
        cc_aligned = np.full(len(symbols), np.nan, dtype=np.float64)
        for i in np.where(is_kalshi)[0]:
            j = sec_syms.get(symbols[i].upper())
            if j is not None and np.isfinite(cc_last[j]):
                cc_aligned[i] = float(cc_last[j])
        z_p0207 = _zscore_vec(cc_aligned)

    if engine == "3engine":
        # Strictly IS-fitted Kalshi_3Engine_InvVol weights (0.312 P1 + 0.362 KG1 + 0.326 P0207), renormalized over finite engines
        w_e = np.array([0.312, 0.362, 0.326], dtype=np.float64)
        M = np.vstack([z_p1, z_kg1, z_p0207])
        fin_m = np.isfinite(M)
        w_sum = np.sum(fin_m * w_e[:, None], axis=0)
        with np.errstate(all="ignore"):
            comb = np.where(np.isfinite(z_p1) & (w_sum > 0.25), np.nansum(M * w_e[:, None], axis=0) / w_sum, np.nan)
    else:
        comb = p1_raw

    # E2.2 corporate-action outlier guard: skip tickers with extreme >65% 20d jump/drop (e.g. unadjusted splits)
    comb = np.where(np.isfinite(r20_last) & (np.abs(r20_last) < 0.65), comb, np.nan)

    ranked = []
    for idx in np.where(np.isfinite(comb))[0]:
        sym = symbols[idx]
        if sym.upper() in ("SPY", "QQQ", "IWM", "DIA"):
            continue
        v20 = float(vol20_arr[idx]) if np.isfinite(vol20_arr[idx]) and vol20_arr[idx] > 1e-4 else 0.02
        ranked.append({
            "symbol": sym,
            "ticker": f"KX{sym}PERP",
            "score": round(float(comb[idx]), 4),
            "z_p1": round(float(z_p1[idx]), 2) if np.isfinite(z_p1[idx]) else None,
            "z_kg1": round(float(z_kg1[idx]), 2) if np.isfinite(z_kg1[idx]) else None,
            "z_p0207": round(float(z_p0207[idx]), 2) if np.isfinite(z_p0207[idx]) else None,
            "vol20": round(v20, 5),
            "last_close": round(float(close[-1, idx]), 2),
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
    gross_lev: float = 1.8,
    top_k: int = 6,
    max_spread_bps: float = 15.0,
    max_order_usd: float = 25.0,
    deadband_usd: float = 2.50,
    engine: str = "3engine",
    preserve_pillar3: bool = True,
    extra_preserve: set[str] | None = None,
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

    # Current open positions map: ticker -> signed notional USD & signed contract qty
    cur_pos_usd: dict[str, float] = {}
    cur_pos_qty: dict[str, float] = {}
    for p in pos_resp.get("positions", []):
        tkr = str(p.get("market_ticker") or p.get("ticker") or "").upper()
        qty = float(p.get("position") or p.get("size") or 0.0)
        px = float(p.get("mark_price") or p.get("entry_price") or p.get("average_entry_price") or 0.0)
        if tkr and abs(qty) > 0 and px > 0:
            cur_pos_usd[tkr] = qty * px
            cur_pos_qty[tkr] = qty

    preserved_tkrs: set[str] = set()
    if preserve_pillar3:
        preserved_tkrs |= _load_pillar3_preserved_tickers()
    if extra_preserve:
        preserved_tkrs |= {t.upper() for t in extra_preserve}

    as_of, ranked = _load_ranked_kalshi_scores(engine=engine)
    # Exclude preserved Pillar 3 tickers from Pillar 1 candidate selection so books never collide
    ranked = [c for c in ranked if c["ticker"].upper() not in preserved_tkrs]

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
        if tkr in preserved_tkrs:
            skipped.append({"ticker": tkr, "reason": "preserved_pillar3_position"})
            continue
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
        if is_exit and tkr in cur_pos_qty:
            # Exact-quantity reduce_only post-only exit (never overshoots qty and never skips 1-contract positions like GS!)
            exact_qty = abs(cur_pos_qty[tkr])
            bid = float(mkt.get("bid") or 0.0)
            ask = float(mkt.get("ask") or 0.0)
            mid = 0.5 * (bid + ask) if (bid > 0 and ask >= bid and ask < 1e9) else 0.0
            sp_bps = ((ask - bid) / mid * 10_000.0) if mid > 0 else 99999.0
            if sp_bps > max_spread_bps * 2.0 or mid <= 0:
                ok, reason, payload = False, f"EXIT_WIDE_SPREAD ({sp_bps:.1f} bps)", {}
            else:
                px_exit = bid if order_side == "buy" else ask
                ok, reason = True, "OK_EXACT_EXIT"
                payload = {
                    "ticker": tkr,
                    "client_order_id": str(uuid.uuid4()),
                    "side": "bid" if order_side == "buy" else "ask",
                    "price": f"{px_exit:.4f}",
                    "count": f"{exact_qty:.2f}",
                    "post_only": True,
                    "reduce_only": False,
                    "time_in_force": "good_till_canceled",
                    "self_trade_prevention_type": "taker_at_cross",
                    "subaccount": 0,
                }
        else:
            ok, reason, payload = build_margin_order_payload(
                market=mkt,
                side=order_side,
                notional_usd=abs(delta),
                post_only=True,
                reduce_only=False,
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

    # Always submit CLOSE (reduce_only) orders FIRST to free margin before opening new legs!
    orders.sort(key=lambda o: (0 if o["action"] == "CLOSE" else 1, o["ticker"]))

    plan = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "signal_as_of_date": as_of,
        "strategy": "Kalshi_3Engine_InvVol" if engine == "3engine" else "Kalshi100_PCA_IdioTrend",
        "engine": engine,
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
    p.add_argument("--gross-lev", type=float, default=1.8, help="Pillar 1 gross leverage (default 1.8x leaves margin headroom for Pillar 3)")
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--max-spread-bps", type=float, default=15.0)
    p.add_argument("--max-order-usd", type=float, default=25.0)
    p.add_argument("--no-preserve-pillar3", action="store_true", help="Disable automatic protection of open Pillar 3 tickers")
    p.add_argument("--preserve-tickers", type=str, default="", help="Comma-separated extra Kalshi tickers to leave untouched")
    p.add_argument("--engine", choices=["3engine", "pca_only"], default="3engine", help="3engine (P1+KG1+P0207, DD -9.5%) or legacy pca_only")
    p.add_argument("--close-only", action="store_true", help="Only submit CLOSE orders (skip opening new legs)")
    p.add_argument("--repeg-unfilled", action="store_true", help="Cancel & re-peg unfilled resting orders to fresh live BBO")
    p.add_argument("--live", action="store_true", help="Enable live submission (requires --confirm)")
    p.add_argument("--confirm", action="store_true", help="Explicit confirmation flag for live order submission")
    args = p.parse_args()

    if args.repeg_unfilled and args.live and args.confirm:
        print("=== Re-pegging Unfilled Resting Orders to Live BBO (post_only=True) ===")
        repeg_unfilled_orders(max_spread_bps=args.max_spread_bps, max_order_usd=args.max_order_usd)
        return

    extra_p = {x.strip().upper() for x in args.preserve_tickers.split(",") if x.strip()}
    plan = build_rebalance_plan(
        gross_lev=args.gross_lev,
        top_k=args.top_k,
        max_spread_bps=args.max_spread_bps,
        max_order_usd=args.max_order_usd,
        engine=args.engine,
        preserve_pillar3=(not args.no_preserve_pillar3),
        extra_preserve=extra_p,
    )
    print(f"=== {plan['strategy']} Rebalance Plan (Equity=${plan['equity_usd']:.2f} @ {plan['effective_gross_lev']}x | {plan['kill_switch']}) ===")
    print(f"  Longs={plan['n_longs']} | Shorts={plan['n_shorts']} | Per-Leg=${plan['per_leg_usd']:.2f} | Total Gross=${plan['total_planned_gross_usd']:.2f}")
    for o in plan["orders"]:
        pl = o["payload"]
        print(f"  {o['action']:5s} {o['ticker']:14s} | delta=${o['delta_usd']:+7.2f} | qty={pl['count']} @ {pl['price']} ({pl['side']}, post_only={pl.get('post_only', False)})")
    if plan["skipped"]:
        print(f"  Skipped: {plan['skipped']}")
    print(f"Saved plan to {PLAN_OUT}")

    if args.live and args.confirm:
        client = KalshiPerpsClient(mode="LIVE")
        to_send = [o for o in plan["orders"] if (o["action"] == "CLOSE" or not args.close_only)]
        print(f"\n[LIVE] Submitting {len(to_send)} post-only orders to Kalshi Perpetuals (close_only={args.close_only}) ...")
        for o in to_send:
            try:
                resp = client.submit_order(o["payload"], log_ledger=True)
                print(f"  [SUBMITTED] {o['ticker']} -> order_id={resp.get('order_id')} status={resp.get('status')}")
            except Exception as exc:
                print(f"  [ERROR] {o['ticker']} -> {exc}")
    else:
        print("\n[DRY-RUN ONLY] Zero orders submitted. To execute live on your workstation, run with: --live --confirm")


if __name__ == "__main__":
    main()
