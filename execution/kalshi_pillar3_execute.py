#!/usr/bin/env python3
"""Guarded Live Executor for Pillar 3 Triple-Confirmed Thematic Catalyst Pairs on Kalshi Perps.

Executes beta-neutral LONG vs SHORT catalyst pairs strictly under E4.2/E4.3 hard rails:
  - Spread guard: ALL legs must have live spread <= 15 bps (aborts pair if any leg is wide/illiquid).
  - Symmetric dollar-neutral sizing clearing every leg's minimum_quantity.
  - Strict post_only=True (2.0 bps maker fee), per-leg cap <= $25, available margin check.
  - Logs every submitted order to work/ledger.db and saves trade receipt to work/results/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.kalshi_perps_client import KalshiPerpsClient, build_margin_order_payload  # noqa: E402

OUT_RECEIPT = ROOT / "work/results/kalshi_pillar3_live_trades.json"


def execute_catalyst_pair(
    *,
    theme_name: str,
    longs: list[str],
    shorts: list[str],
    per_leg_usd: float = 15.0,
    max_spread_bps: float = 15.0,
    max_order_usd: float = 25.0,
    live: bool = False,
    confirm: bool = False,
) -> dict[str, Any]:
    client = KalshiPerpsClient(mode="LIVE")
    bal = client._request("GET", "/margin/balance?compute_available_balance=true", auth=True)
    sub = bal["subaccount_balances"][0] if bal.get("subaccount_balances") else {}
    avail = float(sub.get("available_balance") or 0.0)
    equity = float(sub.get("account_equity") or 0.0)

    legs_spec = [(t.upper(), "buy") for t in longs] + [(t.upper(), "sell") for t in shorts]
    staged = []
    min_needed = per_leg_usd

    # Pre-flight all legs BEFORE submitting a single order so pair stays 100% symmetric
    mkts = {}
    for tkr, side in legs_spec:
        m = client.get_market(tkr)
        mkts[tkr] = m
        bid, ask = float(m.get("bid") or 0.0), float(m.get("ask") or 0.0)
        mid = 0.5 * (bid + ask) if (bid > 0 and ask >= bid) else 0.0
        sp_bps = ((ask - bid) / mid * 10_000.0) if mid > 0 else 99999.0
        min_not = float(m.get("minimum_quantity") or 1.0) * mid
        print(f"  PRE-FLIGHT {side.upper():4s} {tkr:12s} | {bid:.4f}/{ask:.4f} | sp={sp_bps:5.1f} bps | min=${min_not:5.2f}")
        if sp_bps > max_spread_bps:
            raise RuntimeError(f"ABORTED: {tkr} live spread {sp_bps:.1f} bps > {max_spread_bps} bps")
        if min_not > max_order_usd:
            raise RuntimeError(f"ABORTED: {tkr} min_notional ${min_not:.2f} > cap ${max_order_usd:.2f}")
        min_needed = max(min_needed, min_not * 1.03)

    eff_leg_usd = round(min(min_needed, max_order_usd), 2)
    est_gross = eff_leg_usd * len(legs_spec)
    est_margin = est_gross / 4.5
    if est_margin > avail * 0.65:
        raise RuntimeError(f"ABORTED: est margin ${est_margin:.2f} > 65% of available ${avail:.2f}")

    print(f"\n=== PILLAR 3 PAIR: {theme_name} (Equity=${equity:.2f}, Avail=${avail:.2f}, Leg=${eff_leg_usd:.2f}, Gross=${est_gross:.2f}) ===")
    for tkr, side in legs_spec:
        ok, reason, payload = build_margin_order_payload(
            market=mkts[tkr],
            side=side,
            notional_usd=eff_leg_usd,
            post_only=True,
            max_order_usd=max_order_usd,
            max_spread_bps=max_spread_bps,
        )
        if not ok:
            raise RuntimeError(f"ABORTED payload guard on {tkr}: {reason}")
        staged.append({"ticker": tkr, "side": side, "payload": payload, "reason": reason})
        print(f"  STAGED {side.upper():4s} {tkr:12s} | qty={payload['count']} @ {payload['price']} ({reason})")

    results = []
    if live and confirm:
        print("\n[LIVE] Submitting post-only catalyst pair orders ...")
        for item in staged:
            try:
                resp = client.submit_order(item["payload"], log_ledger=True)
                rec = {"ticker": item["ticker"], "side": item["side"], "order_id": resp.get("order_id"), "qty": item["payload"]["count"], "price": item["payload"]["price"]}
            except Exception as exc:
                rec = {"ticker": item["ticker"], "side": item["side"], "error": str(exc)[:200]}
            print(" ", rec)
            results.append(rec)

    receipt = {
        "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "theme": theme_name,
        "mode": "LIVE" if (live and confirm) else "DRY_RUN",
        "per_leg_usd": eff_leg_usd,
        "gross_usd": est_gross,
        "orders": results if results else staged,
    }
    OUT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--theme", default="AI_Cyber_vs_Legacy_Semis")
    p.add_argument("--longs", nargs="+", default=["KXCRWDPERP", "KXPANWPERP"])
    p.add_argument("--shorts", nargs="+", default=["KXAMATPERP", "KXLRCXPERP"])
    p.add_argument("--per-leg-usd", type=float, default=15.0)
    p.add_argument("--live", action="store_true")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    execute_catalyst_pair(
        theme_name=args.theme,
        longs=args.longs,
        shorts=args.shorts,
        per_leg_usd=args.per_leg_usd,
        live=args.live,
        confirm=args.confirm,
    )


if __name__ == "__main__":
    main()
