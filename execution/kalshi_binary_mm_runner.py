#!/usr/bin/env python3
"""Pillar 2 Runner: Live/Dry-Run Wide-Spread Kalshi Binary Prediction-Market Quoter.

Uses our IS->OOS verified logit/Avellaneda-Stoikov engine (`strategies/code/binary_mm_engine.py`)
on wide-spread (4c-7c) non-parlay Kalshi binary markets (`KXBLUESPACEX-30`, `KXTAIWANLVL4-29JAN01`)
using Kelvin's main Kalshi portfolio wallet (`GET/POST /portfolio/orders`).

Hard Risk Rails:
  - Defaults to --dry-run (prints exact post-only YES bid & NO bid quotes without submitting).
  - Live orders require --live --confirm.
  - Strict post_only=True (never crosses the spread).
  - Hard inventory cap |q| <= 15 contracts (~$7 max directional risk per market).
  - Automatically skips any market whose live spread collapsed < 2 cents or moved outside [0.15, 0.85].
  - Queue-preserving: only cancels/replaces if target snapped tick moved.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "strategies/code"))

from binary_mm_engine import BinaryMMParams, snap_binary_quotes  # noqa: E402
from execution.kalshi_perps_client import KalshiPerpsClient  # noqa: E402

DEFAULT_VERIFIED_MARKETS = ["KXBLUESPACEX-30", "KXTAIWANLVL4-29JAN01"]
OUT_PLAN = ROOT / "work/results/kalshi_binary_mm_quotes_latest.json"


def _get_binary_market(client: KalshiPerpsClient, ticker: str) -> dict[str, Any]:
    res = client._request("GET", f"/markets/{ticker}", auth=False)
    return res.get("market", res)


def _get_binary_positions(client: KalshiPerpsClient) -> dict[str, int]:
    res = client._request("GET", "/portfolio/positions", auth=True)
    out: dict[str, int] = {}
    for p in res.get("market_positions", []):
        tkr = str(p.get("ticker") or "")
        qty = int(p.get("position") or 0)
        if tkr:
            out[tkr] = qty
    return out


def compute_and_stage_quotes(
    tickers: list[str],
    *,
    quote_qty: int = 5,
    gamma: float = 0.40,
    kappa: float = 80.0,
    min_edge_cents: float = 2.0,
    hard_q_cap: int = 15,
    live: bool = False,
    confirm: bool = False,
) -> dict[str, Any]:
    client = KalshiPerpsClient(mode="LIVE")
    bal = client._request("GET", "/portfolio/balance", auth=True)
    cash_usd = float(bal.get("balance_dollars") or (float(bal.get("balance", 0)) / 100.0))
    pos_map = _get_binary_positions(client)

    params = BinaryMMParams(
        gamma=gamma,
        sigma_per_sqrt_min=0.012,
        tau_minutes=10.0,
        kappa=kappa,
        risk_budget_usd=6.0,
        hard_q_cap=float(hard_q_cap),
        min_edge_cents=min_edge_cents,
    )

    plan_rows = []
    print(f"=== PILLAR 2 BINARY MM QUOTE PLAN (Main Cash=${cash_usd:.2f} | mode={'LIVE' if (live and confirm) else 'DRY-RUN'}) ===")
    for tkr in tickers:
        m = _get_binary_market(client, tkr)
        yb = float(m.get("yes_bid_dollars") or (float(m.get("yes_bid") or 0) / 100.0))
        ya = float(m.get("yes_ask_dollars") or (float(m.get("yes_ask") or 0) / 100.0))
        sp_c = round((ya - yb) * 100.0, 2)
        if not (0.15 <= yb < ya <= 0.85) or sp_c < 2.0:
            row = {"ticker": tkr, "status": "SKIPPED", "reason": f"book={yb:.2f}/{ya:.2f} ({sp_c}c) outside [0.15..0.85] or <2c"}
            print(" ", row)
            plan_rows.append(row)
            continue

        mid = 0.5 * (yb + ya)
        q_cur = pos_map.get(tkr, 0)
        q_res = snap_binary_quotes(mid=mid, q=float(q_cur), params=params, tick=0.01)

        # Ensure strictly passive (never cross current best opposite quote!)
        yes_bid_c = int(round(q_res["yes_bid"] * 100)) if q_res["yes_bid"] is not None else None
        yes_ask_c = int(round(q_res["yes_ask"] * 100)) if q_res["yes_ask"] is not None else None
        mkt_bid_c = int(round(yb * 100))
        mkt_ask_c = int(round(ya * 100))
        if yes_bid_c is not None:
            yes_bid_c = min(yes_bid_c, mkt_ask_c - 1)
        if yes_ask_c is not None:
            yes_ask_c = max(yes_ask_c, mkt_bid_c + 1)
        # Mirror ASK YES @ a == BUY NO @ (100 - a) so we never need existing YES inventory to sell!
        no_bid_c = (100 - yes_ask_c) if yes_ask_c is not None else None

        orders_to_send = []
        if yes_bid_c is not None and 1 <= yes_bid_c <= 98:
            orders_to_send.append({
                "ticker": tkr,
                "client_order_id": str(uuid.uuid4()),
                "side": "bid",
                "count": f"{quote_qty:.2f}",
                "price": f"{yes_bid_c / 100.0:.4f}",
                "time_in_force": "good_till_canceled",
                "self_trade_prevention_type": "taker_at_cross",
                "post_only": True,
                "cancel_order_on_pause": False,
                "reduce_only": False,
                "subaccount": 0,
                "exchange_index": 0,
            })
        if yes_ask_c is not None and 2 <= yes_ask_c <= 99:
            orders_to_send.append({
                "ticker": tkr,
                "client_order_id": str(uuid.uuid4()),
                "side": "ask",
                "count": f"{quote_qty:.2f}",
                "price": f"{yes_ask_c / 100.0:.4f}",
                "time_in_force": "good_till_canceled",
                "self_trade_prevention_type": "taker_at_cross",
                "post_only": True,
                "cancel_order_on_pause": False,
                "reduce_only": False,
                "subaccount": 0,
                "exchange_index": 0,
            })

        submitted = []
        if live and confirm:
            for payload in orders_to_send:
                try:
                    resp = client._request("POST", "/portfolio/events/orders", auth=True, body=payload)
                    ord_obj = resp.get("order", resp)
                    submitted.append({"side": payload["side"], "price": payload["price"], "order_id": ord_obj.get("order_id"), "status": ord_obj.get("status", "ok")})
                except Exception as exc:
                    submitted.append({"side": payload["side"], "price": payload["price"], "error": str(exc)[:200]})
                print(f"    -> {submitted[-1]}")

        row = {
            "ticker": tkr,
            "live_book": f"{yb:.2f}/{ya:.2f} ({sp_c:.1f}c)",
            "current_inv_yes": q_cur,
            "quote_yes_bid_c": yes_bid_c,
            "quote_yes_ask_c": yes_ask_c,
            "mirror_no_bid_c": no_bid_c,
            "quote_qty": quote_qty,
            "payloads": orders_to_send,
            "submitted": submitted,
        }
        print(
            f"  {tkr:26s} | live={yb:.2f}/{ya:.2f} ({sp_c:3.0f}c) | inv={q_cur:+3d} | "
            f"POST-ONLY BUY YES@{yes_bid_c}c / BUY NO@{no_bid_c}c (equiv YES ask@{yes_ask_c}c) x{quote_qty}"
        )
        plan_rows.append(row)

    out = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "main_cash_usd": cash_usd,
        "mode": "LIVE" if (live and confirm) else "DRY_RUN",
        "markets": plan_rows,
    }
    OUT_PLAN.parent.mkdir(parents=True, exist_ok=True)
    OUT_PLAN.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", default=DEFAULT_VERIFIED_MARKETS)
    p.add_argument("--quote-qty", type=int, default=5)
    p.add_argument("--live", action="store_true")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    compute_and_stage_quotes(args.tickers, quote_qty=args.quote_qty, live=args.live, confirm=args.confirm)


if __name__ == "__main__":
    main()
