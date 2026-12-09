#!/usr/bin/env python3
"""Read-only live position, resting-order, fill, and cross-margin health monitor for Kalshi Perpetuals."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.kalshi_perps_client import KalshiPerpsClient  # noqa: E402

OUT_JSON = ROOT / "work/results/kalshi_live_status_latest.json"


def main() -> None:
    c = KalshiPerpsClient(mode="LIVE")
    bal = c._request("GET", "/margin/balance?compute_available_balance=true", auth=True)
    pos = c.get_positions()
    risk = c.get_risk()
    orders = c.get_open_orders()

    sub = bal["subaccount_balances"][0] if bal.get("subaccount_balances") else {}
    print("=== LIVE KALSHI MARGIN HEALTH ===")
    print(
        f"  Equity: ${float(sub.get('account_equity', 0)):.2f} | "
        f"Available: ${float(sub.get('available_balance', 0)):.2f} | "
        f"InitMargin: ${float(sub.get('initial_margin', 0)):.2f} | "
        f"MaintMargin: ${float(sub.get('maintenance_margin', 0)):.2f} | "
        f"RestingMargin: ${float(sub.get('resting_orders_margin', 0)):.2f}"
    )

    pos_list = pos.get("positions", [])
    print(f"\n=== FILLED OPEN POSITIONS ({len(pos_list)}) ===")
    for p in pos_list:
        tkr = str(p.get("ticker") or p.get("market_ticker") or p.get("symbol") or "?")
        print(f"  {tkr:14s} | {json.dumps(p)}")

    ord_list = [o for o in orders.get("orders", []) if float(o.get("remaining_count") or 0.0) > 1e-9]
    print(f"\n=== ACTIVE RESTING ORDERS ({len(ord_list)}) ===")
    for o in ord_list:
        tkr = str(o.get("ticker") or o.get("market_ticker") or "?")
        print(
            f"  {tkr:14s} | {str(o.get('side', '')):4s} | "
            f"rem={o.get('remaining_count')} / init={o.get('initial_count')} @ {o.get('price')} | status={o.get('status')}"
        )

    OUT_JSON.write_text(
        json.dumps({"balance": bal, "positions": pos, "risk": risk, "orders": orders}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
