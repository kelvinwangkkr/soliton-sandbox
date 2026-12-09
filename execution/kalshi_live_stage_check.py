#!/usr/bin/env python3
"""Read-only live pre-trade scanner for Kalshi Perpetuals (balance, risk, live RTH spreads & min notional).

Never places orders. Inspects:
  1. Live funded cross-margin balance & open positions
  2. Live bid/ask, spread (bps), contract_size, minimum_quantity, and exact min USD order size
     for all Kalshi100_PCA_IdioTrend targets (from work/results/kalshi_pca_targets.json)
     and M5b macro perps.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.kalshi_perps_client import KalshiPerpsClient  # noqa: E402

TARGETS_PATH = ROOT / "work/results/kalshi_pca_targets.json"
OUT_STAGE = ROOT / "work/results/kalshi_live_stage_check.json"
MACRO_PERPS = ["KXUS500PERP", "KXUSTECH100PERP", "KXUS2000PERP", "KXGOLDPERP", "KXSILVERPERP", "KXWTIFUTURE"]


def _inspect_ticker(client: KalshiPerpsClient, ticker: str) -> dict:
    try:
        m = client.get_market(ticker)
        bid = float(m.get("bid") or 0.0)
        ask = float(m.get("ask") or 0.0)
        mid = 0.5 * (bid + ask) if (bid > 0 and ask >= bid and ask < 1e9) else 0.0
        sp_bps = ((ask - bid) / mid * 10_000.0) if mid > 0 else 99999.0
        min_qty = float(m.get("minimum_quantity") or 1.0)
        tick = float(m.get("tick_size") or 0.0001)
        lev = float(m.get("leverage_estimate") or 1.0)
        vol24 = float(m.get("volume_24h_notional_value_dollars") or 0.0)
        min_notional = round(min_qty * mid, 4) if mid > 0 else 0.0
        return {
            "ticker": ticker,
            "ok": True,
            "bid": bid,
            "ask": ask,
            "mid": round(mid, 6),
            "spread_bps": round(sp_bps, 2),
            "min_qty": min_qty,
            "min_notional_usd": min_notional,
            "tick_size": tick,
            "leverage": lev,
            "vol_24h_usd": round(vol24, 0),
        }
    except Exception as exc:
        return {"ticker": ticker, "ok": False, "error": str(exc)[:160]}


def main() -> None:
    client = KalshiPerpsClient(mode="LIVE")
    bal = client.get_balance()
    pos = client.get_positions()
    risk = client.get_risk()
    open_orders = client.get_open_orders()

    eq_usd = float(bal["subaccount_balances"][0]["account_equity"]) if bal.get("subaccount_balances") else 0.0
    avail_usd = float(bal["subaccount_balances"][0]["available_balance"]) if bal.get("subaccount_balances") else 0.0

    print(f"=== KALSHI LIVE MARGIN STATUS ===")
    print(f"  Account Equity: ${eq_usd:.2f} | Available Balance: ${avail_usd:.2f} | Open Positions: {len(pos.get('positions', []))} | Open Orders: {len(open_orders.get('orders', []))}")

    pca_targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["targets"] if TARGETS_PATH.exists() else []
    pca_books = []
    print(f"\n=== LIVE RTH ORDER BOOKS: Kalshi100_PCA_IdioTrend ({len(pca_targets)} targets) ===")
    for t in pca_targets:
        info = _inspect_ticker(client, t["kalshi_ticker"])
        info["side"] = t["side"]
        info["score"] = t["composite_score"]
        pca_books.append(info)
        if info["ok"]:
            flag = "OK" if info["spread_bps"] <= 20.0 else "WIDE"
            print(
                f"  {t['side']:5s} {info['ticker']:14s} | bid={info['bid']:8.4f} ask={info['ask']:8.4f} | "
                f"sp={info['spread_bps']:6.1f} bps [{flag:4s}] | min=${info['min_notional_usd']:5.2f} | lev={info['leverage']:.2f}x | vol24=${info['vol_24h_usd']:,.0f}"
            )
        else:
            print(f"  {t['side']:5s} {info['ticker']:14s} | ERR: {info['error']}")

    macro_books = []
    print(f"\n=== LIVE RTH ORDER BOOKS: Macro Perps ===")
    for tkr in MACRO_PERPS:
        info = _inspect_ticker(client, tkr)
        macro_books.append(info)
        if info["ok"]:
            print(
                f"  MACRO {info['ticker']:16s} | bid={info['bid']:8.4f} ask={info['ask']:8.4f} | "
                f"sp={info['spread_bps']:6.1f} bps | min=${info['min_notional_usd']:5.2f} | lev={info['leverage']:.2f}x | vol24=${info['vol_24h_usd']:,.0f}"
            )

    OUT_STAGE.write_text(
        json.dumps(
            {
                "equity_usd": eq_usd,
                "available_usd": avail_usd,
                "balance": bal,
                "positions": pos,
                "risk": risk,
                "open_orders": open_orders,
                "pca_books": pca_books,
                "macro_books": macro_books,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
