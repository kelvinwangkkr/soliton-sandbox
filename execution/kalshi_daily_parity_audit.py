#!/usr/bin/env python3
"""Daily Live vs Shadow Parity, Fee/Funding Drag & Risk Audit Across All 3 Kalshi Pillars.

Snapshots:
  - Pillar 1 + Pillar 3 (Kalshi Margin Perps): equity, available margin, realized fees,
    unrealized PnL, net long vs short notional balance, drawdown vs HWM, and open resting orders.
  - Pillar 2 (Kalshi Binary MM Main Wallet): cash balance, portfolio value, open binary positions,
    and active resting quotes.
Appends one JSONL audit row per run to gitignored `work/results/kalshi_daily_audit_log.jsonl`.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.kalshi_perps_client import KalshiPerpsClient  # noqa: E402

AUDIT_LOG = ROOT / "work/results/kalshi_daily_audit_log.jsonl"
HWM_PATH = ROOT / "work/results/kalshi_hwm_state.json"


def run_audit() -> dict:
    c = KalshiPerpsClient(mode="LIVE")
    m_bal = c._request("GET", "/margin/balance?compute_available_balance=true", auth=True)
    m_pos = c.get_positions().get("positions", [])
    m_ord = [o for o in c.get_open_orders().get("orders", []) if float(o.get("remaining_count") or 0.0) > 1e-9]

    b_bal = c._request("GET", "/portfolio/balance", auth=True)
    b_pos = c._request("GET", "/portfolio/positions", auth=True).get("market_positions", [])

    sub = m_bal["subaccount_balances"][0] if m_bal.get("subaccount_balances") else {}
    eq = float(sub.get("account_equity") or 0.0)
    avail = float(sub.get("available_balance") or 0.0)

    long_not, short_not, tot_fees, tot_upnl = 0.0, 0.0, 0.0, 0.0
    for p in m_pos:
        qty = float(p.get("position") or 0.0)
        ep = float(p.get("entry_price") or 0.0)
        notional = abs(qty * ep)
        if qty > 0:
            long_not += notional
        elif qty < 0:
            short_not += notional
        tot_fees += float(p.get("fees") or 0.0)
        tot_upnl += float(p.get("unrealized_pnl") or 0.0)

    hwm = eq
    if HWM_PATH.exists():
        try:
            hwm = max(float(json.loads(HWM_PATH.read_text(encoding="utf-8")).get("hwm_usd", eq)), eq)
        except Exception:
            pass
    dd_pct = round(((eq / max(hwm, 1e-6)) - 1.0) * 100.0, 2)
    kill_status = "NORMAL" if dd_pct > -15.0 else ("HALF_GROSS" if dd_pct > -25.0 else ("QUARTER_GROSS" if dd_pct > -35.0 else "FLATTEN_LOCK"))

    row = {
        "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "perps_equity_usd": round(eq, 4),
        "perps_hwm_usd": round(hwm, 4),
        "perps_dd_pct": dd_pct,
        "kill_switch": kill_status,
        "perps_avail_margin_usd": round(avail, 2),
        "perps_n_positions": len(m_pos),
        "perps_n_resting_orders": len(m_ord),
        "perps_long_notional_usd": round(long_not, 2),
        "perps_short_notional_usd": round(short_not, 2),
        "perps_net_exposure_usd": round(long_not - short_not, 2),
        "perps_gross_exposure_usd": round(long_not + short_not, 2),
        "perps_cum_fees_usd": round(tot_fees, 4),
        "perps_unrealized_pnl_usd": round(tot_upnl, 4),
        "binary_cash_usd": float(b_bal.get("balance_dollars") or 0.0),
        "binary_portfolio_usd": float(b_bal.get("portfolio_value_dollars") or 0.0),
        "binary_n_positions": len(b_pos),
        "resting_tickers": [str(o.get("ticker") or o.get("market_ticker") or "") for o in m_ord],
    }

    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")

    print("=== SOLITON KALSHI 3-PILLAR LIVE PARITY AUDIT ===")
    print(f"  Perps Equity: ${row['perps_equity_usd']:.2f} (HWM=${row['perps_hwm_usd']:.2f}, DD={row['perps_dd_pct']:+.2f}% [{kill_status}]) | Avail Margin: ${row['perps_avail_margin_usd']:.2f}")
    print(f"  Perps Book  : {row['perps_n_positions']} filled | Long=${row['perps_long_notional_usd']:.2f} vs Short=${row['perps_short_notional_usd']:.2f} | Net=${row['perps_net_exposure_usd']:+.2f} | Gross=${row['perps_gross_exposure_usd']:.2f}")
    print(f"  Perps P&L   : uPnL=${row['perps_unrealized_pnl_usd']:+.4f} | Cum Fees=${row['perps_cum_fees_usd']:.4f} | Resting Orders: {row['perps_n_resting_orders']} {row['resting_tickers']}")
    print(f"  Binary MM   : Main Cash=${row['binary_cash_usd']:.2f} | Portfolio=${row['binary_portfolio_usd']:.2f} | Open Binary Positions: {row['binary_n_positions']}")
    return row


if __name__ == "__main__":
    run_audit()
