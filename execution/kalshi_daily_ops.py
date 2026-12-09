#!/usr/bin/env python3
"""Unified Weekday 09:45 ET Operations Orchestrator for Kelvin's 3-Pillar Kalshi Account.

Runs all 4 daily institutional operations in one guarded workflow:
  1. 3-Pillar Live Parity, Fee/Funding Drag & Hard Drawdown Kill-Switch Audit
  2. Pillar 2 Wide-Spread Binary MM Fill Check & Queue-Preserving Re-Quote (only during live hours)
  3. Pillar 3 Grok 4.20 Live X/Twitter Catalyst Scan + Open-Pair Invalidation Check
  4. Pillar 1 Bi-Weekly Rebalance Cadence Check (>= 10 trading days since last rebalance -> runs
     inverse-vol `kalshi_autonomous_rebalancer.py` during RTH 09:35-15:50 ET when --live is passed)

Usage:
  work\\.venv\\Scripts\\python.exe execution/kalshi_daily_ops.py --audit-only
  work\\.venv\\Scripts\\python.exe execution/kalshi_daily_ops.py --live --confirm
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.grok_x_catalyst_scanner import scan_live_x_catalysts  # noqa: E402
from execution.kalshi_autonomous_rebalancer import build_rebalance_plan, repeg_unfilled_orders  # noqa: E402
from execution.kalshi_binary_mm_runner import DEFAULT_VERIFIED_MARKETS, compute_and_stage_quotes  # noqa: E402
from execution.kalshi_daily_parity_audit import run_audit  # noqa: E402
from execution.kalshi_perps_client import KalshiPerpsClient  # noqa: E402

ET_TZ = ZoneInfo("America/New_York")
STATE_PATH = ROOT / "work/results/kalshi_daily_ops_state.json"
OUT_REPORT = ROOT / "work/results/kalshi_daily_ops_latest.json"


def _is_rth_window(now_et: dt.datetime) -> bool:
    if now_et.weekday() >= 5:
        return False
    hm = now_et.hour * 60 + now_et.minute
    return 575 <= hm <= 950  # 09:35 .. 15:50 ET


def _load_ops_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    # Seed initial live launch date as 2026-12-09
    return {"last_p1_rebalance_date": "2026-12-09", "p1_rebalance_every_days": 14}


def _trading_days_since(date_str: str, today: dt.date) -> int:
    try:
        start = dt.date.fromisoformat(date_str)
    except Exception:
        return 999
    if today <= start:
        return 0
    cnt = 0
    cur = start + dt.timedelta(days=1)
    while cur <= today:
        if cur.weekday() < 5:
            cnt += 1
        cur += dt.timedelta(days=1)
    return cnt


def run_daily_ops(*, live: bool = False, confirm: bool = False, skip_grok: bool = False) -> dict[str, Any]:
    now_et = dt.datetime.now(ET_TZ)
    in_rth = _is_rth_window(now_et)
    state = _load_ops_state()
    tdays = _trading_days_since(state.get("last_p1_rebalance_date", "2026-12-09"), now_et.date())

    print(f"=== KALSHI DAILY OPS ({now_et.strftime('%Y-%m-%d %H:%M ET')} | RTH={in_rth} | tdays_since_rebal={tdays}) ===")

    # 1. Always run 3-pillar live parity & kill-switch audit
    audit = run_audit()
    kill_status = audit["kill_switch"]

    # 2. Check if any unfilled perps orders need BBO re-pegging during RTH
    repeg_res = []
    if live and confirm and in_rth and audit["perps_n_resting_orders"] > 0 and kill_status != "FLATTEN_LOCK":
        print("\n[OPS] Re-pegging unfilled perps resting orders ...")
        repeg_res = repeg_unfilled_orders(max_spread_bps=15.0, max_order_usd=25.0)

    # 3. Check Pillar 1 bi-weekly rebalance cadence (>= 10 trading days, RTH only, kill-switch not locked)
    p1_action = "HOLD (within 10-trading-day cadence)"
    if tdays >= 10:
        if live and confirm and in_rth and kill_status != "FLATTEN_LOCK":
            print("\n[OPS] Bi-weekly Pillar 1 rebalance due (>= 10 trading days) — executing inverse-vol rebalance ...")
            plan = build_rebalance_plan(gross_lev=2.0, top_k=6, max_spread_bps=15.0, max_order_usd=25.0)
            client = KalshiPerpsClient(mode="LIVE")
            sub_cnt = 0
            for o in plan["orders"]:
                try:
                    client.submit_order(o["payload"], log_ledger=True)
                    sub_cnt += 1
                except Exception as exc:
                    print(f"  [ERR] {o['ticker']}: {exc}")
            state["last_p1_rebalance_date"] = now_et.date().isoformat()
            p1_action = f"REBALANCED_LIVE ({sub_cnt} orders submitted)"
        else:
            p1_action = f"REBALANCE_DUE (skipped: live={live}, in_rth={in_rth}, kill={kill_status})"

    # 4. Pillar 2 Binary MM status & quote refresh (pace 1.5s to stay well under Kalshi rate tokens)
    import time as _t
    _t.sleep(1.5)
    bin_plan = compute_and_stage_quotes(DEFAULT_VERIFIED_MARKETS, quote_qty=5, live=False, confirm=False)

    # 5. Pillar 3 Grok 4.20 Live X Catalyst Scan
    grok_res = {"skipped": True}
    if not skip_grok:
        try:
            grok_res = scan_live_x_catalysts()
        except Exception as exc:
            grok_res = {"error": str(exc)[:200]}

    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")

    report = {
        "ran_at_et": now_et.isoformat(timespec="seconds"),
        "in_rth": in_rth,
        "trading_days_since_p1_rebalance": tdays,
        "p1_action": p1_action,
        "audit": audit,
        "repeg_actions": repeg_res,
        "pillar2_binary_snapshot": bin_plan,
        "pillar3_grok_summary": {
            "model": grok_res.get("model_used"),
            "breaking_macro_risk": (grok_res.get("result") or {}).get("breaking_macro_risk") if isinstance(grok_res.get("result"), dict) else None,
        },
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OPS COMPLETE] P1={p1_action} | KillSwitch={kill_status} | Saved {OUT_REPORT}")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--audit-only", action="store_true", help="Run read-only audit + binary snapshot (no live orders)")
    p.add_argument("--skip-grok", action="store_true", help="Skip Grok API call for fast smoke check")
    p.add_argument("--live", action="store_true")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    do_live = (not args.audit_only) and args.live and args.confirm
    run_daily_ops(live=do_live, confirm=do_live, skip_grok=args.skip_grok)


if __name__ == "__main__":
    main()
