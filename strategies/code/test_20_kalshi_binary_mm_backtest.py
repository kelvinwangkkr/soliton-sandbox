#!/usr/bin/env python3
"""Pillar 2 Backtest: Real Historical Trade-by-Trade Walk-Forward Audit of Binary Prediction Market MM.

Pulls real historical prints from Kalshi's $0 public API (/markets/trades) for the top wide-spread
non-parlay binary markets discovered by execution/kalshi_binary_mm_scanner.py, then runs a strict
60% IS -> 40% untouched OOS walk-forward backtest of `binary_mm_engine.py` (logit/Avellaneda-Stoikov)
under exact Kalshi binary maker fees (0.0175 * p * (1 - p)) and conservative taker-side fill rules.

Two-stage CLI:
  --pull : Pulls up to 5,000 historical trades per candidate into work/data_raw/kalshi_binary_trades/
  --run  : Runs strict IS->OOS walk-forward backtest & writes work/results/kalshi_binary_mm_backtest.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strategies/code"))

from binary_mm_engine import BinaryMMParams, snap_binary_quotes  # noqa: E402

SCAN_JSON = ROOT / "work/results/kalshi_binary_mm_scan.json"
RAW_DIR = ROOT / "work/data_raw/kalshi_binary_trades"
OUT_JSON = ROOT / "work/results/kalshi_binary_mm_backtest.json"
PROD_API = "https://api.elections.kalshi.com/trade-api/v2"


def _get_json(path: str) -> dict[str, Any]:
    req = urllib.request.Request(PROD_API + path, headers={"User-Agent": "SOLITON-BINMM/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def pull_binary_trades(max_pages: int = 8) -> list[str]:
    if not SCAN_JSON.exists():
        raise FileNotFoundError(f"Missing {SCAN_JSON}; run execution/kalshi_binary_mm_scanner.py first.")
    scan = json.loads(SCAN_JSON.read_text(encoding="utf-8"))
    cands = scan.get("top_30", [])[:8]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pulled = []
    for c in cands:
        tkr = c["ticker"]
        all_trades: list[dict[str, Any]] = []
        cursor = ""
        for _ in range(max_pages):
            q = {"ticker": tkr, "limit": 500}
            if cursor:
                q["cursor"] = cursor
            try:
                d = _get_json("/markets/trades?" + urllib.parse.urlencode(q))
            except Exception as exc:
                print(f"  [WARN] {tkr}: {exc}")
                break
            batch = d.get("trades", [])
            if not batch:
                break
            all_trades.extend(batch)
            cursor = d.get("cursor") or ""
            if not cursor or len(batch) < 500:
                break
            time.sleep(0.10)
        # Sort oldest -> newest strictly
        all_trades.sort(key=lambda x: str(x.get("created_time", "")))
        (RAW_DIR / f"{tkr}.json").write_text(
            json.dumps({"ticker": tkr, "meta": c, "n_trades": len(all_trades), "trades": all_trades}),
            encoding="utf-8",
        )
        print(f"  {tkr:32s}: {len(all_trades):5d} historical prints saved")
        if len(all_trades) >= 40:
            pulled.append(tkr)
    return pulled


def sim_binary_trades(
    trades: list[dict[str, Any]],
    *,
    start_i: int,
    end_i: int,
    params: BinaryMMParams,
    quote_qty: int = 5,
    maker_fee_mult: float = 0.0175,
    strict_taker_side: bool = True,
) -> dict[str, Any]:
    """Trade-by-trade conservative passive binary MM simulator (strictly causal).

    At trade i, quotes (bid, ask) are computed strictly from trailing prints [.. i-1] (ewma fair mid + sigma).
    Fill rules on trade i (price p_i in dollars [0.01..0.99], taker_side in {'yes','no'}):
      - Our passive YES bid @ b fills ONLY IF p_i <= b (and if strict_taker_side: taker sold YES / bought NO,
        OR trade strictly crossed below b by >= 1 cent).
      - Our passive YES ask @ a fills ONLY IF p_i >= a (and if strict_taker_side: taker bought YES,
        OR trade strictly crossed above a by >= 1 cent).
    """
    if end_i - start_i < 20:
        return {"net_pnl_usd": 0.0, "gross_pnl_usd": 0.0, "fees_usd": 0.0, "n_fills": 0, "cents_per_fill": 0.0, "max_dd_usd": 0.0}

    # Parse clean price array in dollars
    px_all = []
    ts_all = []
    side_all = []
    for tr in trades:
        yp = tr.get("yes_price_dollars")
        if yp is not None:
            p = float(yp)
        else:
            p = float(tr.get("yes_price") or 0) / 100.0
        if not (0.01 <= p <= 0.99):
            continue
        px_all.append(p)
        side_all.append(str(tr.get("taker_side") or "").lower())
        ts_str = str(tr.get("created_time") or "")
        try:
            t_sec = dt.datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
        except Exception:
            t_sec = float(len(px_all) * 60)
        ts_all.append(t_sec)

    if len(px_all) <= end_i:
        end_i = len(px_all)
    if end_i - start_i < 15:
        return {"net_pnl_usd": 0.0, "gross_pnl_usd": 0.0, "fees_usd": 0.0, "n_fills": 0, "cents_per_fill": 0.0, "max_dd_usd": 0.0}

    # Causal EWMA fair price & rolling vol estimated strictly up to i-1
    ewma_mid = px_all[max(0, start_i - 1)]
    cash = 0.0
    inv_q = 0.0  # net YES contracts (+ long YES, - short YES / long NO)
    fees = 0.0
    n_fills = 0
    eq_curve = [0.0]

    for i in range(start_i, end_i):
        # Estimate recent local sigma strictly from [i-20 : i]
        win = px_all[max(0, i - 20) : i]
        if len(win) >= 5:
            diffs = np.diff(win)
            sig = max(0.003, min(0.05, float(np.std(diffs))))
        else:
            sig = params.sigma_per_sqrt_min

        step_p = BinaryMMParams(
            gamma=params.gamma,
            sigma_per_sqrt_min=sig,
            tau_minutes=params.tau_minutes,
            kappa=params.kappa,
            risk_budget_usd=params.risk_budget_usd,
            hard_q_cap=params.hard_q_cap,
            min_edge_cents=params.min_edge_cents,
        )
        q_res = snap_binary_quotes(mid=ewma_mid, q=inv_q, params=step_p, tick=0.01)
        bid_q = q_res["yes_bid"]
        ask_q = q_res["yes_ask"]

        p_now = px_all[i]
        t_side = side_all[i]

        # Check passive fills strictly against trade i
        bid_hit = (
            (bid_q is not None)
            and (p_now <= bid_q + 1e-9)
            and ((not strict_taker_side) or (t_side == "no") or (p_now <= bid_q - 0.01 + 1e-9))
        )
        ask_hit = (
            (ask_q is not None)
            and (p_now >= ask_q - 1e-9)
            and ((not strict_taker_side) or (t_side == "yes") or (p_now >= ask_q + 0.01 - 1e-9))
        )

        if bid_hit and bid_q is not None:
            fill_sz = min(quote_qty, max(1, int(trades[i].get("count") or 1)))
            fee = fill_sz * maker_fee_mult * bid_q * (1.0 - bid_q)
            cash -= fill_sz * bid_q + fee
            inv_q += fill_sz
            fees += fee
            n_fills += 1
        elif ask_hit and ask_q is not None:
            fill_sz = min(quote_qty, max(1, int(trades[i].get("count") or 1)))
            fee = fill_sz * maker_fee_mult * ask_q * (1.0 - ask_q)
            cash += fill_sz * ask_q - fee
            inv_q -= fill_sz
            fees += fee
            n_fills += 1

        # Update causal fair mid AFTER trade i
        ewma_mid = 0.25 * p_now + 0.75 * ewma_mid
        mtm = cash + inv_q * ewma_mid
        eq_curve.append(mtm)

    eq = np.array(eq_curve, dtype=np.float64)
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq - peak))
    net_pnl = float(eq[-1])
    gross_pnl = net_pnl + fees
    cents_per_fill = (net_pnl * 100.0 / max(1, n_fills * quote_qty))
    return {
        "net_pnl_usd": round(net_pnl, 3),
        "gross_pnl_usd": round(gross_pnl, 3),
        "fees_usd": round(fees, 3),
        "n_fills": n_fills,
        "end_inv_contracts": int(inv_q),
        "cents_per_contract_fill": round(cents_per_fill, 2),
        "max_dd_usd": round(mdd, 3),
    }


def run_backtest() -> dict[str, Any]:
    files = sorted(RAW_DIR.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No binary trade files in {RAW_DIR}; run --pull first.")

    # Modest IS parameter grid -> frozen untouched on 40% OOS
    grid = [
        BinaryMMParams(gamma=g, tau_minutes=10.0, kappa=k, risk_budget_usd=6.0, hard_q_cap=15.0, min_edge_cents=me)
        for g in (0.15, 0.40)
        for k in (80.0, 150.0)
        for me in (2.0, 3.0, 4.0)
    ]

    per_mkt = {}
    sum_is, sum_oos, sum_oos_0fee = 0.0, 0.0, 0.0
    pos_oos = 0

    print("=== PILLAR 2: KALSHI WIDE-SPREAD BINARY MM WALK-FORWARD (60% IS -> 40% UNTOUCHED OOS) ===")
    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        tkr = d["ticker"]
        trades = d.get("trades", [])
        n = len(trades)
        if n < 50:
            continue
        split = int(n * 0.60)
        best_p = grid[0]
        best_is = None
        for p in grid:
            res = sim_binary_trades(trades, start_i=20, end_i=split, params=p, quote_qty=5, maker_fee_mult=0.0175)
            if best_is is None or res["net_pnl_usd"] > best_is["net_pnl_usd"]:
                best_is = res
                best_p = p

        oos_fee = sim_binary_trades(trades, start_i=split, end_i=n, params=best_p, quote_qty=5, maker_fee_mult=0.0175)
        oos_0fee = sim_binary_trades(trades, start_i=split, end_i=n, params=best_p, quote_qty=5, maker_fee_mult=0.0)

        sum_is += best_is["net_pnl_usd"]
        sum_oos += oos_fee["net_pnl_usd"]
        sum_oos_0fee += oos_0fee["net_pnl_usd"]
        if oos_fee["net_pnl_usd"] > 0:
            pos_oos += 1

        per_mkt[tkr] = {
            "n_trades": n,
            "is_best_params": {"gamma": best_p.gamma, "kappa": best_p.kappa, "min_edge_cents": best_p.min_edge_cents},
            "is_net": best_is,
            "oos_net_with_fee": oos_fee,
            "oos_net_zero_fee": oos_0fee,
        }
        print(
            f"  {tkr:30s} ({n:4d} tr) | IS={best_is['net_pnl_usd']:+6.2f}$ ({best_is['n_fills']:3d}f) | "
            f"OOS={oos_fee['net_pnl_usd']:+6.2f}$ ({oos_fee['n_fills']:3d}f, DD={oos_fee['max_dd_usd']:+.2f}$) | "
            f"0-Fee OOS={oos_0fee['net_pnl_usd']:+6.2f}$ | cfg=(g={best_p.gamma},me={best_p.min_edge_cents}c)"
        )

    out = {
        "n_markets_tested": len(per_mkt),
        "sum_is_pnl_usd": round(sum_is, 3),
        "sum_oos_pnl_usd": round(sum_oos, 3),
        "sum_oos_zero_fee_usd": round(sum_oos_0fee, 3),
        "profitable_oos_markets": pos_oos,
        "per_market": per_mkt,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nTOTAL ACROSS {len(per_mkt)} WIDE-SPREAD BINARY MARKETS: IS=${sum_is:+.2f} | OOS(w/fee)=${sum_oos:+.2f} ({pos_oos}/{len(per_mkt)} pos) | OOS(0-fee)=${sum_oos_0fee:+.2f}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pull", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.pull:
        pull_binary_trades()
    if args.run:
        run_backtest()


if __name__ == "__main__":
    main()
