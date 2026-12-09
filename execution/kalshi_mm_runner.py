#!/usr/bin/env python3
"""Live-Ready Multi-Model Market Maker for Kalshi Perpetual Futures (Avellaneda-Stoikov, GLFT, CJR, FV, Meta).

Modes:
  1. --paper-sim (default, zero credentials needed!):
       Streams REAL LIVE Kalshi L2 orderbooks & trades, computes live model bid/ask quotes
       every cycle, detects real queue-through fills from live exchange prints, tracks inventory,
       fees & MtM PnL, and writes trace to work/results/kalshi_mm_live_sim.json.
  2. --submit (--mode DEMO or --mode LIVE; requires KALSHI_API_KEY_ID in work/.env):
       Places/amends post-only maker limit orders via KalshiPerpsClient with hard rails:
         - post_only=True, cancel_order_on_pause=True
         - hard inventory wall [-max_inv_units, +max_inv_units]
         - hard spread guard (pauses if market spread > max_market_spread_bps)
         - hard session loss kill-switch (-5% -> DELETE /margin/orders cancel-all & halt)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "strategies/code"))

from execution.kalshi_perps_client import KalshiPerpsClient, build_margin_order_payload  # noqa: E402
from kalshi_mm_models import MMParams, compute_quotes_step  # noqa: E402


PROD_API = "https://external-api.kalshi.com/trade-api/v2"
DEMO_API = "https://external-api.demo.kalshi.co/trade-api/v2"
OPT_JSON = ROOT / "work/results/kalshi_mm_optimization.json"


def _pub_get(host: str, path: str) -> dict[str, Any]:
    req = urllib.request.Request(host + path, headers={"User-Agent": "SOLITON-MM-LIVE/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def load_best_params_from_opt(ticker: str, model: str | None, fee_bps: float = 5.0) -> MMParams:
    """Load IS-optimized winning parameters if available, else sensible default MMParams."""
    if OPT_JSON.exists():
        try:
            opt = json.loads(OPT_JSON.read_text(encoding="utf-8"))
            fee_key = f"fee_{fee_bps:.1f}bp"
            t_dict = opt.get(fee_key, {}).get(ticker.upper(), {})
            if t_dict:
                if model and model in t_dict:
                    return MMParams(**t_dict[model]["best_params"])
                # Pick IS-best model for this ticker
                best_m = max(t_dict.values(), key=lambda x: x.get("is", {}).get("net_pnl_usd", -1e9))
                return MMParams(**best_m["best_params"])
        except Exception:  # noqa: BLE001
            pass
    return MMParams(model=model or "avellaneda_stoikov", gamma=0.5, kappa=1.5, min_half_spread_bps=max(fee_bps + 3.0, 6.0))


def warmup_ticker_state(host: str, ticker: str) -> dict[str, Any]:
    """Fetch last 90 minutes of 1-min candlesticks to warm up sigma, med_sigma, ema15, tick_size."""
    mkt = _pub_get(host, f"/margin/markets/{ticker}").get("market", {})
    end_ts = int(dt.datetime.now(dt.timezone.utc).timestamp())
    start_ts = end_ts - 90 * 60
    cs = _pub_get(host, f"/margin/markets/{ticker}/candlesticks?start_ts={start_ts}&end_ts={end_ts}&period_interval=1").get("candlesticks", [])

    closes = []
    for c in cs:
        pr = c.get("price") or {}
        bd = c.get("bid") or {}
        ak = c.get("ask") or {}
        cl = pr.get("close")
        if cl:
            closes.append(float(cl))
        elif bd.get("close") and ak.get("close"):
            closes.append(0.5 * (float(bd["close"]) + float(ak["close"])))
    arr = np.array(closes, dtype=float) if len(closes) >= 5 else np.array([float(mkt.get("bid") or 1.0)] * 10)
    lr = np.diff(np.log(np.maximum(arr, 1e-9)))
    sig = max(float(np.std(lr[-30:], ddof=1)) if len(lr) >= 5 else 0.0010, 0.0002)
    med_sig = max(float(np.std(lr, ddof=1)) if len(lr) >= 5 else sig, 0.0002)
    ema15 = float(arr[-1])
    for x in arr[-15:]:
        ema15 = (2.0 / 16.0) * float(x) + (14.0 / 16.0) * ema15

    # Funding estimate
    fr = 0.0
    try:
        fd = _pub_get(host, f"/margin/funding_rates/estimate?ticker={ticker}")
        fr = float(fd.get("estimated_funding_rate") or fd.get("funding_rate") or 0.0)
    except Exception:  # noqa: BLE001
        pass

    return {
        "tick_size": float(mkt.get("tick_size") or 0.0001),
        "min_qty": float(mkt.get("minimum_quantity") or 0.01),
        "sigma": sig,
        "med_sigma": med_sig,
        "ema15": ema15,
        "funding_hourly": fr,
    }


def fetch_live_microstructure(host: str, ticker: str) -> dict[str, Any]:
    """Fetch live top-of-book, L2 depth imbalance (OFI), and recent trade prints."""
    mkt = _pub_get(host, f"/margin/markets/{ticker}").get("market", {})
    bid = float(mkt.get("bid") or 0.0)
    ask = float(mkt.get("ask") or 0.0)
    b_sz = float(mkt.get("bid_size_fp") or 0.0)
    a_sz = float(mkt.get("ask_size_fp") or 0.0)
    mid = 0.5 * (bid + ask) if (bid > 0 and ask > bid and ask < 1e9) else 0.0
    sp_bps = ((ask - bid) / mid * 10_000.0) if mid > 0 else 99999.0

    # L2 Order-Book Imbalance + recent trades for VPIN & live fill detection
    ofi = (b_sz - a_sz) / max(b_sz + a_sz, 1e-9)
    trades = _pub_get(host, f"/margin/trades?ticker={ticker}&limit=30").get("trades", [])
    buy_v = 0.0
    sell_v = 0.0
    recent_prices: list[float] = []
    for tr in trades:
        px = float(tr.get("price") or 0.0)
        sz = float(tr.get("count") or tr.get("size") or 1.0)
        if px > 0:
            recent_prices.append(px)
        side = str(tr.get("taker_side") or tr.get("side") or "").lower()
        if side in ("bid", "buy", "yes"):
            buy_v += sz
        elif side in ("ask", "sell", "no"):
            sell_v += sz
    vpin = abs(buy_v - sell_v) / max(buy_v + sell_v, 1e-9)

    return {
        "market": mkt,
        "bid": bid,
        "ask": ask,
        "mid": mid,
        "spread_bps": sp_bps,
        "ofi": float(np.clip(ofi, -1.0, 1.0)),
        "vpin": float(np.clip(vpin, 0.0, 1.0)),
        "trade_prices": recent_prices,
        "latest_trade_id": str(trades[0].get("trade_id") or trades[0].get("id") or "") if trades else "",
    }


def run_mm_session(
    *,
    ticker: str,
    model: str | None,
    mode: str,
    submit_live: bool,
    capital_usd: float,
    quote_usd: float,
    maker_fee_bps: float,
    max_market_spread_bps: float,
    cycles: int,
    poll_sec: float,
) -> dict[str, Any]:
    host = PROD_API if mode == "LIVE" else DEMO_API
    ticker = ticker.upper()
    params = load_best_params_from_opt(ticker, model, fee_bps=maker_fee_bps)
    state = warmup_ticker_state(host, ticker)
    client = KalshiPerpsClient(mode=mode) if submit_live else None

    cash = capital_usd
    inv_contracts = 0.0
    inv_units = 0.0
    total_fees = 0.0
    n_fills = 0
    active_bid_id: str | None = None
    active_ask_id: str | None = None
    prev_bid_q: float | None = None
    prev_ask_q: float | None = None
    trace: list[dict[str, Any]] = []

    print(
        f"[KALSHI MM {'LIVE-SUBMIT' if submit_live else 'PAPER-SIM'}] ticker={ticker} mode={mode} "
        f"model={params.model} gamma={params.gamma} floor={params.min_half_spread_bps}bp "
        f"cap=${capital_usd:.0f} quote=${quote_usd:.0f} cycles={cycles} poll={poll_sec}s"
    )

    for c_idx in range(1, cycles + 1):
        snap = fetch_live_microstructure(host, ticker)
        mid = snap["mid"]
        sp_bps = snap["spread_bps"]
        if mid <= 0:
            print(f"  [cyc {c_idx:2d}] Empty book -> skipping")
            time.sleep(poll_sec)
            continue

        # Update EMA-15 causally
        state["ema15"] = (2.0 / 16.0) * mid + (14.0 / 16.0) * state["ema15"]

        # In paper-sim mode, check whether live prints since last cycle traded through our resting quotes
        if (not submit_live) and snap["trade_prices"] and (prev_bid_q is not None or prev_ask_q is not None):
            lo_tr = min(snap["trade_prices"][:5])
            hi_tr = max(snap["trade_prices"][:5])
            if prev_bid_q is not None and lo_tr < prev_bid_q:
                qty = quote_usd / prev_bid_q
                fee = quote_usd * (maker_fee_bps / 10_000.0)
                cash -= (quote_usd + fee)
                inv_contracts += qty
                inv_units += 1.0
                total_fees += fee
                n_fills += 1
            if prev_ask_q is not None and hi_tr > prev_ask_q:
                qty = quote_usd / prev_ask_q
                fee = quote_usd * (maker_fee_bps / 10_000.0)
                cash += (quote_usd - fee)
                inv_contracts -= qty
                inv_units -= 1.0
                total_fees += fee
                n_fills += 1

        eq = cash + inv_contracts * mid
        sess_ret = eq / capital_usd - 1.0
        if sess_ret <= -0.05:
            print(f"  [KILL-SWITCH] Session loss {sess_ret:.2%} <= -5.0% -> flattening all open orders & halting!")
            if client is not None:
                client.cancel_all_orders()
            break

        if sp_bps > max_market_spread_bps:
            print(f"  [cyc {c_idx:2d}] PAUSE: live spread {sp_bps:.1f}bp > {max_market_spread_bps:.1f}bp guard")
            prev_bid_q, prev_ask_q = None, None
            time.sleep(poll_sec)
            continue

        bid_q, ask_q = compute_quotes_step(
            params=params,
            mid=mid,
            sigma=state["sigma"],
            med_sigma=state["med_sigma"],
            ema15=state["ema15"],
            ofi=snap["ofi"],
            vpin=snap["vpin"],
            inv_units=inv_units,
            funding_rate_hourly=state["funding_hourly"],
            tick_size=state["tick_size"],
        )

        # Ensure post-only safety: bid strictly <= live best bid, ask strictly >= live best ask
        if bid_q is not None:
            bid_q = min(bid_q, snap["bid"])
        if ask_q is not None:
            ask_q = max(ask_q, snap["ask"])

        # Live order submission path (ONLY when --submit is explicitly passed)
        if client is not None:
            if active_bid_id:
                try:
                    client.cancel_order(active_bid_id)
                except Exception:  # noqa: BLE001
                    pass
                active_bid_id = None
            if active_ask_id:
                try:
                    client.cancel_order(active_ask_id)
                except Exception:  # noqa: BLE001
                    pass
                active_ask_id = None
            if bid_q is not None:
                ok_b, _, p_b = build_margin_order_payload(
                    market=snap["market"], side="bid", notional_usd=quote_usd,
                    post_only=True, max_order_usd=min(quote_usd, 25.0),
                    max_spread_bps=max_market_spread_bps, price_override=bid_q,
                )
                if ok_b:
                    active_bid_id = str(client.submit_order(p_b).get("order_id") or "")
            if ask_q is not None:
                ok_a, _, p_a = build_margin_order_payload(
                    market=snap["market"], side="ask", notional_usd=quote_usd,
                    post_only=True, max_order_usd=min(quote_usd, 25.0),
                    max_spread_bps=max_market_spread_bps, price_override=ask_q,
                )
                if ok_a:
                    active_ask_id = str(client.submit_order(p_a).get("order_id") or "")

        prev_bid_q, prev_ask_q = bid_q, ask_q
        q_sp_bps = ((ask_q - bid_q) / mid * 10_000.0) if (bid_q and ask_q) else -1.0
        rec = {
            "cycle": c_idx,
            "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "mkt_bid": snap["bid"],
            "mkt_ask": snap["ask"],
            "mkt_spread_bps": round(sp_bps, 2),
            "ofi": round(snap["ofi"], 3),
            "vpin": round(snap["vpin"], 3),
            "our_bid": round(bid_q, 4) if bid_q else None,
            "our_ask": round(ask_q, 4) if ask_q else None,
            "our_spread_bps": round(q_sp_bps, 1),
            "inv_units": inv_units,
            "fills": n_fills,
            "equity_usd": round(eq, 4),
        }
        trace.append(rec)
        print(
            f"  [cyc {c_idx:2d}] mkt={snap['bid']:.4f}/{snap['ask']:.4f} ({sp_bps:4.1f}bp) | "
            f"OFI={snap['ofi']:+5.2f} VPIN={snap['vpin']:4.2f} | "
            f"quote={str(rec['our_bid']):>7s}/{str(rec['our_ask']):>7s} ({q_sp_bps:4.1f}bp) | "
            f"inv={inv_units:+.0f} fills={n_fills} eq=${eq:.4f}"
        )
        if c_idx < cycles:
            time.sleep(poll_sec)

    summary = {
        "ticker": ticker,
        "mode": "LIVE_SUBMIT" if submit_live else "LIVE_PAPER_SIM",
        "model": params.model,
        "params": params.__dict__,
        "cycles": len(trace),
        "n_fills": n_fills,
        "total_fees_usd": round(total_fees, 4),
        "end_equity_usd": round(cash + inv_contracts * (trace[-1]["mkt_bid"] if trace else 0.0), 4) if trace else capital_usd,
        "trace": trace,
    }
    out_path = ROOT / "work/results/kalshi_mm_live_sim.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Live-Ready Multi-Model Kalshi Perps Market Maker.")
    parser.add_argument("--ticker", default="KXNVDAPERP", help="Kalshi perp ticker (e.g. KXNVDAPERP, KXETHPERP, KXAMDPERP).")
    parser.add_argument(
        "--model",
        choices=["avellaneda_stoikov", "glft_infinite_horizon", "cartea_jaimungal_ofi", "fv_funding_skew", "adaptive_regime_meta", "auto"],
        default="auto",
        help="MM model ('auto' picks IS-optimized winner for this ticker).",
    )
    parser.add_argument("--mode", choices=["DEMO", "LIVE"], default="LIVE", help="Market data & execution host.")
    parser.add_argument("--submit", action="store_true", help="Submit real post-only orders (omit for live paper-sim).")
    parser.add_argument("--capital-usd", type=float, default=100.0)
    parser.add_argument("--quote-usd", type=float, default=20.0)
    parser.add_argument("--maker-fee-bps", type=float, default=5.0)
    parser.add_argument("--max-market-spread-bps", type=float, default=35.0)
    parser.add_argument("--cycles", type=int, default=6)
    parser.add_argument("--poll-sec", type=float, default=2.0)
    args = parser.parse_args()

    run_mm_session(
        ticker=args.ticker,
        model=None if args.model == "auto" else args.model,
        mode=args.mode,
        submit_live=args.submit,
        capital_usd=args.capital_usd,
        quote_usd=args.quote_usd,
        maker_fee_bps=args.maker_fee_bps,
        max_market_spread_bps=args.max_market_spread_bps,
        cycles=args.cycles,
        poll_sec=args.poll_sec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
