#!/usr/bin/env python3
"""Pull Live RTH Kalshi Perpetuals Spreads, Historical 1-Min Candlesticks, Trades & Funding ($0 Public API).

Saves raw data strictly under gitignored work/data_raw/kalshi_mm/ for Market-Making backtests
(Avellaneda-Stoikov, GLFT, Cartea-Jaimungal OFI/VPIN, and Fair-Value/Funding Skew).
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "work/data_raw/kalshi_mm"
PROD_API = "https://external-api.kalshi.com/trade-api/v2"


def _get_json(path: str) -> dict[str, Any]:
    req = urllib.request.Request(PROD_API + path, headers={"User-Agent": "SOLITON-MM/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def scan_live_rth_markets() -> list[dict[str, Any]]:
    data = _get_json("/margin/markets?limit=500")
    mkts = data.get("markets", [])
    rows = []
    for m in mkts:
        bid = float(m.get("bid") or 0.0)
        ask = float(m.get("ask") or 0.0)
        vol = float(m.get("volume_24h_notional_value_dollars") or 0.0)
        oi = float(m.get("open_interest_notional_value_dollars") or 0.0)
        sp_bps = ((ask - bid) / (0.5 * (bid + ask)) * 10_000.0) if (bid > 0 and ask > bid and ask < 1e9) else -1.0
        rows.append(
            {
                "ticker": m["ticker"],
                "asset_class": m.get("asset_class"),
                "bid": bid,
                "ask": ask,
                "mid": round(0.5 * (bid + ask), 6) if (bid > 0 and ask > bid and ask < 1e9) else 0.0,
                "bid_size": float(m.get("bid_size_fp") or 0.0),
                "ask_size": float(m.get("ask_size_fp") or 0.0),
                "spread_bps": round(sp_bps, 2),
                "vol_24h_usd": round(vol, 2),
                "oi_usd": round(oi, 2),
                "tick_size": m.get("tick_size"),
                "min_qty": m.get("minimum_quantity"),
                "contract_size": m.get("contract_size"),
                "leverage": m.get("leverage_estimate"),
            }
        )
    rows.sort(key=lambda x: x["vol_24h_usd"], reverse=True)
    return rows


def fetch_candlesticks(ticker: str, days_back: int = 7, period_interval: int = 1) -> list[dict[str, Any]]:
    end_ts = int(dt.datetime.now(dt.timezone.utc).timestamp())
    start_ts = end_ts - days_back * 86400
    all_candles: list[dict[str, Any]] = []
    # Fetch in 2-day chunks to stay well under per-call candle limits
    chunk_sec = 2 * 86400
    cur = start_ts
    while cur < end_ts:
        nxt = min(cur + chunk_sec, end_ts)
        q = urllib.parse.urlencode({"start_ts": cur, "end_ts": nxt, "period_interval": period_interval})
        try:
            d = _get_json(f"/margin/markets/{ticker}/candlesticks?{q}")
            cs = d.get("candlesticks", [])
            all_candles.extend(cs)
        except urllib.error.HTTPError as e:
            print(f"  [WARN] candlesticks {ticker} HTTP {e.code}")
            break
        cur = nxt
        time.sleep(0.12)
    # Deduplicate by end_period_ts
    seen: dict[int, dict[str, Any]] = {}
    for c in all_candles:
        ts = int(c.get("end_period_ts") or c.get("ts") or 0)
        if ts > 0:
            seen[ts] = c
    return [seen[k] for k in sorted(seen.keys())]


def fetch_recent_trades(ticker: str, max_pages: int = 10) -> list[dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    cursor = ""
    for _ in range(max_pages):
        q = f"ticker={ticker}&limit=1000" + (f"&cursor={urllib.parse.quote(cursor)}" if cursor else "")
        try:
            d = _get_json(f"/margin/trades?{q}")
        except urllib.error.HTTPError:
            break
        batch = d.get("trades", [])
        if not batch:
            break
        trades.extend(batch)
        cursor = d.get("cursor") or ""
        if not cursor:
            break
        time.sleep(0.1)
    return trades


def fetch_funding_history(ticker: str) -> list[dict[str, Any]]:
    try:
        d = _get_json(f"/margin/funding_rates/historical?ticker={ticker}&limit=200")
        return d.get("funding_rates", d.get("rates", []))
    except Exception:  # noqa: BLE001
        return []


def fetch_orderbook(ticker: str) -> dict[str, Any]:
    try:
        return _get_json(f"/margin/markets/{ticker}/orderbook?depth=15")
    except Exception:  # noqa: BLE001
        return {}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rth_rows = scan_live_rth_markets()
    (OUT_DIR / "live_rth_scan.json").write_text(
        json.dumps({"captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "markets": rth_rows}, indent=2),
        encoding="utf-8",
    )

    print("=== LIVE WEDNESDAY RTH KALSHI PERPS SCAN (TOP 15 BY 24H VOLUME) ===")
    for r in rth_rows[:15]:
        print(
            f"  {r['ticker']:16s} ({str(r['asset_class']):8s}) | bid={r['bid']:<8} ask={r['ask']:<8} "
            f"sp={r['spread_bps']:6.1f}bp | 24hVol=${r['vol_24h_usd']:12,.0f} | OI=${r['oi_usd']:10,.0f} | tick={r['tick_size']}"
        )

    # Also print top 10 Equities with active tight-to-medium RTH spreads (best MM opportunity!)
    eq_rth = [r for r in rth_rows if r["asset_class"] == "Equities" and r["spread_bps"] > 0]
    print("\n=== LIVE RTH SINGLE-STOCK EQUITIES (TOP 12 BY 24H VOL) ===")
    for r in eq_rth[:12]:
        print(
            f"  {r['ticker']:16s} | bid={r['bid']:<8} ask={r['ask']:<8} sp={r['spread_bps']:6.1f}bp | "
            f"24hVol=${r['vol_24h_usd']:11,.0f} | OI=${r['oi_usd']:10,.0f} | bSz={r['bid_size']} aSz={r['ask_size']}"
        )

    # Pull 7-day 1-min candlesticks + recent trades + funding + L2 orderbook for 6 diverse liquid targets:
    # 2 crypto (KXBTCPERP, KXETHPERP), 2 equity indices (KXUSTECH100PERP, KXUS500PERP), 2 liquid stocks (KXNVDAPERP, KXAMDPERP)
    targets = ["KXETHPERP", "KXBTCPERP", "KXUSTECH100PERP", "KXUS500PERP", "KXNVDAPERP", "KXAMDPERP", "KXMUPERP", "KXMETAPERP"]
    avail = {r["ticker"] for r in rth_rows}
    targets = [t for t in targets if t in avail]

    print(f"\n=== DOWNLOADING 7-DAY 1-MIN CANDLES + TRADES + FUNDING + L2 BOOK FOR {len(targets)} PERPS ===")
    summary = {}
    for tk in targets:
        candles = fetch_candlesticks(tk, days_back=7, period_interval=1)
        trades = fetch_recent_trades(tk, max_pages=8)
        funding = fetch_funding_history(tk)
        ob = fetch_orderbook(tk)
        payload = {
            "ticker": tk,
            "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "market_meta": next(r for r in rth_rows if r["ticker"] == tk),
            "candlesticks": candles,
            "trades": trades,
            "funding_rates": funding,
            "orderbook": ob,
        }
        (OUT_DIR / f"{tk}.json").write_text(json.dumps(payload), encoding="utf-8")
        summary[tk] = {"candles_1m": len(candles), "trades": len(trades), "funding_obs": len(funding)}
        print(f"  {tk:16s} | 1m_candles={len(candles):5d} | trades={len(trades):5d} | funding={len(funding):4d}")

    (OUT_DIR / "mm_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
