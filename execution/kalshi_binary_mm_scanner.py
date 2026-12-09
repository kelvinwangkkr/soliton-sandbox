#!/usr/bin/env python3
"""Scan Live Kalshi Binary Prediction Markets for High-EV Wide-Spread Market-Making Candidates ($0 Public API).

Unlike Kalshi Perps (0.3-3.0 bp HFT spreads), binary prediction markets often trade 2-8 cents wide
(200-800+ bps) with meaningful volume and active two-sided flow. This scanner scores every open
liquid binary market by:
  - Mid-probability zone (0.20 <= mid <= 0.80, avoiding near-0/1 binary pin/jump risk)
  - Spread width (2 to 10 cents wide — wide enough to beat maker fees + adverse selection)
  - 24h volume & open interest (enough flow to actually get two-sided fills)
  - Time to close (>= 24h away so we avoid imminent binary settlement gamma)
Saves top candidates to gitignored work/results/kalshi_binary_mm_scan.json.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "work/results/kalshi_binary_mm_scan.json"
PROD_API = "https://api.elections.kalshi.com/trade-api/v2"


def _get_json(path: str) -> dict[str, Any]:
    req = urllib.request.Request(PROD_API + path, headers={"User-Agent": "SOLITON-BINMM/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def scan_binary_markets(max_pages: int = 8) -> list[dict[str, Any]]:
    now = dt.datetime.now(dt.timezone.utc)
    candidates: list[dict[str, Any]] = []
    cursor = ""
    total_seen = 0

    for _ in range(max_pages):
        q = {"status": "open", "with_nested_markets": "true", "limit": 100}
        if cursor:
            q["cursor"] = cursor
        data = _get_json("/events?" + urllib.parse.urlencode(q))
        events = data.get("events", [])
        if not events:
            break
        mkts = []
        for ev in events:
            et = str(ev.get("event_ticker") or "")
            if et.startswith("KXMVE") or "PARLAY" in et:
                continue
            for m in ev.get("markets", []):
                m["_event_cat"] = ev.get("category", "")
                mkts.append(m)
        total_seen += len(mkts)
        for m in mkts:
            # Kalshi binary API exposes yes_bid_dollars/yes_ask_dollars or yes_bid/yes_ask (cents)
            yb = m.get("yes_bid_dollars")
            ya = m.get("yes_ask_dollars")
            if yb is not None and ya is not None:
                bid = float(yb)
                ask = float(ya)
            else:
                bid = float(m.get("yes_bid") or 0) / 100.0
                ask = float(m.get("yes_ask") or 0) / 100.0

            vol24 = float(m.get("volume_24h") or m.get("volume_24h_fp") or 0.0)
            oi = float(m.get("open_interest") or m.get("open_interest_fp") or 0.0)
            if not (0.18 <= bid < ask <= 0.82):
                continue
            spread_c = round((ask - bid) * 100.0, 2)
            if not (2.0 <= spread_c <= 12.0):
                continue
            if vol24 < 500:
                continue

            close_str = m.get("close_time") or m.get("expiration_time") or ""
            hrs_left = 999.0
            if close_str:
                try:
                    ct = dt.datetime.fromisoformat(close_str.replace("Z", "+00:00"))
                    hrs_left = (ct - now).total_seconds() / 3600.0
                except Exception:
                    pass
            if hrs_left < 24.0:
                continue

            mid = 0.5 * (bid + ask)
            # Kalshi binary maker fee formula: ~0.0175 * p * (1-p) per contract (or 0 on many series)
            est_maker_fee_c = round(1.75 * mid * (1.0 - mid), 3)
            # Rough edge score: (half-spread - est_maker_fee) * sqrt(vol24)
            net_half_c = 0.5 * spread_c - est_maker_fee_c
            if net_half_c <= 0.3:
                continue
            score = net_half_c * (vol24 ** 0.5)

            candidates.append({
                "ticker": m.get("ticker"),
                "event_ticker": m.get("event_ticker"),
                "title": (m.get("title") or m.get("subtitle") or "")[:90],
                "yes_bid": round(bid, 3),
                "yes_ask": round(ask, 3),
                "mid": round(mid, 3),
                "spread_cents": spread_c,
                "est_maker_fee_cents": est_maker_fee_c,
                "net_half_spread_cents": round(net_half_c, 2),
                "vol_24h_contracts": int(vol24),
                "oi_contracts": int(oi),
                "hours_to_close": round(hrs_left, 1),
                "mm_ev_score": round(score, 1),
            })

        cursor = data.get("cursor") or ""
        if not cursor:
            break

    candidates.sort(key=lambda x: x["mm_ev_score"], reverse=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"scanned_total": total_seen, "n_candidates": len(candidates), "top_30": candidates[:30]}, indent=2), encoding="utf-8")
    print(f"Scanned {total_seen} live Kalshi binary markets -> {len(candidates)} wide-spread MM candidates (>=2c, >=500 vol24, >=24h left):")
    for c in candidates[:15]:
        print(
            f"  {c['ticker']:32s} | {c['yes_bid']:.2f}/{c['yes_ask']:.2f} ({c['spread_cents']:4.1f}c, net_half={c['net_half_spread_cents']:+.2f}c) | "
            f"vol24={c['vol_24h_contracts']:7,d} | {c['hours_to_close']:6.0f}h | {c['title']}"
        )
    return candidates


if __name__ == "__main__":
    scan_binary_markets()
