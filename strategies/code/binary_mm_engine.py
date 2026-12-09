#!/usr/bin/env python3
"""Binary Prediction Market Avellaneda-Stoikov & GLFT Market-Making Engine (Kalshi Binary + Polymarket Spec).

Implements all 5 components of the binary prediction-market A-S formulation:
  1. Reservation Price  : r = s - q * gamma * sigma^2 * tau  (q = Q_YES - Q_NO, merged pairs drop out)
  2. Optimal Spread     : delta = gamma * sigma^2 * tau + (2/gamma) * ln(1 + gamma / k)
                          with empirical fill-intensity calibration lambda(d) = A * exp(-k * d)
  3. Conservative Snapping: bid = floor_tick(r - delta/2), ask = ceil_tick(r + delta/2)
                          (handles 1c grid and 0.1c near 0.04 / 0.96 boundary)
  4. Binary Resolution Risk Budget: Q_max(p) = min(hard_cap, risk_budget / sqrt(p * (1 - p)))
                          plus mirror-book mapping (Ask YES @ p == Bid NO @ 1-p)
  5. Queue-Preserving Requote Loop: only cancels/replaces when snapped tick changes + news/jump pull.

Includes `--scan-kalshi-binaries` to scan live Kalshi binary event markets (/trade-api/v2/markets)
for optimal 2c-8c spread + active volume MM candidates ($0 public read-only API).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
KALSHI_EVENT_API = "https://api.elections.kalshi.com/trade-api/v2"


@dataclass(frozen=True)
class BinaryMMParams:
    gamma: float = 0.10          # risk aversion
    sigma_per_sqrt_min: float = 0.005  # $ volatility per sqrt(minute), e.g., 0.5c = 0.005
    tau_minutes: float = 10.0    # expected inventory holding horizon (minutes), NOT time to resolution
    kappa: float = 150.0         # order-arrival decay lambda(d) = A * exp(-k * d)
    risk_budget_usd: float = 25.0  # $ std tolerated at resolution (scaled for $100 starter bankroll)
    hard_q_cap: float = 100.0    # hard cap near p=0.05/0.95 edges where tail loss is lopsided
    min_edge_cents: float = 1.0  # minimum 1c spread floor


def net_inventory(yes_shares: float, no_shares: float) -> float:
    """Merged YES + NO pairs cancel out to $1.00 and drop out of net directional risk q."""
    return float(yes_shares - no_shares)


def reservation_price(mid: float, q: float, params: BinaryMMParams) -> float:
    return float(mid - q * params.gamma * (params.sigma_per_sqrt_min ** 2) * params.tau_minutes)


def optimal_spread(params: BinaryMMParams) -> float:
    risk_term = params.gamma * (params.sigma_per_sqrt_min ** 2) * params.tau_minutes
    fill_term = (2.0 / max(params.gamma, 1e-6)) * math.log(1.0 + params.gamma / max(params.kappa, 1e-6))
    return max(risk_term + fill_term, params.min_edge_cents / 100.0)


def max_binary_inventory(p: float, params: BinaryMMParams) -> float:
    """Largest |q| whose binary resolution P&L std |q|*sqrt(p*(1-p)) fits risk_budget_usd, capped at edges."""
    p_c = min(max(p, 0.02), 0.98)
    raw = params.risk_budget_usd / math.sqrt(p_c * (1.0 - p_c))
    return min(raw, params.hard_q_cap)


def snap_binary_quotes(
    mid: float,
    q: float,
    params: BinaryMMParams,
    tick: float | None = None,
) -> dict[str, Any]:
    """Compute conservative snapped YES bid/ask and mirrored NO bid/ask on binary grid."""
    if tick is None:
        tick = 0.001 if (mid <= 0.04 or mid >= 0.96) else 0.01

    r = reservation_price(mid, q, params)
    delta = optimal_spread(params)
    half = 0.5 * delta

    bid = math.floor((r - half) / tick + 1e-9) * tick
    ask = math.ceil((r + half) / tick - 1e-9) * tick
    bid = round(min(max(bid, tick), 1.0 - 2 * tick), 4)
    ask = round(min(max(ask, bid + tick), 1.0 - tick), 4)

    q_lim = max_binary_inventory(mid, params)
    quote_bid = bid if q < q_lim else None
    quote_ask = ask if q > -q_lim else None

    return {
        "mid": round(mid, 4),
        "q_net_yes": q,
        "q_limit": round(q_lim, 1),
        "reservation": round(r, 4),
        "total_spread_usd": round(delta, 4),
        "yes_bid": quote_bid,
        "yes_ask": quote_ask,
        # Mirror book equivalences: Ask YES @ p == Bid NO @ (1 - p); Bid YES @ p == Ask NO @ (1 - p)
        "mirror_no_bid": round(1.0 - quote_ask, 4) if quote_ask is not None else None,
        "mirror_no_ask": round(1.0 - quote_bid, 4) if quote_bid is not None else None,
    }


def fit_kappa_from_fills(distances_usd: list[float], fill_rates_per_min: list[float]) -> float:
    """Estimate empirical fill-intensity decay k in lambda(d) = A * exp(-k * d) via log-linear OLS."""
    d = np.array(distances_usd, dtype=float)
    lam = np.array(fill_rates_per_min, dtype=float)
    ok = np.isfinite(d) & np.isfinite(lam) & (lam > 0)
    if np.sum(ok) < 2:
        return 150.0
    x = d[ok]
    y = np.log(lam[ok])
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    if denom < 1e-12:
        return 150.0
    slope = float(np.dot(xc, y - np.mean(y)) / denom)
    return round(float(np.clip(-slope, 10.0, 2000.0)), 2)


class QueuePreservingRequoter:
    """Prevents queue-priority loss and rate-limit burn by requoting ONLY on snapped-tick changes."""

    def __init__(self) -> None:
        self.live: dict[str, tuple[float, str]] = {}  # side -> (price, order_id)
        self.api_calls = 0
        self.skips_same_tick = 0

    def update(self, side: str, new_price: float | None) -> str:
        old = self.live.get(side)
        if new_price is None:
            if old is not None:
                del self.live[side]
                self.api_calls += 1
                return "CANCEL_AT_INV_WALL"
            return "IDLE"
        if old is not None and abs(old[0] - new_price) < 1e-9:
            self.skips_same_tick += 1
            return "KEEP_QUEUE_SAME_TICK"
        if old is not None:
            self.api_calls += 1  # cancel old
        self.api_calls += 1      # place new post_only
        self.live[side] = (new_price, f"SIM-{side}-{self.api_calls}")
        return "REQUOTED"


def scan_kalshi_binary_candidates(limit: int = 200) -> list[dict[str, Any]]:
    """Scan live Kalshi binary event markets for optimal 2c-8c spread + active volume MM targets."""
    req = urllib.request.Request(
        f"{KALSHI_EVENT_API}/markets?status=open&limit={limit}",
        headers={"User-Agent": "SOLITON-BIN-MM/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        mkts = json.loads(resp.read().decode("utf-8", errors="replace")).get("markets", [])

    cands = []
    for m in mkts:
        # Kalshi v2 returns cents (yes_bid/yes_ask) or dollars (yes_bid_dollars/yes_ask_dollars)
        yb = float(m.get("yes_bid_dollars") or (float(m.get("yes_bid") or 0) / 100.0))
        ya = float(m.get("yes_ask_dollars") or (float(m.get("yes_ask") or 0) / 100.0))
        vol24 = float(m.get("volume_24h") or m.get("volume") or 0.0)
        if 0.10 <= yb < ya <= 0.90:
            sp_cents = round((ya - yb) * 100.0, 2)
            if 2.0 <= sp_cents <= 12.0 and vol24 >= 500:
                mid = 0.5 * (yb + ya)
                cands.append(
                    {
                        "ticker": m.get("ticker"),
                        "title": str(m.get("title") or "")[:55],
                        "yes_bid": round(yb, 3),
                        "yes_ask": round(ya, 3),
                        "spread_cents": sp_cents,
                        "spread_bps": round((ya - yb) / mid * 10_000.0, 0),
                        "vol_24h_contracts": int(vol24),
                    }
                )
    cands.sort(key=lambda x: x["vol_24h_contracts"], reverse=True)
    return cands


def run_self_test() -> dict[str, Any]:
    # Verify exact numerical examples from the Avellaneda-Stoikov binary spec
    p_spec = BinaryMMParams(gamma=0.1, sigma_per_sqrt_min=0.005, tau_minutes=10.0, kappa=150.0, risk_budget_usd=600.0, hard_q_cap=2000.0)
    p_wall = BinaryMMParams(gamma=0.1, sigma_per_sqrt_min=0.005, tau_minutes=10.0, kappa=150.0, risk_budget_usd=300.0, hard_q_cap=2000.0)
    q_long = snap_binary_quotes(0.50, +1000.0, p_spec, tick=0.01)
    q_walled = snap_binary_quotes(0.50, +1000.0, p_wall, tick=0.01)  # 1000 > 600 -> pulls bid!
    q_flat = snap_binary_quotes(0.50, 0.0, p_spec, tick=0.01)
    k_est = fit_kappa_from_fills([0.005, 0.010, 0.015], [10.0, 4.7237, 2.2313])  # exact exp(-150*d)
    rq = QueuePreservingRequoter()
    a1 = rq.update("BUY", 0.49)
    a2 = rq.update("BUY", 0.49)  # same tick -> skip!
    return {
        "spec_long1000_r_0475": abs(q_long["reservation"] - 0.475) < 1e-6,
        "spec_long1000_quotes_46_49": (q_long["yes_bid"] == 0.46) and (q_long["yes_ask"] == 0.49),
        "spec_inv_wall_pulls_bid": (q_walled["yes_bid"] is None) and (q_walled["yes_ask"] == 0.49),
        "spec_flat_quotes_49_51": (q_flat["yes_bid"] == 0.49) and (q_flat["yes_ask"] == 0.51),
        "spec_qmax_600_at_050": abs(max_binary_inventory(0.50, p_wall) - 600.0) < 0.1,
        "kappa_ols_fit_exact": abs(k_est - 150.0) < 1.0,
        "queue_preserving_skip_ok": (a1 == "REQUOTED") and (a2 == "KEEP_QUEUE_SAME_TICK") and (rq.skips_same_tick == 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Binary Prediction Market Avellaneda-Stoikov MM Engine.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--scan-kalshi-binaries", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        res = run_self_test()
        print(f"[BINARY A-S SELF-TEST] {res}")
        return 0 if all(res.values()) else 1

    if args.scan_kalshi_binaries:
        cands = scan_kalshi_binary_candidates(limit=300)
        print(f"=== LIVE KALSHI BINARY EVENT MM CANDIDATES (2c-12c spread, >=500 vol): {len(cands)} found ===")
        p100 = BinaryMMParams(risk_budget_usd=25.0, hard_q_cap=80.0)
        for c in cands[:12]:
            q = snap_binary_quotes(0.5 * (c["yes_bid"] + c["yes_ask"]), 0.0, p100)
            print(
                f"  {c['ticker']:28s} | {c['yes_bid']:.2f}/{c['yes_ask']:.2f} ({c['spread_cents']:4.1f}c = {c['spread_bps']:4.0f}bp) | "
                f"vol={c['vol_24h_contracts']:7d} | A-S flat={q['yes_bid']}/{q['yes_ask']} | {c['title']}"
            )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
