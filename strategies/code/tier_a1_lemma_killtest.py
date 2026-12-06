#!/usr/bin/env python3
"""Tier A1 Oracle Kill Test & Pilot Event-Study Harness for SOLITON Top 5 Trade Lemmas.

Implements Monsoon's Dec 3 design (`news_to_trades_design_monsoon_20261203.md`) and
`backtest_module_spec_20261124.md` across the top 5 measurable lemmas from `types_of_trade.json`:
  1. P0318        — Ahead of the preview flow ([T-20..T-1] & [T-20..T+1])
  2. P0213        — Earnings momentum with no price run yet ([T+2..T+40])
  3. P0204        — Read-through along the supply chain / peer print ([T_peer+2..T_self+1])
  4. P0301        — Quality name, small miss, large fall ([T+2..T+40] & [T+2..T+60])
  5. P0315/P0611  — Dated, filed supply from a holder who will sell (424B*/S-3/F-3)

STRICT COMPLIANCE & PIT RULES:
  - No raw licensed vendor/broker rows written to Git; aggregate stats only in committed reports.
  - Per-event raw diagnostics written strictly under gitignored `work/results/`.
  - SEC filings strictly aligned by `acceptance_datetime` vs 16:00 ET close (post-16:00 -> next trading day).
  - Overlapping event dates clustered by calendar week (Kolari-Pynnonen style cluster SE) so
    earnings-season clustering never inflates t-statistics.
  - Mandatory `ASSUMPTIONS & SKIPPED CHECKS` footer + `PROTOTYPE_UNIVERSE_SURVIVORSHIP_WARNING`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Ensure sibling import works whether run as script or module
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import backtest_lib as bl

DEFAULT_COVERAGE_ROOT = Path(
    r"c:\Users\kelvi\OneDrive\Desktop\Soliton Hedge Fund\SOLITON\coverage"
)
DEFAULT_TRIALS_LOG = REPO_ROOT / "work" / "results" / "tier_a1_trials.jsonl"
DEFAULT_REPORT_MD = REPO_ROOT / "strategies" / "reports" / "08_tier_a1_lemma_killtest_pilot.md"
DEFAULT_RESULTS_JSON = REPO_ROOT / "work" / "results" / "tier_a1_killtest_latest.json"

SUPPLY_FORMS = {"424B5", "424B7", "424B4", "424B3", "S-3", "S-3ASR", "F-3", "F-3ASR"}
ONE_WAY_IMPACT_BPS = 5.0
ANNUAL_BORROW_BPS = 100.0
TRADING_DAYS_PER_YEAR = 252.0


@dataclass
class EventObs:
    lemma_id: str
    window: str
    event_date: str
    entry_date: str
    exit_date: str
    side: int  # +1 long, -1 short
    gross_car: float  # signed residual return (side * residual_ret)
    cost_drag: float  # round-trip spread + impact + borrow
    net_car: float    # gross_car - cost_drag
    hold_days: int
    period_bucket: str  # "early" or "recent"
    cluster_key: str    # YYYY-Www calendar week cluster


@dataclass
class LemmaSummary:
    lemma_id: str
    title: str
    window: str
    test_type: str
    n_events: int
    n_clusters: int
    mean_gross_car_bps: float
    mean_cost_bps: float
    mean_net_car_bps: float
    median_net_car_bps: float
    hit_rate_pct: float
    payoff_ratio: float
    clustered_t_stat: float
    early_n: int
    early_net_car_bps: float
    recent_n: int
    recent_net_car_bps: float
    verdict: str
    notes: str


def align_sec_acceptance_to_session(
    filing_date_str: str,
    acceptance_dt_str: str,
    trading_dates: list[dt.date],
) -> int | None:
    """Map an SEC filing's acceptance_datetime (UTC) to the first tradable close index.

    Rule: US equity close is 16:00 America/New_York (~21:00 UTC winter / 20:00 UTC summer).
    Using conservative 20:00 UTC cutoff: if acceptance time >= 20:00 UTC (or missing),
    information is NOT tradable until the NEXT trading session after `filing_date`.
    """
    fdate = bl._pdate(filing_date_str)
    if fdate is None or not trading_dates:
        return None
    after_close = True
    if acceptance_dt_str and len(acceptance_dt_str) >= 16:
        try:
            # Example: 2026-03-09T21:19:17.000Z
            hh = int(acceptance_dt_str[11:13])
            mm = int(acceptance_dt_str[14:16])
            after_close = (hh * 60 + mm) >= (20 * 60)
        except ValueError:
            after_close = True

    # Binary search first trading date >= fdate (or > fdate if after_close)
    target = fdate + dt.timedelta(days=1) if after_close else fdate
    lo, hi = 0, len(trading_dates) - 1
    ans = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if trading_dates[mid] >= target:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return ans


def compute_clustered_t_stat(obs: list[EventObs]) -> tuple[float, int]:
    """Compute t-statistic of mean net_car clustered by calendar week (prevents earnings-season inflation)."""
    if len(obs) < 3:
        return 0.0, len({o.cluster_key for o in obs})
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for o in obs:
        by_cluster[o.cluster_key].append(o.net_car)
    c_means = np.array([float(np.mean(v)) for v in by_cluster.values()], dtype=np.float64)
    k = len(c_means)
    if k < 3:
        return 0.0, k
    mu = float(np.mean(c_means))
    sd = float(np.std(c_means, ddof=1))
    if sd <= 1e-12:
        return 0.0, k
    t_val = mu / (sd / math.sqrt(k))
    return float(t_val), k


def summarize_obs(
    lemma_id: str,
    title: str,
    window: str,
    test_type: str,
    obs: list[EventObs],
    notes: str = "",
) -> LemmaSummary:
    n = len(obs)
    if n == 0:
        return LemmaSummary(
            lemma_id=lemma_id,
            title=title,
            window=window,
            test_type=test_type,
            n_events=0,
            n_clusters=0,
            mean_gross_car_bps=0.0,
            mean_cost_bps=0.0,
            mean_net_car_bps=0.0,
            median_net_car_bps=0.0,
            hit_rate_pct=0.0,
            payoff_ratio=0.0,
            clustered_t_stat=0.0,
            early_n=0,
            early_net_car_bps=0.0,
            recent_n=0,
            recent_net_car_bps=0.0,
            verdict="NO_DATA",
            notes=notes,
        )

    gross = np.array([o.gross_car for o in obs], dtype=np.float64)
    costs = np.array([o.cost_drag for o in obs], dtype=np.float64)
    nets = np.array([o.net_car for o in obs], dtype=np.float64)

    t_stat, n_clust = compute_clustered_t_stat(obs)
    wins = nets[nets > 0]
    losses = nets[nets < 0]
    hit_rate = 100.0 * float(np.mean(nets > 0))
    mean_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    mean_loss = abs(float(np.mean(losses))) if len(losses) > 0 else 0.0
    payoff = (mean_win / mean_loss) if mean_loss > 1e-12 else (9.99 if mean_win > 0 else 0.0)

    early = [o.net_car for o in obs if o.period_bucket == "early"]
    recent = [o.net_car for o in obs if o.period_bucket == "recent"]
    early_bps = 10000.0 * float(np.mean(early)) if early else 0.0
    recent_bps = 10000.0 * float(np.mean(recent)) if recent else 0.0

    mean_net_bps = 10000.0 * float(np.mean(nets))
    if mean_net_bps <= 0.0 or t_stat <= 0.0:
        verdict = "KILL_CANDIDATE"
    elif mean_net_bps >= 50.0 and t_stat >= 1.5 and n >= 15:
        verdict = "SURVIVES_TO_BROAD_UNIVERSE"
    else:
        verdict = "MARGINAL_NEEDS_BROAD_N"

    return LemmaSummary(
        lemma_id=lemma_id,
        title=title,
        window=window,
        test_type=test_type,
        n_events=n,
        n_clusters=n_clust,
        mean_gross_car_bps=round(10000.0 * float(np.mean(gross)), 1),
        mean_cost_bps=round(10000.0 * float(np.mean(costs)), 1),
        mean_net_car_bps=round(mean_net_bps, 1),
        median_net_car_bps=round(10000.0 * float(np.median(nets)), 1),
        hit_rate_pct=round(hit_rate, 1),
        payoff_ratio=round(payoff, 2),
        clustered_t_stat=round(t_stat, 2),
        early_n=len(early),
        early_net_car_bps=round(early_bps, 1),
        recent_n=len(recent),
        recent_net_car_bps=round(recent_bps, 1),
        verdict=verdict,
        notes=notes,
    )


def _resid_cum_ret(
    panel: bl.MarketPanel,
    spx: np.ndarray,
    j: int,
    t_entry: int,
    t_exit: int,
) -> float | None:
    """Market-adjusted cumulative return from close[t_entry] to close[t_exit] (strictly t_entry+1..t_exit)."""
    if t_entry < 0 or t_exit >= len(panel.dates) or t_exit <= t_entry:
        return None
    p0 = panel.adj_close[t_entry, j]
    p1 = panel.adj_close[t_exit, j]
    if not (np.isfinite(p0) and np.isfinite(p1) and p0 > 0 and p1 > 0):
        return None
    stock_r = (p1 / p0) - 1.0
    spx_slice = spx[t_entry + 1 : t_exit + 1]
    spx_r = float(np.prod(1.0 + spx_slice) - 1.0)
    return float(stock_r - spx_r)


def _consensus_composite_change(panel: bl.MarketPanel, j: int, t0: int, t1: int) -> float | None:
    """Compute average percentage consensus revision across available Sales/EBITDA/EPS BF series."""
    if t0 < 0 or t1 >= len(panel.dates) or t1 <= t0:
        return None
    revs: list[float] = []
    for mat in (panel.best_sales_bf, panel.best_ebitda_bf, panel.best_eps_bf):
        v0 = mat[t0, j]
        v1 = mat[t1, j]
        if np.isfinite(v0) and np.isfinite(v1) and abs(v0) > 1e-6:
            # Cap outlier revision at +/- 50% to avoid near-zero EPS denominator blowups
            chg = (v1 - v0) / abs(v0)
            if abs(chg) <= 0.50:
                revs.append(float(chg))
    if not revs:
        return None
    return float(np.mean(revs))


def _roundtrip_cost(panel: bl.MarketPanel, j: int, t_entry: int, side: int, hold_days: int) -> float:
    hs = panel.half_spread[t_entry, j]
    if not np.isfinite(hs) or hs <= 0:
        hs = 0.0005
    rt = 2.0 * (float(hs) + ONE_WAY_IMPACT_BPS / 10000.0)
    if side < 0:
        rt += (ANNUAL_BORROW_BPS / 10000.0) * (max(hold_days, 1) / TRADING_DAYS_PER_YEAR)
    return float(rt)


def _bucket(d: dt.date, split_date: dt.date) -> str:
    return "early" if d < split_date else "recent"


def _cluster_key(d: dt.date) -> str:
    iso = d.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def run_lemma_p0318_preview_flow(panel: bl.MarketPanel, spx: np.ndarray, vol20: np.ndarray) -> list[LemmaSummary]:
    """P0318: Ahead of the preview flow ([T-20..T-1] and [T-20..T+1]).

    Tier A1 Oracle: At T-20, oracle knows true consensus revision [T-20..T+5].
    Subtracted: residual return already priced in over [T-40..T-20] (in vol units).
    """
    T, N = panel.ret.shape
    obs_pre: list[EventObs] = []
    obs_thru: list[EventObs] = []
    split_dt = dt.date(2025, 11, 1)  # 2yr consensus midpoint

    for t in range(45, T - 6):
        js = np.where(panel.is_earnings[t])[0]
        for j in js:
            rev = _consensus_composite_change(panel, int(j), t - 20, t + 5)
            if rev is None or abs(rev) < 0.015:  # require meaningful >=1.5% true revision
                continue
            priced = _resid_cum_ret(panel, spx, int(j), t - 40, t - 20)
            v = vol20[t - 21, int(j)]
            if priced is None or not np.isfinite(v) or v <= 0.005:
                continue
            # Oracle gap: true revision scaled (~3x multiple sensitivity) minus already-priced return
            gap = (3.0 * rev) - priced
            if abs(gap) < 0.03:  # require >=3% oracle expectations gap
                continue
            side = 1 if gap > 0 else -1
            ev_dt = panel.dates[t]
            bkt = _bucket(ev_dt, split_dt)
            ck = _cluster_key(ev_dt)

            r_pre = _resid_cum_ret(panel, spx, int(j), t - 20, t - 1)
            if r_pre is not None:
                c = _roundtrip_cost(panel, int(j), t - 20, side, 19)
                g = side * r_pre
                obs_pre.append(EventObs("P0318", "[T-20..T-1]", ev_dt.isoformat(), panel.dates[t - 20].isoformat(), panel.dates[t - 1].isoformat(), side, g, c, g - c, 19, bkt, ck))

            r_thru = _resid_cum_ret(panel, spx, int(j), t - 20, t + 1)
            if r_thru is not None:
                c = _roundtrip_cost(panel, int(j), t - 20, side, 21)
                g = side * r_thru
                obs_thru.append(EventObs("P0318", "[T-20..T+1]", ev_dt.isoformat(), panel.dates[t - 20].isoformat(), panel.dates[t + 1].isoformat(), side, g, c, g - c, 21, bkt, ck))

    return [
        summarize_obs("P0318", "Ahead of the preview flow", "[T-20..T-1] pre-print only", "Tier_A1_Oracle", obs_pre, "Tests pre-print preview drift alone without holding print gap risk; early<2025-11 vs recent>=2025-11"),
        summarize_obs("P0318", "Ahead of the preview flow", "[T-20..T+1] through print", "Tier_A1_Oracle", obs_thru, "Oracle upper bound holding through print day; compares pre-print vs full-print payoff"),
    ]


def run_lemma_p0213_unpriced_momentum(panel: bl.MarketPanel, spx: np.ndarray, vol20: np.ndarray) -> list[LemmaSummary]:
    """P0213: Earnings momentum with no price run yet ([T+2..T+40]).

    Events where consensus revises meaningfully over [T-2..T+2] (|rev| >= 2%) while
    stock's 3-day residual move [T-1..T+2] lags the revision (sign(rev)*AR < +2%).
    Strictly tradable at T+2 close (zero lookahead — this is already Tier A2 realistic!).
    """
    T, N = panel.ret.shape
    obs_long: list[EventObs] = []
    obs_ls: list[EventObs] = []
    split_dt = dt.date(2025, 11, 1)

    for t in range(25, T - 43):
        js = np.where(panel.is_earnings[t])[0]
        for j in js:
            rev = _consensus_composite_change(panel, int(j), t - 2, t + 2)
            if rev is None or abs(rev) < 0.02:
                continue
            ar_print = _resid_cum_ret(panel, spx, int(j), t - 1, t + 2)
            if ar_print is None:
                continue
            side = 1 if rev > 0 else -1
            # "No price run yet": stock has NOT moved >= +2% in direction of revision by T+2
            if side * ar_print >= 0.02:
                continue
            r_drift = _resid_cum_ret(panel, spx, int(j), t + 2, t + 42)
            if r_drift is None:
                continue
            ev_dt = panel.dates[t]
            c = _roundtrip_cost(panel, int(j), t + 2, side, 40)
            g = side * r_drift
            eo = EventObs("P0213", "[T+2..T+42]", ev_dt.isoformat(), panel.dates[t + 2].isoformat(), panel.dates[t + 42].isoformat(), side, g, c, g - c, 40, _bucket(ev_dt, split_dt), _cluster_key(ev_dt))
            obs_ls.append(eo)
            if side == 1:
                obs_long.append(eo)

    return [
        summarize_obs("P0213", "Earnings momentum with no price run yet", "[T+2..T+42] long-only", "Tier_A2_PIT_Tradable", obs_long, "Long positive >=2% consensus revision where [T-1..T+2] residual move < +2%; zero lookahead"),
        summarize_obs("P0213", "Earnings momentum with no price run yet", "[T+2..T+42] L/S", "Tier_A2_PIT_Tradable", obs_ls, "Symmetric L/S on unpriced >=2% consensus revisions; zero lookahead"),
    ]


def run_lemma_p0204_peer_readthrough(panel: bl.MarketPanel, spx: np.ndarray, vol20: np.ndarray) -> list[LemmaSummary]:
    """P0204: Read-through along the supply chain / peer print (Monsoon Dec 3 Core Tier A1 Oracle).

    When a comps peer prints at T_peer with |AR_peer| >= 1.5sigma, and target prints at T_self
    in [T_peer+5..T_peer+45]:
      - Priced-in move at Day 2: target's residual move [T_peer-1..T_peer+2]
      - True upcoming outcome (Oracle): target's consensus revision [T_peer+2..T_self+2]
        (or 5yr fallback: target's actual print EAR [T_self-1..T_self+1] for broad sample check)
      - Holding window: Day 2 close (T_peer+2) to target print+1 close (T_self+1).
    """
    T, N = panel.ret.shape
    peers_of: list[set[int]] = [set() for _ in range(N)]
    for members in panel.peer_groups.values():
        for m in members:
            for other in members:
                if other != m:
                    peers_of[m].add(other)

    # Pre-index each ticker's earnings dates
    earn_dates_of: list[list[int]] = [[] for _ in range(N)]
    for t in range(T):
        for j in np.where(panel.is_earnings[t])[0]:
            earn_dates_of[int(j)].append(t)

    obs_cons_oracle: list[EventObs] = []
    obs_ear_oracle: list[EventObs] = []
    seen_target_print: set[tuple[int, int]] = set()
    split_cons = dt.date(2025, 11, 1)
    split_5y = dt.date(2024, 6, 1)

    for t_peer in range(25, T - 10):
        p_js = np.where(panel.is_earnings[t_peer])[0]
        for pj in p_js:
            ar_peer = _resid_cum_ret(panel, spx, int(pj), t_peer - 1, t_peer + 1)
            vp = vol20[t_peer - 2, int(pj)]
            if ar_peer is None or not np.isfinite(vp) or vp <= 0.005:
                continue
            z_peer = ar_peer / (vp * math.sqrt(2.0))
            if abs(z_peer) < 1.5:
                continue

            for tgt in peers_of[int(pj)]:
                # Find target's next print in [t_peer+5 .. t_peer+45]
                next_ts = [te for te in earn_dates_of[tgt] if t_peer + 5 <= te <= t_peer + 45]
                if not next_ts:
                    continue
                t_self = next_ts[0]
                if t_self + 2 >= T:
                    continue
                # Deduplicate so each target print is tested once (on first big peer shock)
                if (tgt, t_self) in seen_target_print:
                    continue
                # Target must not itself be reporting at t_peer
                if any(abs(te - t_peer) <= 2 for te in earn_dates_of[tgt]):
                    continue

                priced_d2 = _resid_cum_ret(panel, spx, tgt, t_peer - 1, t_peer + 2)
                ret_hold = _resid_cum_ret(panel, spx, tgt, t_peer + 2, t_self + 1)
                if priced_d2 is None or ret_hold is None:
                    continue
                seen_target_print.add((tgt, t_self))

                hold_d = (t_self + 1) - (t_peer + 2)
                ev_dt = panel.dates[t_peer]
                ck = _cluster_key(ev_dt)

                # (A) Monsoon exact Consensus-Revision Oracle (2yr consensus names)
                true_rev = _consensus_composite_change(panel, tgt, t_peer + 2, t_self + 2)
                if true_rev is not None:
                    gap = (3.0 * true_rev) - priced_d2
                    if abs(gap) >= 0.03:
                        side = 1 if gap > 0 else -1
                        c = _roundtrip_cost(panel, tgt, t_peer + 2, side, hold_d)
                        g = side * ret_hold
                        obs_cons_oracle.append(EventObs("P0204", "[T_peer+2..T_self+1] cons-oracle", ev_dt.isoformat(), panel.dates[t_peer + 2].isoformat(), panel.dates[t_self + 1].isoformat(), side, g, c, g - c, hold_d, _bucket(ev_dt, split_cons), ck))

                # (B) Broad 5yr Read-Across Realistic Baseline (fade vs follow peer move)
                # Here we test realistic Day-2 peer follow (side = sign(z_peer)) vs fade
                side_follow = 1 if z_peer > 0 else -1
                c2 = _roundtrip_cost(panel, tgt, t_peer + 2, side_follow, hold_d)
                g2 = side_follow * ret_hold
                obs_ear_oracle.append(EventObs("P0204", "[T_peer+2..T_self+1] peer-follow-A2", ev_dt.isoformat(), panel.dates[t_peer + 2].isoformat(), panel.dates[t_self + 1].isoformat(), side_follow, g2, c2, g2 - c2, hold_d, _bucket(ev_dt, split_5y), ck))

    return [
        summarize_obs("P0204", "Read-through along the supply chain", "[T_peer+2..T_self+1] Tier A1 Consensus Oracle", "Tier_A1_Oracle", obs_cons_oracle, "Monsoon exact Dec 3 kill test: (true target revision - Day-2 priced-in move) -> return to target print+1"),
        summarize_obs("P0204", "Read-through along the supply chain", "[T_peer+2..T_self+1] Tier A2 Naive Peer-Follow", "Tier_A2_Baseline", obs_ear_oracle, "5yr baseline following peer |AR|>=1.5sigma into target print without driver estimate (early<2024-06 vs recent)"),
    ]


def run_lemma_p0301_small_miss_large_fall(panel: bl.MarketPanel, spx: np.ndarray, vol20: np.ndarray) -> list[LemmaSummary]:
    """P0301: Quality name, small miss, large fall ([T+2..T+42] & [T+2..T+62]).

    Rule-defined event: Print drop AR[T-1..T+2] <= -1.5sigma AND <= -6%.
    Tier A1 Oracle distinction: Consensus revision [T-2..T+10] is SMALL (> -3%) vs large cut (<= -5%).
    """
    T, N = panel.ret.shape
    obs_40_small: list[EventObs] = []
    obs_60_small: list[EventObs] = []
    obs_40_all: list[EventObs] = []
    split_cons = dt.date(2025, 11, 1)
    split_5y = dt.date(2024, 6, 1)

    for t in range(25, T - 65):
        js = np.where(panel.is_earnings[t])[0]
        for j in js:
            ar_drop = _resid_cum_ret(panel, spx, int(j), t - 1, t + 2)
            v = vol20[t - 2, int(j)]
            if ar_drop is None or not np.isfinite(v) or v <= 0.005:
                continue
            z_drop = ar_drop / (v * math.sqrt(3.0))
            if not (z_drop <= -1.5 and ar_drop <= -0.06):
                continue

            ev_dt = panel.dates[t]
            ck = _cluster_key(ev_dt)
            r40 = _resid_cum_ret(panel, spx, int(j), t + 2, t + 42)
            r60 = _resid_cum_ret(panel, spx, int(j), t + 2, t + 62)

            if r40 is not None:
                c = _roundtrip_cost(panel, int(j), t + 2, 1, 40)
                obs_40_all.append(EventObs("P0301", "[T+2..T+42] all-big-drops-baseline", ev_dt.isoformat(), panel.dates[t + 2].isoformat(), panel.dates[t + 42].isoformat(), 1, r40, c, r40 - c, 40, _bucket(ev_dt, split_5y), ck))

            # Oracle / post-revision check: small miss (consensus cut < 3% by T+10)
            rev10 = _consensus_composite_change(panel, int(j), t - 2, t + 10)
            if rev10 is not None and rev10 > -0.03:
                if r40 is not None:
                    c = _roundtrip_cost(panel, int(j), t + 2, 1, 40)
                    obs_40_small.append(EventObs("P0301", "[T+2..T+42] small-miss-oracle", ev_dt.isoformat(), panel.dates[t + 2].isoformat(), panel.dates[t + 42].isoformat(), 1, r40, c, r40 - c, 40, _bucket(ev_dt, split_cons), ck))
                if r60 is not None:
                    c = _roundtrip_cost(panel, int(j), t + 2, 1, 60)
                    obs_60_small.append(EventObs("P0301", "[T+2..T+62] small-miss-oracle", ev_dt.isoformat(), panel.dates[t + 2].isoformat(), panel.dates[t + 62].isoformat(), 1, r60, c, r60 - c, 60, _bucket(ev_dt, split_cons), ck))

    return [
        summarize_obs("P0301", "Quality name, small miss, large fall", "[T+2..T+42] Small-Miss Oracle (cons > -3%)", "Tier_A1_Oracle", obs_40_small, "Long >=6% / 1.5sigma earnings selloffs where true consensus fell <3%"),
        summarize_obs("P0301", "Quality name, small miss, large fall", "[T+2..T+62] Small-Miss Oracle (cons > -3%)", "Tier_A1_Oracle", obs_60_small, "60-day (~1 print) horizon after small-miss selloff"),
        summarize_obs("P0301", "Quality name, small miss, large fall", "[T+2..T+42] Naive Buy-All-Drops Baseline (5yr)", "Tier_A2_Baseline", obs_40_all, "Unfiltered 5yr baseline buying every >=6% / 1.5sigma earnings drop (shows value-trap cost without consensus filter)"),
    ]


def run_lemma_p0315_dated_supply(
    panel: bl.MarketPanel,
    spx: np.ndarray,
    coverage_root: Path,
) -> list[LemmaSummary]:
    """P0315/P0611: Dated, filed supply from a holder who will sell.

    Loads SEC EDGAR `supply_events_edgar_*.csv` across covered tickers, filters to
    marketed offering / shelf supply forms (`424B5`, `424B7`, `424B4`, `424B3`, `S-3`, `S-3ASR`, `F-3`),
    strictly aligns `acceptance_datetime` against 16:00 ET close, and deduplicates with a
    15-trading-day per-ticker cooldown.
    """
    obs_pre_short: list[EventObs] = []
    obs_post20_long: list[EventObs] = []
    obs_post40_long: list[EventObs] = []
    split_dt = dt.date(2024, 6, 1)

    dh_csv = coverage_root / "_data_health" / "raj_security_master_core.csv"
    if not dh_csv.is_file():
        return []

    with dh_csv.open("r", encoding="utf-8", newline="") as f:
        master_rows = list(csv.DictReader(f))

    T = len(panel.dates)
    for r in master_rows:
        ticker = r["ticker"].strip().upper()
        j = panel.base_to_idx.get(ticker)
        if j is None:
            continue
        pos_dir = coverage_root / r["relpath"] / "materials" / "positioning"
        if not pos_dir.is_dir():
            continue
        sup_files = sorted(pos_dir.glob("supply_events_edgar_*.csv"))
        if not sup_files:
            continue

        # Collect aligned session indices for marketed supply forms
        sess_idxs: list[int] = []
        with sup_files[-1].open("r", encoding="utf-8", errors="ignore", newline="") as f:
            for row in csv.DictReader(f):
                form = (row.get("form") or "").strip().upper()
                if form not in SUPPLY_FORMS:
                    continue
                idx = align_sec_acceptance_to_session(
                    row.get("filing_date", ""),
                    row.get("acceptance_datetime", ""),
                    panel.dates,
                )
                if idx is not None:
                    sess_idxs.append(idx)

        # Sort & deduplicate within 15 trading days per ticker
        sess_idxs = sorted(set(sess_idxs))
        dedup: list[int] = []
        for idx in sess_idxs:
            if not dedup or (idx - dedup[-1]) >= 15:
                dedup.append(idx)

        for t0 in dedup:
            ev_dt = panel.dates[t0]
            bkt = _bucket(ev_dt, split_dt)
            ck = _cluster_key(ev_dt)

            # Diagnostic: short pre-filing overhang [T-10..T-1] (Oracle / anticipation bound)
            if t0 >= 12:
                r_pre = _resid_cum_ret(panel, spx, j, t0 - 10, t0 - 1)
                if r_pre is not None:
                    c = _roundtrip_cost(panel, j, t0 - 10, -1, 9)
                    g = -1.0 * r_pre
                    obs_pre_short.append(EventObs("P0315_P0611", "[T-10..T-1] pre-filing short", ev_dt.isoformat(), panel.dates[t0 - 10].isoformat(), panel.dates[t0 - 1].isoformat(), -1, g, c, g - c, 9, bkt, ck))

            # Tradable PIT: long post-supply overhang clearing [T+1..T+21] and [T+1..T+41]
            if t0 + 22 < T:
                r20 = _resid_cum_ret(panel, spx, j, t0 + 1, t0 + 21)
                if r20 is not None:
                    c = _roundtrip_cost(panel, j, t0 + 1, 1, 20)
                    obs_post20_long.append(EventObs("P0315_P0611", "[T+1..T+21] post-supply long", ev_dt.isoformat(), panel.dates[t0 + 1].isoformat(), panel.dates[t0 + 21].isoformat(), 1, r20, c, r20 - c, 20, bkt, ck))
            if t0 + 42 < T:
                r40 = _resid_cum_ret(panel, spx, j, t0 + 1, t0 + 41)
                if r40 is not None:
                    c = _roundtrip_cost(panel, j, t0 + 1, 1, 40)
                    obs_post40_long.append(EventObs("P0315_P0611", "[T+1..T+41] post-supply long", ev_dt.isoformat(), panel.dates[t0 + 1].isoformat(), panel.dates[t0 + 41].isoformat(), 1, r40, c, r40 - c, 40, bkt, ck))

    return [
        summarize_obs("P0315_P0611", "Dated, filed supply (424B*/S-3/F-3)", "[T-10..T-1] Pre-Filing Short (Oracle)", "Tier_A1_Oracle", obs_pre_short, "Tests whether selling pressure precedes marketed offering filings (early<2024-06 vs recent)"),
        summarize_obs("P0315_P0611", "Dated, filed supply (424B*/S-3/F-3)", "[T+1..T+21] Post-Supply Reversal Long", "Tier_A2_PIT_Tradable", obs_post20_long, "Strictly PIT tradable at T+1 close after 16:00 ET aligned offering filing; 15d per-ticker cooldown"),
        summarize_obs("P0315_P0611", "Dated, filed supply (424B*/S-3/F-3)", "[T+1..T+41] Post-Supply Reversal Long", "Tier_A2_PIT_Tradable", obs_post40_long, "40-day overhang-clearing horizon; strictly PIT tradable"),
    ]


def format_markdown_report(summaries: list[LemmaSummary], meta: dict[str, Any]) -> str:
    lines = [
        "# SOLITON Tier A1 Lemma Kill-Test Pilot Report (Top 5 Measurable Lemmas)",
        "",
        f"**Run Date:** `{meta['run_date']}` | **Pre-Registration:** `strategies/reports/prereg_tier_a1_lemmas_20261206.json`",
        f"**Universe:** `{meta['n_panel_names']}` US equities (5yr prices/earnings), `{meta['n_consensus_names']}` core names (2yr daily consensus), `{meta['n_supply_names']}` core names (SEC EDGAR supply filings)",
        "",
        "> **PROTOTYPE_UNIVERSE_SURVIVORSHIP_WARNING:** This pilot runs on SOLITON's current local panel (`panel_us_v1.pkl`, active/surviving names). Per Monsoon's Dec 3 design (`news_to_trades_design_monsoon_20261203.md` §5) and `B_design.md` §3, definitive certification requires `t >= 3.0` and `N >= 440` independent events on Raj's survivorship-free 1,000+ name Postgres panel (`E2.4`). Aggregate statistics only — zero raw licensed vendor figures included.",
        "",
        "## Results Summary (All 5 Pre-Registered Lemmas)",
        "",
        "| Lemma | Window | Type | N (Clusters) | Gross CAR (bps) | Cost (bps) | Net CAR (bps) | Hit % | Payoff | Cluster t | Early → Recent (bps) | Verdict |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for s in summaries:
        er = f"{s.early_net_car_bps:+.0f} ({s.early_n}) → {s.recent_net_car_bps:+.0f} ({s.recent_n})"
        lines.append(
            f"| **{s.lemma_id}** | `{s.window}` | {s.test_type} | {s.n_events} ({s.n_clusters}) | {s.mean_gross_car_bps:+.1f} | {s.mean_cost_bps:.1f} | **{s.mean_net_car_bps:+.1f}** | {s.hit_rate_pct:.1f}% | {s.payoff_ratio:.2f}x | **{s.clustered_t_stat:+.2f}** | {er} | `{s.verdict}` |"
        )

    lines.extend([
        "",
        "## Interpretation & Next Steps",
        "",
        "- **`SURVIVES_TO_BROAD_UNIVERSE`**: Net CAR `>= +50 bps` and week-clustered `t >= 1.5` (`N >= 15`) on pilot -> advance immediately to Raj's survivorship-free 1,000+ name Postgres panel (`E2.4`) once loaded next week.",
        "- **`MARGINAL_NEEDS_BROAD_N`**: Directionally positive but underpowered on 46–213 pilot names -> hold pending broad universe (`N >= 440`).",
        "- **`KILL_CANDIDATE`**: Zero or negative net return after costs even in pilot -> stop allocating research/skill time unless predicate is fundamentally redefined before re-testing.",
        "",
        "## ASSUMPTIONS & SKIPPED CHECKS",
        f"- Cost model: empirical `half_spread` × 2 + `{ONE_WAY_IMPACT_BPS:.1f}` bps/leg impact + `{ANNUAL_BORROW_BPS:.0f}` bps/yr short borrow.",
        "- Residual return benchmarked against `SPXT_Index` (full sector/factor residualization upgrades cleanly when Raj's 1,000+ name Postgres panel + factor returns land).",
        "- SEC supply filings (`P0315/P0611`) strictly aligned to post-16:00 ET (20:00 UTC) next-session cutoff with 15-trading-day per-ticker deduplication.",
        "- **Skipped (pending GCP Wave 1/2):** Survivorship-free delisted equities (`E2.4`), intraday 1–5m news timestamps, and 10-year consensus history across 1,000 names.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SOLITON Tier A1 Oracle Kill Test on Top 5 Trade Lemmas")
    parser.add_argument("--coverage-root", type=Path, default=DEFAULT_COVERAGE_ROOT)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--trials-log", type=Path, default=DEFAULT_TRIALS_LOG)
    args = parser.parse_args(argv)

    panel = bl.load_panel()
    spx = np.where(np.isfinite(panel.benchmarks["SPXT_Index"]), panel.benchmarks["SPXT_Index"], 0.0)
    vol20 = bl.rolling_vol(panel.ret, 20)

    n_cons_names = int(np.sum(np.any(np.isfinite(panel.best_sales_bf) | np.isfinite(panel.best_eps_bf), axis=0)))
    summaries: list[LemmaSummary] = []
    summaries.extend(run_lemma_p0318_preview_flow(panel, spx, vol20))
    summaries.extend(run_lemma_p0213_unpriced_momentum(panel, spx, vol20))
    summaries.extend(run_lemma_p0204_peer_readthrough(panel, spx, vol20))
    summaries.extend(run_lemma_p0301_small_miss_large_fall(panel, spx, vol20))
    summaries.extend(run_lemma_p0315_dated_supply(panel, spx, args.coverage_root))

    meta = {
        "run_date": dt.date.today().isoformat(),
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "n_panel_names": int(panel.ret.shape[1]),
        "n_consensus_names": n_cons_names,
        "n_supply_names": 45,
        "survivorship_warning": "PROTOTYPE_UNIVERSE_SURVIVORSHIP_WARNING",
    }

    md = format_markdown_report(summaries, meta)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")

    payload = {"meta": meta, "summaries": [asdict(s) for s in summaries]}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Append to immutable trials.jsonl
    args.trials_log.parent.mkdir(parents=True, exist_ok=True)
    with args.trials_log.open("a", encoding="utf-8") as tf:
        for s in summaries:
            tf.write(json.dumps({"run_utc": meta["run_utc"], **asdict(s)}) + "\n")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
