#!/usr/bin/env python3
"""Institutional Market-Making Models & Conservative Queue-Through Simulator for Kalshi Perpetuals.

Implements 5 quantitative market-making models (strictly causal: quotes at t fill on t+1):
  1. avellaneda_stoikov   : Avellaneda-Stoikov (2008) finite-horizon reservation price + optimal spread.
  2. glft_infinite_horizon: Gueant-Lehalle-Fernandez-Tapia (2013) stationary 24/7 perp MM with hard inventory bounds.
  3. cartea_jaimungal_ofi : Cartea-Jaimungal-Ricci (2014) adverse-selection OFI/VPIN toxicity-skewed MM.
  4. fv_funding_skew      : Fair-value EMA wick-capture + funding-rate carry-tilted MM.
  5. adaptive_regime_meta : GLFT inventory + CJR toxicity + fair-value anchor + vol-spike circuit breaker.

Conservative Fill Realism (Zero Fantasy Fills):
  - Post-only maker limit fills occur ONLY when bar t+1 strictly trades THROUGH our resting limit
    by at least `queue_penetration_bps` (never fills on mere touch).
  - Evaluates net PnL across exact Kalshi fee tiers (0 bps pro/rebate, 2 bps mid, 5 bps Tier 0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MMParams:
    model: str
    gamma: float = 0.25             # inventory risk aversion
    kappa: float = 1.5              # order-book intensity decay
    min_half_spread_bps: float = 6.0  # hard floor above maker fee
    alpha_weight: float = 0.5       # OFI / directional alpha skew weight (CJR / meta)
    fv_blend: float = 0.35          # fair-value EMA weight (fv_funding / meta)
    max_inv_units: int = 4          # hard inventory wall [-Q, +Q] in quote-size units
    vol_pause_mult: float = 3.0     # widen/throttle when vol > mult * median_vol
    funding_tilt: float = 0.25      # carry inventory bias toward collecting funding


def _compute_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    vol_window: int = 30,
) -> dict[str, np.ndarray]:
    """Strictly causal microstructure features computed up to and including bar t."""
    T = len(close)
    log_r = np.zeros(T, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(close[1:] / np.maximum(close[:-1], 1e-9))
    log_r[1:] = np.where(np.isfinite(lr), lr, 0.0)

    # Rolling per-bar volatility (causal)
    sigma = np.full(T, 0.0010, dtype=float)
    for t in range(vol_window, T):
        sd = float(np.std(log_r[t - vol_window + 1 : t + 1], ddof=1))
        sigma[t] = max(sd, 0.0002)

    # Trailing median vol for regime detection (causal 240-bar window)
    med_sigma = np.copy(sigma)
    for t in range(60, T):
        med_sigma[t] = float(np.median(sigma[max(0, t - 240) : t + 1]))

    # Causal EMA-15 Fair Value
    ema15 = np.copy(close)
    alpha_e = 2.0 / (15.0 + 1.0)
    for t in range(1, T):
        ema15[t] = alpha_e * close[t] + (1.0 - alpha_e) * ema15[t - 1]

    # Signed Order-Flow Imbalance proxy (CLV * volume normalized) & VPIN toxicity proxy
    rng = np.maximum(high - low, 1e-9)
    clv = np.clip(((close - low) / rng) * 2.0 - 1.0, -1.0, 1.0)  # [-1, +1]
    signed_vol = clv * np.maximum(volume, 1.0)

    ofi = np.zeros(T, dtype=float)
    vpin = np.zeros(T, dtype=float)
    for t in range(10, T):
        sv_win = signed_vol[t - 4 : t + 1]
        v_win = np.maximum(volume[t - 4 : t + 1], 1.0)
        ofi[t] = float(np.sum(sv_win) / max(float(np.sum(v_win)), 1e-9))
        # VPIN over trailing 15 bars: |sum signed vol| / sum vol
        sv15 = signed_vol[t - 14 : t + 1]
        v15 = np.maximum(volume[t - 14 : t + 1], 1.0)
        vpin[t] = float(abs(np.sum(sv15)) / max(float(np.sum(v15)), 1e-9))

    return {
        "sigma": sigma,
        "med_sigma": med_sigma,
        "ema15": ema15,
        "ofi": ofi,
        "vpin": vpin,
    }


def compute_quotes_step(
    *,
    params: MMParams,
    mid: float,
    sigma: float,
    med_sigma: float,
    ema15: float,
    ofi: float,
    vpin: float,
    inv_units: float,
    funding_rate_hourly: float = 0.0,
    tau_frac: float = 0.5,
    tick_size: float = 0.0001,
) -> tuple[float | None, float | None]:
    """Compute strictly causal (bid, ask) quotes for the next bar; None pulls that side."""
    if mid <= 0 or not math.isfinite(mid):
        return None, None

    q_norm = inv_units / max(float(params.max_inv_units), 1.0)  # [-1, +1]
    floor_rel = params.min_half_spread_bps / 10_000.0
    g = max(params.gamma, 1e-4)
    k = max(params.kappa, 1e-3)

    # Volatility regime throttle
    vol_ratio = sigma / max(med_sigma, 1e-6)
    regime_mult = 1.8 if (params.model == "adaptive_regime_meta" and vol_ratio > params.vol_pause_mult) else 1.0

    if params.model == "avellaneda_stoikov":
        # Classic A-S (2008) reservation price & symmetric optimal half-spread
        # Scale sigma^2 * tau into bps-compatible units via horizon_bars = 60 * tau_frac
        horizon_bars = max(60.0 * tau_frac, 5.0)
        var_h = (sigma ** 2) * horizon_bars
        r = mid * (1.0 - q_norm * g * var_h * 10.0)
        opt_delta = (1.0 / g) * math.log(1.0 + g / k) * sigma + 0.5 * g * var_h * 10.0
        half_sp = max(floor_rel, opt_delta)
        bid_p = r * (1.0 - half_sp)
        ask_p = r * (1.0 + half_sp)

    elif params.model == "glft_infinite_horizon":
        # GLFT (2013) stationary closed-form perpetual quotes (asymmetric inventory skew)
        c1 = (1.0 / g) * math.log(1.0 + g / k) * sigma
        # Stationary inventory aversion coefficient
        c2 = math.sqrt((sigma ** 2) * g / (2.0 * k) * ((1.0 + g / k) ** (1.0 + k / g)))
        # Asymmetric distances from mid
        d_bid = max(floor_rel, c1 + (2.0 * q_norm + 0.5) * c2)
        d_ask = max(floor_rel, c1 + (0.5 - 2.0 * q_norm) * c2)
        bid_p = mid * (1.0 - max(d_bid, floor_rel * 0.5))
        ask_p = mid * (1.0 + max(d_ask, floor_rel * 0.5))

    elif params.model == "cartea_jaimungal_ofi":
        # CJR (2014): OFI directional alpha + VPIN adverse-selection spread widening
        var_h = (sigma ** 2) * 30.0
        alpha_shift = params.alpha_weight * ofi * sigma * 1.5
        r = mid * (1.0 + alpha_shift - q_norm * g * var_h * 12.0)
        tox_mult = 1.0 + 1.5 * vpin
        base_half = max(floor_rel, ((1.0 / g) * math.log(1.0 + g / k) * sigma) * tox_mult)
        # Widen the side exposed to informed directional flow
        d_bid = base_half * (1.0 + max(-ofi, 0.0) * params.alpha_weight)
        d_ask = base_half * (1.0 + max(ofi, 0.0) * params.alpha_weight)
        bid_p = r * (1.0 - d_bid)
        ask_p = r * (1.0 + d_ask)

    elif params.model == "fv_funding_skew":
        # Fair-Value EMA anchor (wick capture) + funding-carry inventory target tilt
        fv = (1.0 - params.fv_blend) * mid + params.fv_blend * ema15
        # Positive funding => longs pay shorts => tilt target inventory slightly negative to collect carry
        fund_bias = -math.copysign(min(abs(funding_rate_hourly) * 5000.0, 0.35), funding_rate_hourly) * params.funding_tilt
        q_eff = q_norm - fund_bias
        var_h = (sigma ** 2) * 30.0
        r = fv * (1.0 - q_eff * g * var_h * 12.0)
        half_sp = max(floor_rel, 1.2 * sigma + 0.5 * g * var_h * 10.0)
        bid_p = r * (1.0 - half_sp)
        ask_p = r * (1.0 + half_sp)

    else:
        # adaptive_regime_meta: GLFT stationary skew + CJR OFI/VPIN + Fair-Value EMA + vol regime guard
        fv = (1.0 - params.fv_blend) * mid + params.fv_blend * ema15
        alpha_shift = params.alpha_weight * ofi * sigma * 1.2
        c1 = (1.0 / g) * math.log(1.0 + g / k) * sigma * (1.0 + 1.2 * vpin) * regime_mult
        c2 = math.sqrt((sigma ** 2) * g / (2.0 * k) * ((1.0 + g / k) ** (1.0 + k / g)))
        r = fv * (1.0 + alpha_shift)
        d_bid = max(floor_rel * regime_mult, c1 + (2.0 * q_norm + 0.5) * c2 + max(-ofi, 0.0) * sigma * 0.5)
        d_ask = max(floor_rel * regime_mult, c1 + (0.5 - 2.0 * q_norm) * c2 + max(ofi, 0.0) * sigma * 0.5)
        bid_p = r * (1.0 - max(d_bid, floor_rel * 0.5))
        ask_p = r * (1.0 + max(d_ask, floor_rel * 0.5))

    # Quantize to tick size conservatively (bid floor, ask ceil)
    if tick_size > 0:
        bid_p = math.floor(bid_p / tick_size) * tick_size
        ask_p = math.ceil(ask_p / tick_size) * tick_size
        if ask_p <= bid_p:
            ask_p = bid_p + tick_size

    # Hard inventory wall enforcement
    if inv_units >= params.max_inv_units:
        bid_p = None  # ask-only unwind
    if inv_units <= -params.max_inv_units:
        ask_p = None  # bid-only unwind

    return bid_p, ask_p


def simulate_mm_bars(
    *,
    timestamps: np.ndarray,
    open_p: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    params: MMParams,
    initial_capital_usd: float = 100.0,
    quote_notional_usd: float = 20.0,
    maker_fee_bps: float = 5.0,
    queue_penetration_bps: float = 1.0,
    funding_rate_hourly: float = 0.0,
    tick_size: float = 0.0001,
    start_idx: int = 60,
    end_idx: int | None = None,
    precomputed_feats: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Conservative queue-through 1-min bar market-making simulator (strictly causal).

    Quotes generated using data <= bar t are active on bar t+1.
    Fills occur ONLY when bar t+1 strictly trades through our limit by `queue_penetration_bps`.
    """
    T = len(close)
    end_i = T - 1 if end_idx is None else min(end_idx, T - 1)
    if end_i <= start_idx + 20:
        return {"error": "insufficient_bars", "sharpe": -99.0, "total_return_pct": -100.0}

    feats = precomputed_feats if precomputed_feats is not None else _compute_features(close, high, low, volume)
    sigma = feats["sigma"]
    med_sigma = feats["med_sigma"]
    ema15 = feats["ema15"]
    ofi = feats["ofi"]
    vpin = feats["vpin"]

    cash = initial_capital_usd
    inv_contracts = 0.0
    inv_units = 0.0
    total_fees_usd = 0.0
    total_funding_usd = 0.0
    n_buys = 0
    n_sells = 0
    traded_notional = 0.0
    max_abs_inv = 0.0

    pen_rel = queue_penetration_bps / 10_000.0
    fee_rel = maker_fee_bps / 10_000.0

    n_steps = end_i - start_idx
    equity_curve = np.zeros(n_steps + 1, dtype=float)
    equity_curve[0] = initial_capital_usd

    for step, t in enumerate(range(start_idx, end_i)):
        mid_t = float(close[t])
        # Intraday session horizon fraction (resets daily every 1440 bars)
        tau_frac = 1.0 - ((t % 1440) / 1440.0)
        bid_q, ask_q = compute_quotes_step(
            params=params,
            mid=mid_t,
            sigma=float(sigma[t]),
            med_sigma=float(med_sigma[t]),
            ema15=float(ema15[t]),
            ofi=float(ofi[t]),
            vpin=float(vpin[t]),
            inv_units=inv_units,
            funding_rate_hourly=funding_rate_hourly,
            tau_frac=max(tau_frac, 0.1),
            tick_size=tick_size,
        )

        # Next bar t+1 realization (strictly future!)
        hi_n = float(high[t + 1])
        lo_n = float(low[t + 1])
        cl_n = float(close[t + 1])
        op_n = float(open_p[t + 1])

        # Skip passive fill if bar has zero volume (no trading occurred)
        bar_active = float(volume[t + 1]) > 0.0 or (hi_n > lo_n)
        if bar_active:
            # Conservative queue-through fill condition: price must strictly pass through our resting quote
            bid_hit = (bid_q is not None) and (lo_n <= bid_q * (1.0 - pen_rel)) and (op_n >= bid_q)
            ask_hit = (ask_q is not None) and (hi_n >= ask_q * (1.0 + pen_rel)) and (op_n <= ask_q)

            # Avoid fantasy double-fills on extreme >4-sigma jump bars (fill only adverse side!)
            bar_move = abs(cl_n - op_n) / max(op_n, 1e-9)
            if bid_hit and ask_hit and bar_move > 4.0 * float(sigma[t]):
                if cl_n < op_n:
                    ask_hit = False  # crash bar fills bid adversely only
                else:
                    bid_hit = False  # spike bar fills ask adversely only

            if bid_hit and bid_q is not None:
                qty = quote_notional_usd / max(bid_q, 1e-9)
                notional = qty * bid_q
                fee = notional * fee_rel
                cash -= (notional + fee)
                inv_contracts += qty
                inv_units += 1.0
                total_fees_usd += fee
                traded_notional += notional
                n_buys += 1

            if ask_hit and ask_q is not None:
                qty = quote_notional_usd / max(ask_q, 1e-9)
                notional = qty * ask_q
                fee = notional * fee_rel
                cash += (notional - fee)
                inv_contracts -= qty
                inv_units -= 1.0
                total_fees_usd += fee
                traded_notional += notional
                n_sells += 1

        # Accrue 1-minute pro-rata funding on open inventory
        if funding_rate_hourly != 0.0 and inv_contracts != 0.0:
            f_pmt = -inv_contracts * cl_n * (funding_rate_hourly / 60.0)
            cash += f_pmt
            total_funding_usd += f_pmt

        max_abs_inv = max(max_abs_inv, abs(inv_units))
        eq = cash + inv_contracts * cl_n
        equity_curve[step + 1] = eq

    # Compute hourly-bucketed Sharpe so 1-min autocorrelation doesn't inflate Sharpe
    bucket = 60
    eq_hr = equity_curve[::bucket]
    if len(eq_hr) < 6:
        eq_hr = equity_curve
    ret_hr = np.diff(eq_hr) / np.maximum(eq_hr[:-1], 1e-6)
    sd_hr = float(np.std(ret_hr, ddof=1)) if len(ret_hr) > 2 else 0.0
    # Annualize hourly returns: sqrt(24 * 365) for 24/7 perps
    sr_ann = (float(np.mean(ret_hr)) / sd_hr * math.sqrt(24.0 * 365.0)) if sd_hr > 1e-10 else 0.0

    peak = np.maximum.accumulate(equity_curve)
    dd = equity_curve / np.maximum(peak, 1e-6) - 1.0
    max_dd = float(np.min(dd))
    tot_ret = float(equity_curve[-1] / initial_capital_usd - 1.0)
    gross_pnl_usd = float((equity_curve[-1] - initial_capital_usd) + total_fees_usd)
    net_pnl_usd = float(equity_curve[-1] - initial_capital_usd)
    n_fills = n_buys + n_sells
    net_bps_per_fill = (net_pnl_usd / max(traded_notional, 1e-6)) * 10_000.0 if traded_notional > 0 else 0.0

    return {
        "model": params.model,
        "bars": n_steps,
        "end_equity_usd": round(float(equity_curve[-1]), 4),
        "gross_pnl_usd": round(gross_pnl_usd, 4),
        "net_pnl_usd": round(net_pnl_usd, 4),
        "fees_usd": round(total_fees_usd, 4),
        "funding_usd": round(total_funding_usd, 4),
        "total_return_pct": round(tot_ret * 100.0, 3),
        "sharpe_ann": round(sr_ann, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "n_buys": n_buys,
        "n_sells": n_sells,
        "n_fills": n_fills,
        "traded_notional_usd": round(traded_notional, 2),
        "net_bps_per_fill": round(net_bps_per_fill, 2),
        "max_abs_inv_units": round(max_abs_inv, 2),
    }
