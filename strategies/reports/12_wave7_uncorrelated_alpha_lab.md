# Step 12: Wave 7 Uncorrelated Alpha Lab — Fundamental Proxies, Macro Calendar/Credit Regimes & The Grinold-Kahn Sharpe-Uplift Hurdle

**Date:** 9 December 2026  
**Branch:** `gemini/monday-prep-20261206`  
**Evidence tags:** `[file]` = verified directly in repository scripts/outputs; `[inference]` = computed from IS→OOS backtests; `[opinion]` = quantitative researcher judgment.  
**Data compliance:** Zero API keys, zero raw licensed vendor rows, and zero account secrets appear in this report (`AGENTS.md`).

---

## Executive Discovery: The Exact Math of Uncorrelated Sharpe Uplift

Adding a new sleeve with Sharpe $S_{\text{new}}$ and correlation $\rho$ to an existing portfolio of Sharpe $S_p$ **increases portfolio Sharpe if and only if**:
$$S_{\text{new}} > \rho \cdot S_p$$

On our verified `3`-book master portfolio ($S_p = 2.08$), any new equity price-based sleeve with $\rho \approx 0.50\text{–}0.65$ must deliver $S_{\text{new}} > 1.04\text{–}1.35$ just to avoid diluting Sharpe, whereas a **truly orthogonal sleeve** ($\rho \le 0.15$) only needs $S_{\text{new}} > 0.31$ to lift combined Sharpe and unlock safer Kelly leverage `[inference]`.

---

## 1. Wave 7 Results: 9 New Fundamental-Proxy & Macro Sleeves (`test_22_uncorrelated_alpha_lab.py`)

Evaluated on the exact common calendar (`IS: 2023-10-03..2024-12-31` → **Untouched OOS: `2025-01-02..2026-11-27`**), real live fees (`2.0 bp` Kalshi, `1.5 bp` ETFs, `5.0 bp` broad IBKR), and **`E3.1` bitwise future-perturbation leakage = `0.0`** `[file]`:

| Candidate Sleeve | IS Gate (`>=0.50`) | IS SR | OOS SR (`1x` / `2x`) | OOS CAGR | OOS Max DD | OOS Corr (`Core4 / K1 / M5b`) | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| **`M6_TurnOfMonth_Calendar_ETF`** *(Pure calendar liquidity)* | Reject (`+0.05`) | `+0.05` | **`+1.29` / `+1.24`** | **`+15.0%`** | **`-8.9%`** | **`+0.22 / +0.04 / +0.21`** | **Standout orthogonal calendar edge (`corr +0.04` vs Pillar 1!)** `[file]` |
| **`M7_CreditSpread_Macro_Regime`** *(HYG/LQD credit cycle)* | **PROMOTED** | **`+1.30`** | **`+0.72` / `+0.70`** | `+9.7%` | `-11.9%` | `+0.41 / +0.18 / +0.44` | Clean fundamental credit-cycle diversifier for Kalshi (`corr +0.18`) `[file]` |
| **`M8_NonEquity_Macro_XS_LS`** *(Zero US stocks: Bonds/Gold/Oil/EM)* | Reject (`-1.63`) | `-1.63` | **`+0.72` / `+0.67`** | `+12.7%` | `-18.3%` | **`+0.03 / +0.26 / +0.47`** | **Zero correlation (`+0.03`) to `Core4` & negative SPY beta (`-0.18`)!** `[file]` |
| `Kalshi100_F3_Inst_VolFlow_Accum60d` | Reject (`+0.13`) | `+0.13` | `+1.03` / `+1.01` | `+37.5%` | `-35.3%` | `+0.27 / +0.76 / +0.43` | Too correlated (`0.76`) to Pillar 1 `[file]` |
| `Kalshi100_F2_UpsideAsym_CompounderQual` | **PROMOTED** | `+1.04` | `+0.46` / `+0.45` | `+10.7%` | `-40.0%` | `+0.26 / +0.65 / +0.38` | Diluted 3-book Sharpe (`2.02` → `1.67`) due to `0.65` overlap `[file]` |
| `Kalshi100_F1_PEAD_EarningsShock_Drift` | Reject (`-0.13`) | `-0.13` | `+0.22` / `+0.18` | `+2.5%` | `-32.2%` | **`+0.07 / +0.14 / +0.02`** | True `~0.07` orthogonality, needs real earnings calendar/EPS surprise data! `[inference]` |

---

## 2. Live Kalshi Non-Equity Perps Snapshot (`test_23_kalshi_nonequity_macro_crypto.py`)

Pulled `$0` public daily bars across 11 active Kalshi non-equity contracts (`2026-06-04..2026-12-09`) `[file]`:
- **Crypto broad breakdown (`189d` history):** `KXBTCPERP -25.2%` (20d, `trend_z -1.14`), `KXETHPERP -21.0%` (`-1.00`), `KXSOLPERP -20.1%` (`-0.95`), `KXXRPPERP -19.3%` (`-0.99`).
- **Precious metals leading (`0.12 bp` maker!):** `KXGOLDPERP +3.25%` (10d, `trend_z +0.40`), `KXSILVERPERP +3.86%` (`+0.21`) vs `KXWTIFUTURE -6.1%` (`-0.48`) and `KXCOPPERPERP -8.2%` (`-0.28`).

---

## 3. High-Leverage Fundamental / Ontology Inputs (Zero Token Bloat) `[opinion]`

Because price-derived equity proxies (`F2`, `F3`) share `0.55–0.76` correlation with `Kalshi100_PCA_IdioTrend`, the **highest-Sharpe-uplift new sleeves** come from **non-price fundamental & relational data** (`|corr| < 0.15` against momentum/trend):
1. **Point-in-Time Fundamental Quality & Revisions Table (CSV/Parquet, not prose):** `ROIC`, `Gross Profitability (GP/Assets)`, `Accruals`, `FCF Yield`, and `30d/90d EPS/Revenue Estimate Revisions` across the 103 Kalshi single-stock perps → unlocks a **true fundamental Value+Quality+Revisions sleeve** on Kalshi (`0%` borrow, `2.0 bp` maker, historically `|corr| < 0.15` vs price momentum!).
2. **Compact Supply-Chain / Customer-Supplier Ontology Graph (JSON/CSV edge list):** e.g., `Supplier -> Customer` and `Conference/Theme -> Basket` mappings → unlocks **Lead-Lag Supply-Chain Spillover** (Cohen & Frazzini 2008 *Journal of Finance*: when a major customer beats/guides up, linked suppliers lag over 5–20 days with near-zero correlation to standard momentum!).
3. **Structured Earnings / Catalyst Date Calendar:** Exact past & upcoming earnings/FDA/conference dates for the 103 Kalshi stocks → upgrades our `F1_PEAD` sleeve (`corr = +0.07`!) from a noisy price-gap proxy into a genuine **Post-Earnings-Announcement Drift (PEAD)** + **Pre-Earnings Implied-Move** engine!
