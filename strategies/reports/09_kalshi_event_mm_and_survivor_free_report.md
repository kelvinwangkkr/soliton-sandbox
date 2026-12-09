# Step 9: Event-Window High-Vol Market Making, Bid-Ask Audit & Survivor-Free 2,150-Stock + 100-Kalshi-Perp Alpha Suite

**Date:** 9 December 2026  
**Branch:** `gemini/monday-prep-20261206`  
**Evidence tags:** `[file]` = verified directly in repository scripts/outputs; `[inference]` = computed from IS→OOS backtests and audits; `[opinion]` = quantitative researcher judgment.  
**Data compliance:** Zero API keys, zero raw licensed vendor rows, and zero account secrets appear in this report or any committed file (`AGENTS.md`).

---

## Executive Verdict: What Actually Makes Money (and What Was a Mirage)

1. **Event-Window High-Vol Selective MM on Kalshi Perps (`test_15_kalshi_event_mm_and_alpha.py`):** Restricting quoting to open/close & high-vol expansion windows slashed MM losses by **64–87%** vs always-on quoting (`-\$4.40` vs `-\$12.35` to `-\$32.97` at `5 bp`), with `KXUS500PERP` positive IS & OOS (`+\$0.04`, `SR +4.38`) — **but overall still negative (`1/8` profitable at `5 bp`)** because HFTs already quote `0.3–3.0 bps` RTH spreads `[file]` `[inference]`.
2. **Brutal Bid-Ask Audit Caught Two Intraday Mirages (`test_15b` → `test_15c`):**
   - A 27-stock 35-day hourly Reversal backtest initially posted **`+13.78` OOS Sharpe (`+35.7%` in 10 days)** on raw trade-print closes (`price.close`). Switching to **true mid (`0.5*(bid+ask)`)** collapsed OOS to **`-2.10`** (`-5.62` paying real half-spread) — pure bid-ask bounce `[file]` `[inference]`.
   - The Wave-4 7-day 4-stock Semi/Tech `3h/2h` Momentum burst (`+13.1` OOS SR in 2.8 days) faded to **`-3.01` OOS SR (`-6.85%`)** over a full 35-day window `[file]` `[inference]`.
   - **One narrow RTH microstructure survivor:** RTH-only tight-spread (`<= 15 bps`, avg `3.64 bps`) 6h true-mid reversal paying real half-spread + `5 bp` fee held **IS `+2.92` → OOS `+2.05` (`+2.03%`, `-7.56%` DD, `28` rebals)**, but adding a 1-hour execution delay killed OOS to **`-0.23`**, proving it requires sub-minute WebSocket execution rather than slow REST `[inference]`.
3. **Real, Zero-Leakage, Survivor-Free Multi-Year Winners (`build_survivor_free_panel.py`, `test_16`, `test_17`, `test_17b`):**
   - Built a **`\$0.00` Databento `EQUS.MINI` + FINRA RegSHO + Live IBKR SLB** survivor-free daily panel: **`2,150` US equities** (`195` delistings, `928` trading days `2023-03-28..2026-12-07`, `99.7%` FINRA RegSHO coverage, `90.0%` live IBKR SLB match, `100/102` Kalshi single-stock perps, `217` stock splits cleaned, **`0.0` bitwise future-perturbation leakage (`E3.1 PASS`)**) `[file]`.
   - **NEW Winner — `Kalshi100_PCA_IdioTrend` (100 Kalshi Single-Stock Perps, `0%` PDT, `0%` HTB Borrow, Fractional from `\$100`):** IS-fitted Regularized Kelly combination of Blitz-Huij-Martens **PCA Residual Momentum (`126-21d`)** + **60d Idiosyncratic Path-Efficiency Trend** (`E2 + E6`):
     - **2x Gross, `5 bp` Tier-0 maker:** IS SR `+0.70` → **Untouched 22-month OOS SR `+0.97`, CAGR `+23.1%`, Max DD `-21.4%`, Beta `-0.06`** `[file]`.
     - **2x-Cost Stress (`10 bp`):** **OOS SR `+0.89`, CAGR `+20.9%`, Max DD `-22.0%`** (barely flinched at double fees) `[file]`.
     - **3x Gross (`5 bp`, within Kalshi margin):** **OOS SR `+0.97`, CAGR `+33.6%`, Max DD `-30.8%`, Beta `-0.09`** `[file]`.
     - **Near-zero correlation (`+0.024`)** vs broad survivor-free PCA-FINRA short-flow `[file]`.
   - **Survivor-Free Broad Validation of FINRA Short Flow (`Broad_PCA_FINRA_Level20d`, `N=2,150`):** Orthogonalizing `-sr20` against causal `K=5` PCA betas + `log(ADV)` + `log(Vol)` (`lag=2d`, monthly rebal) lifted OOS Sharpe from `+0.13` (raw) to **IS `+1.31` → OOS `+0.58` (Gross `+0.92`, `2x`-cost `+0.34`, Max DD `-3.7%` at 1x / `-7.2%` at 2x, Beta `-0.06`)** across 2,150 survivor-free equities `[file]`.
   - **Flagship IBKR `\$10k` Book Remains #1 Overall:** `Core4_FINRA_RegKelly_RegT_Netted10k` (**OOS Net SR `+2.07`** live SLB / `+1.98` conservative 200bp borrow, `2x`-cost `+1.71`, CAGR `+24.1%`, Max DD `-8.3%`, `0` day trades) `[file]`.

---

## 1. Kalshi Perpetuals Wave 4 & 4b Audit Summary (`test_15`, `test_15b`, `test_15c`)

### A. 1-Minute Event-Window MM & Microstructure Strategies (61,099 Bars, 8 Perps, 60% IS → 40% OOS)

| Strategy | Fee Tier | Sum IS PnL (`\$800` book) | Sum OOS PnL (`\$800` book) | Profitable Perps (OOS) | Verdict |
|---|---|---:|---:|---:|---|
| Always-On GLFT MM (Wave 3 baseline) | `5 bp` | `-\$10.12` | `-\$12.35` | `1/8` | Bleeds to `0.3–3.0 bp` HFT adverse selection `[file]` |
| **Event-Window High-Vol Selective MM** | `5 bp` | `-\$1.22` | **`-\$4.40`** | `1/8` (`KXUS500PERP +\$0.04`) | Cuts bleed by 64%+, still negative on slow 1-min REST `[file]` |
| Post-Shock Exhaustion Fade (`2.5–3.2σ`) | `5 bp` | `+\$6.40` | `-\$3.64` | `2/8` (`KXETHPERP +\$0.28`) | Fails OOS; `0/8` profitable at `12 bp` taker `[file]` |
| Toxic-Flow Vol-Breakout Momentum | `5 bp` | `-\$4.18` | `-\$14.54` | `1/8` (`KXMUPERP +\$3.11`) | Fails OOS overall `[file]` |

### B. 35-Day Hourly Bid-Ask Realism Audit Across 27 Liquid Kalshi Single-Stock Perps (`test_15c`)

Median live quoted spreads across all 27 equity perps (`575` hourly bars, `2026-11-05..2026-12-09`): **ALL = `5.49 bps` | RTH = `3.82 bps` | Off-Hours = `6.30 bps`** `[file]`.

| Audit Check | IS Sharpe | OOS Sharpe | OOS Ret | OOS Max DD | Structural Diagnosis |
|---|---:|---:|---:|---:|---|
| Naive `price.close` 6h Reversal (`5 bp`, 27 stocks) | `+10.95` | `+13.78` | `+35.68%` | `-2.55%` | **MIRAGE (bid-ask bounce on trade prints!)** `[file]` `[inference]` |
| True Mid `0.5*(bid+ask)` 6h Reversal (`5 bp`, no half-spread) | `+0.76` | **`-2.10`** | `-2.90%` | `-6.69%` | Collapses instantly once bid-ask bounce is removed `[file]` |
| True Mid 6h Reversal + Real Half-Spread (`5 bp`) | `-6.70` | **`-5.62`** | `-7.31%` | `-10.50%` | Paying live spread destroys 24h reversal `[file]` |
| **RTH-Only Tight (`<=15 bp`) True Mid + Real Half-Spread (`5 bp`)** | **`+2.92`** | **`+2.05`** | **`+2.03%`** | **`-7.56%`** | **Only intraday survivor (`28` rebals, avg `3.64 bp` spread)** `[file]` |
| Same RTH Tight + **1-Hour Execution Delay** (`5 bp`) | `+0.41` | **`-0.23`** | `-0.40%` | `-8.37%` | Decays < 1h → requires WebSocket, NOT slow REST `[file]` `[inference]` |
| Wave-4 4-Stock Semi `3h/2h` Mom (`NVDA/AMD/MU/META`, 35d) | `+5.71` | **`-3.01`** | `-6.85%` | `-12.13%` | 7-day `+13.1` SR burst did not persist over 35 days `[file]` |

### C. Corrected Historical Kalshi Funding-Rate Carry Audit (True Settlement Intervals)

Earlier Report `08` mistakenly annualized per-period funding as hourly (`8,760`/yr). Exact timestamp spacing (`test_15`) shows **8-hour settlement (`1,095`/yr) on crypto** and **24-hour settlement (`365`/yr) on equities/indices** (Report `08` has been corrected) `[file]`:
- `KXBTCPERP`: **`+9.2%/yr`** (`+0.841 bp/8h`, `49.9%` positive, `567` obs)
- `KXUSTECH100PERP`: **`+3.4%/yr`** (`+0.934 bp/day`, `56` obs)
- `KXUS500PERP`: **`+2.6%/yr`** (`+0.699 bp/day`, `64` obs)
- `KXMETAPERP`: **`+2.3%/yr`** | `KXMUPERP`: `+1.0%/yr` | `KXNVDAPERP`: `+0.3%/yr` | `KXETHPERP`: `-1.0%/yr`

---

## 2. Survivor-Free 2,150-Stock & 100-Kalshi-Perp Institutional Alpha Suite (`test_16`, `test_17`, `test_17b`)

**Panel Specifications (`work/data_clean/survivor_free_equs_finra_v1.npz`):**
- Source: Databento `EQUS.MINI` `ohlcv-1d` + 16 quarterly `definition` snapshots (**`\$0.00` spent**, `100.0%` of `8,599,010` rows mapped to `raw_symbol`) `[file]`.
- Universe: **`2,150` survivor-free tickers** (`195` delisted before `2026-11-15`, `100/102` Kalshi single-stock perps), `928` trading days (`2023-03-28..2026-12-07`), `217` stock splits cleaned `[file]`.
- Enrichment: FINRA RegSHO matched **`927/928` days (`99.7%` cell coverage)**; live IBKR SLB borrow matched **`1,935/2,150` (`90.0%`)** (delisted/unmapped conservatively penalized at `200 bps/yr`; HTB `> 500 bps/yr` blocked on IBKR short leg) `[file]`.
- **Anti-Leakage Audit (`E3.1`):** Strictly causal rolling `60d` SVD (`K=5` broad / `K=3` Kalshi-100), `lag=2d` for FINRA RegSHO, `lag=1d` for close-price/PCA signals. Bitwise future perturbation diff = **`0.0` (`PASS`)** `[file]`.
- **Chronological Split:** IS = `2023-10-03..2025-01-31` (`334`d) → Untouched OOS = `2025-02-03..2026-12-07` (`464`d).

### A. Individual PCA-Neutralized Sleeves (Untouched 22-Month OOS)

| Universe & Sleeve | Lag / Rebal | IS SR (`5 bp`) | OOS SR (`5 bp`) | OOS CAGR (1x) | OOS Max DD | `2x`-Cost (`10 bp`) SR | OOS Gross SR |
|---|---|---:|---:|---:|---:|---:|---:|
| **Broad 2,150** `E3_PCA_Peer_FINRA_Short20d` | `2d / 21d` | **`+1.31`** | **`+0.58`** | `+1.6%` (`+3.2%` @2x) | `-3.7%` (`-7.2%` @2x) | **`+0.34`** | **`+0.92`** |
| **Broad 2,150** `E2_PCA_Residual_Mom_126_21` | `1d / 21d` | `+0.00` | `+0.53` | `+5.2%` | `-9.3%` | `+0.48` | `+0.61` |
| **Broad 2,150** `E6_Idio_Efficiency_Trend60d` | `1d / 10d` | `-0.27` | `+0.46` | `+3.8%` | `-9.3%` | `+0.36` | `+0.60` |
| **Broad 2,150** `E1_PCA_StatArb_Rev5d` | `1d / 3d` | `-0.11` | `-0.76` | `-4.4%` | `-12.9%` | `-1.72` | `+0.26` |
| **Kalshi 100** `E6_Idio_Efficiency_Trend60d` | `1d / 10d` | **`+0.71`** | **`+0.92`** (`+0.96` @2bp) | **`+11.8%`** | `-11.1%` | **`+0.84`** | — |
| **Kalshi 100** `E2_PCA_Residual_Mom_126_21` | `1d / 21d` | **`+0.35`** | **`+0.86`** (`+0.88` @2bp) | **`+11.4%`** | `-13.9%` | **`+0.82`** | — |
| **Kalshi 100** `E3_PCA_Peer_FINRA_Short20d` | `2d / 21d` | `-1.45` | `+1.40` (`+1.46` @2bp) | `+11.2%` | `-7.8%` | `+1.32` | — |

### B. IS-Fitted Regularized Fractional Kelly Portfolios (Frozen Untouched OOS)

| Portfolio | Venue / Constraints | IS SR | OOS SR | OOS CAGR | OOS Vol | OOS Max DD | OOS Beta | `2x`-Cost OOS SR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Core4_FINRA_RegKelly_RegT_Netted10k`** (Wave 3) | IBKR `\$10k` Reg-T, Live SLB, `0` day trades | `+1.96` | **`+2.07`** | **`+24.1%`** | `10.7%` | **`-8.3%`** | `-0.02` | **`+1.71`** |
| **`Kalshi100_PCA_2x_5bp`** (`E2 + E6`, NEW) | Kalshi 100 Perps, `2x` gross, `0%` PDT/borrow | `+0.70` | **`+0.97`** | **`+23.1%`** | `24.6%` | `-21.4%` | `-0.06` | **`+0.89`** (`+20.9%` CAGR) |
| **`Kalshi100_PCA_3x_5bp`** (`E2 + E6`, NEW) | Kalshi 100 Perps, `3x` gross, `0%` PDT/borrow | `+0.70` | **`+0.97`** | **`+33.6%`** | `37.0%` | `-30.8%` | `-0.09` | — |
| **`Broad_PCA_RegT_2x_5bp`** (`E3`, `N=2,150`) | Survivor-Free US Equities, `2x` gross, Live SLB | `+1.31` | **`+0.58`** | `+3.2%` | `5.6%` | **`-7.2%`** | `-0.06` | `+0.34` |

---

## 3. The Brutally Honest Mathematics of 100x (`wave5_ensemble_and_100x_math.json`)

For a portfolio with net annualized Sharpe $S$, risk-free rate $r_f = 4\%$, and annualized volatility $\sigma$, continuous-time compounded log-growth is $g(\sigma) = r_f + S\sigma - \tfrac{1}{2}\sigma^2$, expected time to 100x is $T_{100\text{x}} = \ln(100)/g$, and analytical barrier probability of ever suffering a $\ge 50\%$ peak-to-trough drawdown is $P(\text{DD}\ge 50\%) = 0.5^{2g/\sigma^2}$ `[inference]`:

| Net Portfolio Sharpe | Sizing Regime | Target Vol | Expected CAGR | Years to 10x | **Years to 100x** | Prob of `>= 50%` DD |
|---:|---|---:|---:|---:|---:|---:|
| `1.0` | `30%` Vol Cap | `30%` | `+34.3%` | `7.8 yr` | `15.6 yr` | `1.1%` |
| `1.0` | Full Kelly | `100%` | `+71.6%` | `4.3 yr` | `8.5 yr` | **`47.3%`** (near coin-flip crash) |
| **`2.0`** *(our verified `Core4_FINRA`)* | **`30%` Vol Cap** | `30%` | **`+81.3%`** | **`3.9 yr`** | **`7.7 yr`** | **`< 0.1%`** |
| **`2.0`** | **Half-Kelly (`50%` Cap)** | `50%` | **`+149.7%`** | **`2.5 yr`** | **`5.0 yr`** | **`0.6%`** |
| **`2.5`** *(3+ orthogonal sleeves)* | **`30%` Vol Cap** | `30%` | **`+110.6%`** | **`3.1 yr`** | **`6.2 yr`** | **`< 0.1%`** |
| **`2.5`** | **Half-Kelly (`50%` Cap)** | `50%` | **`+220.6%`** | **`2.0 yr`** | **`4.0 yr`** | **`0.2%`** |
| **`3.0`** *(multi-venue + intraday WS)* | **Half-Kelly (`50%` Cap)** | `50%` | **`+311.6%`** | **`1.6 yr`** | **`3.3 yr`** | **`< 0.1%`** |

### Concrete Action Plan to Compound Toward 100x Without Blowing Up `[opinion]`
1. **Stop fighting HFTs in `1 bp` passive MM with slow REST bots.** Slow REST market making bleeds even in high-vol windows (`-\$4.40` OOS). Only re-enter passive MM when we build a **sub-50ms WebSocket cross-venue lead-lag quoter** (Databento/Massive live NBBO leading Kalshi WS) OR deploy `binary_mm_engine.py` on **wide-spread (`200–500 bp`) Kalshi prediction markets** where spreads actually exceed fees!
2. **Deploy our TWO verified zero-leakage, cost-resilient books side-by-side (near-zero correlation):**
   - **IBKR `\$10k` Account:** `Core4_FINRA_RegKelly_RegT_Netted10k` (**OOS SR `+2.07`**, `-8.3%` DD, PDT-safe).
   - **Kalshi `\$100` → Scale Account:** `Kalshi100_PCA_IdioTrend` (**OOS SR `+0.97`**, `+23.1%` CAGR @2x / `+33.6%` @3x, `2x`-cost SR `+0.89`, `0%` PDT, `0%` HTB locate fees, fractional sizing down to `\$1–\$5`/leg!).
3. **Next Sharpe-Boosting Wave (to push Combined Portfolio Sharpe from `~2.1` → `2.5–3.0+`):**
   - Pull `$0.00` **Databento `EQUS.MINI` `ohlcv-1m`** (`10–50` liquid ETFs/semis/tech) for **15:50 MOC imbalance / opening-auction PEAD** (orthogonal intraday equity sleeve).
   - Wire **Live WebSocket Cross-Venue Lead-Lag** (Coinbase/Binance spot WS + Massive/IBKR NBBO → Kalshi WS) to capture the RTH tight-spread microstructure edge (`+2.05` OOS SR) before the `<1h` alpha decays.
   - Paste `KALSHI_API_KEY_ID` into `work/.env` to start live `\$100` execution on Kalshi Perps (and open IBKR Paper Gateway `DU*` for `Core4_FINRA` paper-to-live verification).
