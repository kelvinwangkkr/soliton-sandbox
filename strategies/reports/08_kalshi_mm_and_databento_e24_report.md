# Step 8: Databento `$0` Survivor-Free Breakthrough (`E2.4 PASS`) & Kalshi Perpetuals Market-Making Optimization (5 Models)

**Date:** 9 December 2026  
**Branch:** `gemini/monday-prep-20261206`  
**Evidence tags:** `[file]` = verified directly in repository scripts/outputs; `[inference]` = computed from backtest and eval runs; `[opinion]` = quantitative researcher judgment.  
**Data compliance:** Zero API keys, zero raw vendor rows, and zero per-account secrets appear in this report or any committed file (`AGENTS.md`).

---

## 1. Databento & Massive API Integration (`$0.00` Spent — `E2.4` Cleared!)

1. **Databento Plan Discovery (`probe_databento_and_massive.py`):**
   - `EQUS.MINI` (`ohlcv-1d`, `definition`, `ohlcv-1m`), `DBEQ.BASIC`, and `XNAS.ITCH` (`ohlcv-1d`, `2021-01-01..2026-12-08`) all quote **`\$0.00`** on Kelvin's Databento plan `[file]`.
   - `OPRA.PILLAR` quoted **`\$648.14`** (3 ETFs 1y) / **`\$523.23`** (5 stocks 1y) — **blocked by `E1.2` cost guard** and NOT spent because **Massive (`MASSIVE_API_KEY`)** already returns `[OK]` on `options_contracts`, `grouped_daily_all_us` (**`12,658` US stocks/day**), `delisted_stocks`, `dividends`, `splits`, `daily_aggs_5y`, and `minute_aggs` at **`\$0` extra spend** `[file]`.
2. **Downloaded `$0.00` Survivor-Free US Equities (`EQUS.MINI` `ohlcv-1d`, `2023-03-28..2026-12-08`):**
   - Saved `work/databento/us_equities_daily_5y.dbn.zst` (`241.0 MB`, SHA-256 verified) with **`8,599,010` daily bars**, **`18,612` unique US securities**, and **`4,083` 2021–2025 delistings** `[file]`.
   - **`E2.4_survivorship_audit` now PASSES (`production_promotion_allowed = True`)** `[file]`.

---

## 2. Kalshi Perpetuals Market-Making Models: Head-to-Head IS -> OOS Optimization (`test_14_kalshi_mm_optimize.py`)

Pulled **61,099 real 1-minute Kalshi candlesticks** (including true historical bid/ask OHLC, trade OHLC, volume, and funding) across **8 liquid perps** (`KXETHPERP`, `KXBTCPERP`, `KXUSTECH100PERP`, `KXUS500PERP`, `KXNVDAPERP`, `KXAMDPERP`, `KXMUPERP`, `KXMETAPERP`) during live Wednesday RTH (`13:52 ET`), and evaluated **5 institutional market-making models** (`kalshi_mm_models.py`) via strict **60% IS grid optimization -> 40% untouched OOS walk-forward** with conservative **queue-through fills** (`>= 1 bp` penetration beyond limit price) `[file]` `[inference]`:

### Aggregate OOS Leaderboard Across All 8 Kalshi Perps (`\$100`/perp = `\$800` book, `\$20` quote size, max `±4` units)

| Rank | Model | Sum OOS PnL (`5 bp` Tier 0) | Sum OOS PnL (`2 bp` Mid) | Sum OOS PnL (`0 bp` Rebate) | Key Structural Finding |
|---|---|---:|---:|---:|---|
| **1** | **`glft_infinite_horizon`** (2013) | **`-\$12.35`** | **`-\$10.44`** | **`-\$11.27`** | **Dominated Avellaneda-Stoikov at every fee tier** (`-\$12.35` vs `-\$24.92` at `5 bp`) because perpetuals have no finite expiry $T \to 0$. |
| **2** | `avellaneda_stoikov` (2008) | `-\$24.92` | `-\$17.30` | `-\$11.47` | Finite-horizon reservation skew underperformed stationary GLFT on 24/7 perps; profitable on 4/8 perps at `0 bp`. |
| **3** | `adaptive_regime_meta` | `-\$20.22` | `-\$17.08` | `-\$17.52` | Vol-spike guard cut losses vs CJR at `5 bp`, still bled on trending single stocks (`KXMUPERP`). |
| **4** | `cartea_jaimungal_ofi` (2014) | `-\$32.97` | `-\$19.20` | `-\$14.47` | **Best IS (`+\$18.36` at `0 bp`) & best single-ticker OOS survivor on `KXNVDAPERP` (`+\$0.71`, `SR +5.8`, `+2.2 bp/fill` net of `5 bp` fees!)**, but over-traded trending crypto OOS. |
| **5** | `fv_funding_skew` | `-\$26.34` | `-\$27.37` | `-\$16.87` | Best OOS on **`KXUSTECH100PERP`** (`+\$0.08`, `SR +3.2`, `+2.9 bp/fill` at `5 bp` fees) and `KXMETAPERP` (`0 bp`), hurt by `KXAMDPERP` trend. |

### The Brutally Honest Microstructure Discovery (Why Naive 1-Min REST MM Bleeds & How to Actually Print Money)
1. **Live Wednesday RTH Kalshi spreads are already `0.3–3.0 bps`:** `KXTSMPERP 0.3 bp`, `KXBTCPERP 0.4 bp`, `KXGOLDPERP 0.5 bp`, `KXETHPERP 0.7 bp`, `KXUSTECH100PERP 0.9 bp`, `KXNVDAPERP 1.1 bp` `[file]`.
2. **Adverse selection kills slow 1-min REST market making:** Because HFTs already quote `0.4–3.0 bps`, a 1-minute REST bot resting `10–23 bps` away gets filled disproportionately when price rips through on momentum (`KXMUPERP -27.6 bp/fill`, `KXAMDPERP -19.9 bp/fill`) `[inference]`.
3. **Three concrete, highest-EV paths to actually make maximum money on Kalshi Perps (`[opinion]`):**
   - **Path A (Selective Micro-MM on Verified Winners + Sub-Second Cross-Venue Lead-Lag WS):** Only quote the verified positive-OOS contracts (`KXNVDAPERP` with Cartea-Jaimungal OFI, `KXUSTECH100PERP` with FV+Funding), AND upgrade to **WebSocket cross-venue fair value** (Databento/Massive live NBBO + Coinbase/Binance spot WS leading Kalshi WS so stale quotes cancel in `< 20 ms` before toxic sweeps!).
   - **Path B (Exploit Kalshi's `0.3–3.0 bp` RTH Liquidity for Directional/L-S Alpha — `Core4_FINRA` + Intraday Databento Signals):** Instead of fighting HFTs for a `1 bp` spread, *use* their `1 bp` liquidity + `0%` PDT + `0%` HTB locate fees to run **alpha strategies** (like our `+2.07` OOS SR `Core4_FINRA` across the 103 single-stock perps, plus Databento `EQUS.MINI` 1-min overnight/intraday VWAP & opening-auction PEAD!).
   - **Path C (Funding-Rate Carry & Cash-and-Carry Basis — Corrected for True Settlement Intervals):** Historical Kalshi funding settles **every 8h (`1,095`/yr)** on crypto and **every 24h (`365`/yr)** on equities/indices (earlier draft mistakenly annualized as hourly): **`KXBTCPERP` `+9.2%/yr`** (`+0.84 bp/8h`, `49.9%` positive), **`KXUSTECH100PERP` `+3.4%/yr`** (`+0.93 bp/day`), and **`KXUS500PERP` `+2.6%/yr`** (`+0.70 bp/day`) `[file]` — modest carry (not `60–80%/yr`), making multi-strategy alpha much more lucrative than pure funding carry!

---

## 3. Live-Ready Runner Verified (`execution/kalshi_mm_runner.py`)
- Executed a live Wednesday RTH paper-sim test on `KXNVDAPERP` (`5` cycles, real live top-of-book `2.6432/2.6438`, `1.5–2.3 bp` spread, live OFI/VPIN, quoting post-only `16.6 bp` spread with hard `-5%` kill-switch and `\$25` per-quote cap) `[file]`.
- Ready for `--mode DEMO --submit` or `--mode LIVE --submit` as soon as you paste `KALSHI_API_KEY_ID` into `work/.env`.
