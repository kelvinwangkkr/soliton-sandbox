# Step 11: Three-Pillar Kalshi Architecture — Live Perps Book (Pillar 1), Wide-Spread Binary MM Backtest (Pillar 2) & Thematic Catalyst Pairs (Pillar 3)

**Date:** 9 December 2026  
**Branch:** `gemini/monday-prep-20261206`  
**Evidence tags:** `[file]` = verified directly in repository scripts/outputs; `[inference]` = computed from backtests/live checks; `[opinion]` = quantitative researcher judgment.  
**Data compliance:** Zero API keys, zero raw licensed vendor rows, and zero account secrets appear in this report or any committed file (`AGENTS.md`).

---

## Executive Summary: All 3 Pillars Built & Tested

1. **Pillar 1 — Systematic Cross-Sectional Factor Book (`Kalshi100_PCA_IdioTrend`, LIVE on `\$100` Margin):**
   - **12 / 12 live legs filled passively (`6L / 6S`, `\$200` gross, `100%` dollar-neutral)** at Kelvin's actual **`2.0 bps` live maker fee** (`\$0.0028–\$0.0035`/leg) `[file]`.
   - At real `2.0 bps` maker fees, `Kalshi100_PCA_IdioTrend` (`2.0x` gross) posts **22-month OOS Sharpe `+1.01`, CAGR `+24.5%`, Max DD `-21.1%`** `[file]`.
2. **Pillar 2 — Wide-Spread Kalshi Binary Prediction-Market MM (`test_20_kalshi_binary_mm_backtest.py` + `kalshi_binary_mm_runner.py`):**
   - **First positive aggregate OOS market-making result of the entire project** (unlike `0.3–3 bp` HFT-dominated perps, long-dated binary events trade **`4¢–7¢` (`400–2,000 bps`) wide**) `[file]`.
   - Trade-by-trade walk-forward (`60%` IS → `40%` untouched OOS, `5`-contract quotes, `\$6` max risk budget, full `0.0175*p*(1-p)` Kalshi binary maker fee):
     - **IS-Selected Winners (`IS > 0`, zero OOS peeking):** `KXBLUESPACEX-30` (**IS `+\$0.90` → OOS `+\$0.81` net of fees / `+\$1.18` zero-fee, `97` fills, Max DD `-\$0.14`**!) + `KXTAIWANLVL4-29JAN01` (**IS `+\$0.33` → OOS `+\$0.08` net / `+\$0.14` zero-fee**) = **`+\$0.89` net OOS (`+14.8%` on `\$6` risk budget!)** `[file]`.
     - **IS Gate Rejected Losers Automatically:** `KXPNP` (`IS -\$3.39`) and `KXMILLENNIUMALL` (`IS -\$0.40`) were rejected strictly on IS `[file]`.
   - Live dry-run quoter verified against Kelvin's `\$260.11` main Kalshi wallet: [kalshi_binary_mm_runner.py](file:///c:/Users/kelvi/dev/NEONSOLITON/execution/kalshi_binary_mm_runner.py).
3. **Pillar 3 — Thematic + `hfbestideas` Convergence + Quant-Confirmed Catalyst Pairs (`test_21_thematic_catalyst_pairs.py` + `kalshi_thematic_catalyst_runner.py`):**
   - Combines **SemiAnalysis**, **Stratechery**, **Conference/Macro Catalysts**, **`hfbestideas` Hedge-Fund Letter Convergence**, and an **optional Grok `XAI_API_KEY` X/Twitter hook** with a **strict causal `20d/60d` trend cutoff** (zeroes out broken narratives automatically) `[file]`.
   - **Brutally Honest Backtest Lesson (`2023-10..2026-12`, `2.0 bp` maker, `E3.1` leakage = `0.0`):**
     - Static 4-Theme Basket: **IS SR `+2.51` → Untouched OOS SR `+0.37` (`+4.1%` CAGR, `-17.8%` DD)** — proves famous static themes decay heavily from crowding `[file]` `[inference]`.
     - Quant-Confirmed Dynamic Allocator: **IS SR `+2.00` → OOS SR `+0.17`**, **HOWEVER** OOS correlation to Pillar 1 is only **`+0.167`**, cutting combined `65% P1 + 35% P3` Max DD by **30%** (`-21.1%` → **`-14.9%`**) with exact **`0.00` SPY beta** `[file]`.
     - **Takeaway `[opinion]`:** Keep Pillar 3 capped as a **`<= 25%` satellite catalyst sleeve** (never replacing our `2.08` SR systematic core), and plug `XAI_API_KEY` into `work/.env` if you want real-time X/Twitter narrative velocity scoring via Grok.

---

## Pillar 2 Walk-Forward Leaderboard (`test_20`, Real Historical Kalshi Binary Prints)

| Binary Contract | Total Prints | IS Net PnL (`\$`) | Untouched OOS Net (`w/ Fee`) | OOS Max DD | OOS Net (`0-Fee`) | IS Gate |
|---|---:|---:|---:|---:|---:|---|
| **`KXBLUESPACEX-30`** | `525` | **`+\$0.90`** (`119f`) | **`+\$0.81`** (`97f`) | **`-\$0.14`** | **`+\$1.18`** | **PASS** |
| **`KXTAIWANLVL4-29JAN01`** | `123` | **`+\$0.33`** (`27f`) | **`+\$0.08`** (`16f`) | `-\$0.19` | **`+\$0.14`** | **PASS** |
| `KXMILLENNIUMALL-40-28JAN01` | `189` | `-\$0.40` (`50f`) | `-\$0.21` (`49f`) | `-\$0.61` | `-\$0.03` | REJECTED (IS `< 0`) |
| `KXPNP-32-28JAN01` | `993` | `-\$3.39` (`139f`) | `-\$0.49` (`127f`) | `-\$1.76` | `+\$0.04` | REJECTED (IS `< 0`) |
| **Total (All 4)** | `1,830` | `-\$2.56` | **`+\$0.19`** | — | **`+\$1.33`** | — |
| **IS-Selected Portfolio (`2` winners)** | `648` | **`+\$1.23`** | **`+\$0.89`** | **`-\$0.19`** | **`+\$1.32`** | **PROMOTED** |

---

## Pillar 3 Live December 2026 Theme Signals (`test_21`, as of `2026-12-07`)

| Theme Pair (Kalshi Single-Stock Perps) | IS SR (`2x`) | OOS SR (`2x`) | Live `20/60d` Signal | Status | Satellite Weight |
|---|---:|---:|---:|---|---:|
| `T4_Biopharma_Innovation_vs_LegacyPharma` | `+1.63` | **`+0.53`** | **`+0.897`** | ACTIVE | `49.4%` |
| `T2_PaymentRails_vs_CreditBanks` | `-0.53` | `-0.08` | **`+0.858`** | ACTIVE | `30.5%` |
| `T1_AI_Compute_Cyber_vs_LegacyWFE_SW` | `+2.39` | **`+0.36`** | **`+0.846`** | ACTIVE | `20.1%` |
| `T3_AI_Power_Electrification_vs_LegacyOil` | `+2.11` | `+0.05` | **`-0.306`** | **CUT (`0%`)** | `0.0%` |
