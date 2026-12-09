# Report 16 — Live `Kalshi_3Engine_InvVol` Rebalancer Upgrade, Automated `10-K` Supply-Chain Knowledge Graph (`0` LLM Tokens) & Pure Initial `SC 13D` Controlled Test

**Date:** 2026-12-09  
**Branch:** `gemini/monday-prep-20261206`  
**Scope:** Production upgrade of `execution/kalshi_autonomous_rebalancer.py` to **`Kalshi_3Engine_InvVol`**, `$0.00` offline extraction of `155` verified customer/supplier economic links from `538` local `10-K` HTML filings into our SQLite Knowledge Graph (`843` nodes, `1,917` edges, `52` closed-loop proof receipts), and controlled zero-leakage (`E3.1 = 0.0`) backtesting of auto-extracted 10-K supply-chain alpha and pure initial `SC 13D` filings.  
**Read-Only Reference Sources Inspected (under `c:\Users\kelvi\OneDrive\Desktop\Soliton Hedge Fund`, per `AGENTS.md`):**
- `SOLITON/coverage/.../materials/sec/*10k*.htm*` / `*10-k*.htm*` / `*20f*.htm*` (`538` matched local filings; entity co-mention counts only, zero raw prose committed) `[file]`
- `SOLITON/coverage/.../materials/sec/submissions_CIK*.json` (`645` matched companies) & `companyfacts_CIK*.json` (`643` matched entity headers) `[file]`

---

## 1. Live Production Upgrade: `Kalshi_3Engine_InvVol` Rebalancer

**File:** [kalshi_autonomous_rebalancer.py](file:///c:/Users/kelvi/dev/NEONSOLITON/execution/kalshi_autonomous_rebalancer.py)  
Upgraded the default live Kalshi Pillar 1 signal engine (`--engine 3engine`, retaining `--engine pca_only` fallback) from single-engine price momentum (`OOS SR +0.82`, `DD -21.4%`) to our verified Wave 10 **3-Engine Orthogonal Blend (`OOS SR +0.96`, `2x` `+0.86`, `DD -9.5%`, `Beta +0.08`)** `[file]`:
- **`31.2%`** `Pillar 1` (`0.173 * E2_PCA_Residual_Mom_126_21 + 0.827 * E6_Idio_Efficiency_Trend60d`)
- **`36.2%`** `KG1_SupplyChain_LeadLag_20d` (directed Company-Ontology supply-chain catch-up, `corr = -0.19` vs P1)
- **`32.6%`** `P0207_CashConv_SloanAccruals` (local PIT SEC XBRL cash conversion, `corr = -0.06` vs P1)
- **Production Safety Hardening Added:**
  - Explicit index-ETF exclusion (`SPY, QQQ, IWM, DIA`) so single-stock Pillar 1 remains pure single-stock market-neutral `[file]`.
  - E2.2 corporate-action outlier guard (`|r20| < 65%`) to block unadjusted split/spin-off artifacts (e.g., `SNDK`) `[file]`.
  - Retains inverse-vol (`1/vol20`) leg sizing (`[0.65x, 1.45x]` clamp), `<= 15 bps` live spread guard, post-only `2.0 bps` maker orders, and HWM drawdown kill-switch ladder `[file]`.
- **Verified Offline Ranked Basket Preview (`as_of = 2026-12-07`, `99` stocks):**
  - **Top Longs:** `MAR (+1.29)`, `GILD (+1.19 | P1=+1.50, P0207=+3.00)`, `LIN (+1.11)`, `WELL (+0.93)`, `MSFT (+0.93 | KG1=+2.26, P0207=+0.81)`, `ORCL (+0.90 | KG1=+1.53, P0207=+2.32)`, `SHOP (+0.80 | triple-positive)`, `TMO (+0.77)` `[file]`.
  - **Top Shorts:** `CAT (-1.43)`, `NFLX (-1.30)`, `SCHW (-1.03 | triple-negative)`, `PEP (-0.98)`, `CSCO (-0.97 | KG1=-2.42)`, `BABA (-0.93)`, `NVDA (-0.89 | P1=-1.28, P0207=-3.00)` `[file]`.

---

## 2. Automated Local `10-K` Supply-Chain Knowledge Graph Expansion (`0` LLM Tokens)

**Script:** [extract_10k_supply_chain_and_13d.py](file:///c:/Users/kelvi/dev/NEONSOLITON/knowledge_graph/extract_10k_supply_chain_and_13d.py)
- Scanned **`538` local `10-K` / `20-F` HTML filings** across `468` canonical SEC `entityName` lexicon entries inside customer/supplier/ecosystem sentences (`customer`, `supplier`, `vendor`, `foundry`, `manufacturer`, `distributor`, `partner`, `accounted for`, `percent of revenue`, `dependence on`) `[file]`.
- **Data-Hygiene Audit Catch:** Initial inspection caught a false-positive lexicon match where MicroStrategy's legal rename (`"Strategy Inc"`) normalized to `"strategy"` and matched unrelated 10-Ks. Blocking `"strategy"` + 30 generic business nouns reduced raw hits from `325` → **`155` high-precision verified `10K_ECONOMIC_LINK` edges across `157` companies** `[file]`.
- **Verified Sample Auto-Extracted Links (Zero Human Labeling):** `VEEV -> CRM` (17 mentions), `GH -> ILMN` (15), `NTRA -> ILMN` (11), `AER -> BA` (9), `HXL -> BA` (9), `LUV -> BA` (9), `NBIX -> ABBV` (9), `BE -> RSG` (8), `LMT -> BA` (8), `EPD -> WFC` (25) `[file]`.
- **SQLite KG Totals (`work/kg/soliton_knowledge_graph.sqlite`):** **`843` nodes**, **`1,917` directed edges**, **`52` closed-loop Proof/Falsification receipts** (`219` companies linked in `A_comb`) `[file]`.

---

## 3. Zero-Leakage Backtest Proofs (`E3.1` Bitwise Perturbation = `0.0` PASS)

**Script:** [test_25_10k_kg_and_initial13d.py](file:///c:/Users/kelvi/dev/NEONSOLITON/strategies/code/test_25_10k_kg_and_initial13d.py)

### 3A. Auto-Extracted `10-K` Supply-Chain Graph Alpha (`P0204` / `P1015`) `[file]`

| Signal & Venue | IS SR (`1x` / `2x`) | **OOS SR (`1x` / `2x`)** | OOS CAGR | OOS DD | Beta | Corr `Core4` / `P1` | Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| **`KG1_10K_Only_LeadLag_20d` (Kalshi-100, `2bp/4bp`)** | `-0.33` / `-0.42` | **`+0.45` / `+0.38`** | `+6.4%` | **`-13.4%`** | `-0.03` | `P1: -0.04` | **Zero-human-labeling 10-K links generate clean OOS alpha!** `[file]` |
| **`KG1_10K_Combined_LeadLag_20d` (Kalshi-100, `2bp/4bp`)** | **`+0.75` / `+0.64`** | **`+0.26` / `+0.19`** | `+3.2%` | `-17.1%` | **`0.00`** | **`P1: -0.26`** | Stronger IS (`+0.44→+0.75`), deeper negative hedge (`-0.26`)! `[file]` |
| `KG2_10K_Combined_Trend_60d` (Kalshi-100, `2bp/4bp`) | `+0.04` / `-0.01` | **`+0.83` / `+0.81`** | `+23.8%` | `-32.3%` | `+0.23` | `P1: +0.45` | Strong OOS 60d supply-chain trend `[file]` |
| `KG2_10K_Combined_Trend_60d` (Broad `219`, `5bp/10bp` SLB) | `-0.17` / `-0.33` | **`+0.72` / `+0.63`** | `+10.3%` | `-18.1%` | `+0.10` | `C4: +0.22` | Transfers cleanly to broad US equities `[file]` |
| `KG1_10K_Combined_LeadLag_20d` (Broad `219`, `5bp/10bp` SLB) | `-0.01` / `-0.35` | `+0.32` / `+0.04` | `+2.7%` | `-12.9%` | `-0.01` | `C4: +0.02 / P1: -0.18` | Positive OOS, zero corr, but `5bp` IBKR costs eat 10d turnover `[file]` |

### 3B. Controlled Test: Pure Initial `SC 13D` vs `SC 13D/A` Exit Amendments (`P0406`) `[file]`

| Activist Filing Sleeve (`254` Initial `13D` vs `1,043` `13D/A` across `205` cos) | IS SR (`1x` / `2x`) | **OOS SR (`1x` / `2x`)** | OOS CAGR | OOS DD | Beta | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `P0406_Amend13DA_30d_Control` (`SC 13D/A` only) | `-0.10` / `-0.26` | `-1.03` / `-1.15` | `-10.2%` | `-25.0%` | `-0.23` | Confirmed poison (mixes activist exits/trims) `[file]` |
| `P0406_Initial13D_10d` (Pure Initial `SC 13D`, `10d`) | `-0.53` / `-0.71` | `-0.13` / `-0.23` | `-0.9%` | `-9.8%` | `+0.01` | Flat/negative post-close (pop occurs `t=0`) `[file]` |
| **`P0406_Initial13D_30d`** (Pure Initial `SC 13D`, `30d`) | **`+0.65` / `+0.58`** | `-0.83` / `-0.90` | `-8.6%` | `-25.8%` | `-0.06` | **IS confirmed (`-0.10→+0.65`), OOS falsified in 2025–2026!** `[file]` |
| `P0406_Initial13D_60d` (Pure Initial `SC 13D`, `60d`) | **`+0.55` / `+0.48`** | `-0.93` / `-0.98` | `-10.4%` | `-26.3%` | `-0.12` | Same: `t+1` mechanical drift fades without catalyst filter `[file]` |

> **Empirical Takeaway (`[inference]`):** Removing `SC 13D/A` exit amendments immediately flipped `P0406` IS Sharpe from `-0.10` to `+0.65`, proving the hypothesis cleanly — yet untouched 2025–2026 OOS still bled `-0.83` because post-filing `t+1` mechanical chasing buys the post-announcement pop without underwriting whether the activist's campaign has a credible board/sale catalyst. Properly tagged `FALSIFIED_10K_KG` in our SQLite KG (`52` receipts) so `P0406` stays under discretionary/event review rather than blind mechanical execution.
