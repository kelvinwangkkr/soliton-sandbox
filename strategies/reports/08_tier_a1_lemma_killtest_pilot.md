# SOLITON Tier A1 Lemma Kill-Test Pilot Report (Top 5 Measurable Lemmas)

**Run Date:** `2026-12-06` | **Pre-Registration:** `strategies/reports/prereg_tier_a1_lemmas_20261206.json`
**Universe:** `184` US equities (5yr prices/earnings), `45` core names (2yr daily consensus), `45` core names (SEC EDGAR supply filings)

> **PROTOTYPE_UNIVERSE_SURVIVORSHIP_WARNING:** This pilot runs on SOLITON's current local panel (`panel_us_v1.pkl`, active/surviving names). Per Monsoon's Dec 3 design (`news_to_trades_design_monsoon_20261203.md` §5) and `B_design.md` §3, definitive certification requires `t >= 3.0` and `N >= 440` independent events on Raj's survivorship-free 1,000+ name Postgres panel (`E2.4`). Aggregate statistics only — zero raw licensed vendor figures included.

## Results Summary (All 5 Pre-Registered Lemmas)

| Lemma | Window | Type | N (Clusters) | Gross CAR (bps) | Cost (bps) | Net CAR (bps) | Hit % | Payoff | Cluster t | Early → Recent (bps) | Verdict |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **P0318** | `[T-20..T-1] pre-print only` | Tier_A1_Oracle | 231 (54) | +139.0 | 19.4 | **+119.6** | 54.5% | 1.09x | **+1.57** | +444 (88) → -80 (143) | `SURVIVES_TO_BROAD_UNIVERSE` |
| **P0318** | `[T-20..T+1] through print` | Tier_A1_Oracle | 231 (54) | +628.2 | 19.5 | **+608.7** | 65.8% | 1.32x | **+3.59** | +876 (88) → +444 (143) | `SURVIVES_TO_BROAD_UNIVERSE` |
| **P0213** | `[T+2..T+42] long-only` | Tier_A2_PIT_Tradable | 49 (24) | +177.2 | 20.0 | **+157.2** | 44.9% | 1.56x | **-0.05** | +146 (22) → +166 (27) | `KILL_CANDIDATE` |
| **P0213** | `[T+2..T+42] L/S` | Tier_A2_PIT_Tradable | 60 (30) | +84.1 | 23.7 | **+60.4** | 46.7% | 1.25x | **-0.11** | +165 (27) → -25 (33) | `KILL_CANDIDATE` |
| **P0204** | `[T_peer+2..T_self+1] Tier A1 Consensus Oracle` | Tier_A1_Oracle | 167 (56) | +403.6 | 21.3 | **+382.3** | 58.1% | 1.31x | **+2.81** | +216 (74) → +514 (93) | `SURVIVES_TO_BROAD_UNIVERSE` |
| **P0204** | `[T_peer+2..T_self+1] Tier A2 Naive Peer-Follow` | Tier_A2_Baseline | 1643 (197) | -22.8 | 24.1 | **-46.9** | 48.8% | 0.97x | **-0.86** | -36 (781) → -57 (862) | `KILL_CANDIDATE` |
| **P0301** | `[T+2..T+42] Small-Miss Oracle (cons > -3%)` | Tier_A1_Oracle | 50 (26) | -94.9 | 20.5 | **-115.4** | 46.0% | 0.95x | **-0.01** | -240 (20) → -32 (30) | `KILL_CANDIDATE` |
| **P0301** | `[T+2..T+62] Small-Miss Oracle (cons > -3%)` | Tier_A1_Oracle | 50 (26) | -145.4 | 20.5 | **-165.9** | 36.0% | 1.40x | **-0.75** | -294 (20) → -81 (30) | `KILL_CANDIDATE` |
| **P0301** | `[T+2..T+42] Naive Buy-All-Drops Baseline (5yr)` | Tier_A2_Baseline | 718 (159) | -32.9 | 20.5 | **-53.4** | 43.2% | 1.20x | **+0.26** | -162 (343) → +46 (375) | `KILL_CANDIDATE` |
| **P0315_P0611** | `[T-10..T-1] Pre-Filing Short (Oracle)` | Tier_A1_Oracle | 91 (53) | -222.3 | 18.9 | **-241.2** | 49.5% | 0.51x | **-1.41** | -154 (9) → -251 (82) | `KILL_CANDIDATE` |
| **P0315_P0611** | `[T+1..T+21] Post-Supply Reversal Long` | Tier_A2_PIT_Tradable | 92 (54) | +196.8 | 16.5 | **+180.3** | 53.3% | 1.37x | **+1.67** | +79 (9) → +191 (83) | `SURVIVES_TO_BROAD_UNIVERSE` |
| **P0315_P0611** | `[T+1..T+41] Post-Supply Reversal Long` | Tier_A2_PIT_Tradable | 91 (53) | +374.6 | 16.5 | **+358.1** | 54.9% | 1.39x | **+1.95** | +316 (9) → +363 (82) | `SURVIVES_TO_BROAD_UNIVERSE` |

## Interpretation & Next Steps

- **`SURVIVES_TO_BROAD_UNIVERSE`**: Net CAR `>= +50 bps` and week-clustered `t >= 1.5` (`N >= 15`) on pilot -> advance immediately to Raj's survivorship-free 1,000+ name Postgres panel (`E2.4`) once loaded next week.
- **`MARGINAL_NEEDS_BROAD_N`**: Directionally positive but underpowered on 46–213 pilot names -> hold pending broad universe (`N >= 440`).
- **`KILL_CANDIDATE`**: Zero or negative net return after costs even in pilot -> stop allocating research/skill time unless predicate is fundamentally redefined before re-testing.

## ASSUMPTIONS & SKIPPED CHECKS
- Cost model: empirical `half_spread` × 2 + `5.0` bps/leg impact + `100` bps/yr short borrow.
- Residual return benchmarked against `SPXT_Index` (full sector/factor residualization upgrades cleanly when Raj's 1,000+ name Postgres panel + factor returns land).
- SEC supply filings (`P0315/P0611`) strictly aligned to post-16:00 ET (20:00 UTC) next-session cutoff with 15-trading-day per-ticker deduplication.
- **Skipped (pending GCP Wave 1/2):** Survivorship-free delisted equities (`E2.4`), intraday 1–5m news timestamps, and 10-year consensus history across 1,000 names.
