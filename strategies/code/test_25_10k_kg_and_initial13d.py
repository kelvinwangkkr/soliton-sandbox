#!/usr/bin/env python3
"""Wave 11: Auto-Extracted 10-K Supply-Chain Graph Alpha & Pure Initial SC 13D Backtester.

Tests two $0 local SEC upgrades with strict zero-leakage (E3.1 bitwise perturbation = 0.0):
  1. Auto-Extracted 10-K Supply-Chain Graph (`10K_ECONOMIC_LINK` + hand-curated `A_vc`):
       - `KG1_10K_Only_LeadLag_20d`     : Pure zero-human-labeling 10-K co-mention links!
       - `KG1_10K_Combined_LeadLag_20d` : Unified 10-K + structured value-chain graph across 645+ stocks!
       - `KG2_10K_Combined_Trend_60d`   : 60d supply-chain momentum propagation across 645+ stocks!
     Tested on BOTH Broad Survivor-Free Equities (IBKR SLB, 5bp/10bp) AND Kalshi-100 (2bp/4bp).
  2. Pure Initial Schedule 13D Activist Filing Drift (`P0406_Initial13D_Only` — excludes `SC 13D/A` exits!):
       - Tested over 10d, 30d, and 60d post-filing windows vs `SC 13D/A` amendments alone.
  3. Closed-loop Proof/Falsification writeback into `work/kg/soliton_knowledge_graph.sqlite`!
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "strategies/code"))

import kg_company_ontology_signals as kg  # noqa: E402
import test_19_master_2sharpe_30cagr_portfolio as t19  # noqa: E402
import test_24_pit_sec_ontology_lemmas as t24  # noqa: E402

SURV_NPZ = ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz"
INIT13D_NPZ = ROOT / "work/data_clean/initial_sc13d_events_v1.npz"
KG_DB = ROOT / "work/kg/soliton_knowledge_graph.sqlite"
OUT_JSON = ROOT / "work/results/tenk_kg_and_initial13d_backtest.json"


def load_expanded_10k_matrices(syms: list[str]) -> dict[str, np.ndarray]:
    N = len(syms)
    t_idx = {s.upper(): i for i, s in enumerate(syms)}
    conn = sqlite3.connect(str(KG_DB))

    A_10k_only = np.zeros((N, N), dtype=np.float64)
    A_vc_hand = np.zeros((N, N), dtype=np.float64)
    vc_types = set(kg.VC_EDGE_TYPES)

    for src, dst, et, w in conn.execute("SELECT src, dst, edge_type, weight FROM edges WHERE src LIKE 'co:%' AND dst LIKE 'co:%'").fetchall():
        s = src.replace("co:", "").upper()
        d = dst.replace("co:", "").upper()
        if s not in t_idx or d not in t_idx or s == d:
            continue
        si, di = t_idx[s], t_idx[d]
        wf = float(w)
        if et == "10K_ECONOMIC_LINK":
            # Symmetric economic read-through (filing company `s` depends on / transacts with `d`)
            A_10k_only[si, di] = max(A_10k_only[si, di], wf)
            A_10k_only[di, si] = max(A_10k_only[di, si], 0.6 * wf)
        elif et in vc_types:
            A_vc_hand[di, si] = max(A_vc_hand[di, si], wf)
            A_vc_hand[si, di] = max(A_vc_hand[si, di], 0.5 * wf)
    conn.close()

    def _rn(M: np.ndarray) -> np.ndarray:
        rs = np.sum(M, axis=1, keepdims=True)
        return np.where(rs > 1e-9, M / np.maximum(rs, 1e-9), 0.0)

    A_comb = np.maximum(A_vc_hand, 0.85 * A_10k_only)
    return {
        "A_10k_only": _rn(A_10k_only),
        "A_comb": _rn(A_comb),
        "n_10k_linked": int(np.sum(np.sum(A_10k_only, axis=1) > 0)),
        "n_comb_linked": int(np.sum(np.sum(A_comb, axis=1) > 0)),
    }


def _build_decay_impulse(ev: np.ndarray, half_life: float) -> np.ndarray:
    T, N = ev.shape
    out = np.zeros((T, N), dtype=np.float64)
    dec = math.exp(-math.log(2.0) / max(half_life, 1.0))
    for t in range(1, T):
        out[t] = dec * out[t - 1] + ev[t]
    return out


def main() -> None:
    surv = np.load(SURV_NPZ, allow_pickle=True)
    i13 = np.load(INIT13D_NPZ, allow_pickle=True)
    dates = [str(d) for d in surv["dates"]]
    syms = [str(s).upper() for s in surv["symbols"]]
    ret = surv["ret"]
    close = surv["close"]
    dv = surv["dollar_vol"]
    slb = surv["slb_fee_bps"]
    k_mask = surv["is_kalshi_perp"].astype(bool)
    sc13d_init = i13["sc13d_init"]
    sc13d_amend = i13["sc13d_amend"]
    T, N = ret.shape

    mats = load_expanded_10k_matrices(syms)
    print(f"Loaded Expanded 10-K KG Matrices: 10K-Only linked={mats['n_10k_linked']}/{N} | Combined VC+10K linked={mats['n_comb_linked']}/{N}")

    vol20 = np.full((T, N), np.nan)
    vol60 = np.full((T, N), np.nan)
    adv20 = np.full((T, N), np.nan)
    for t in range(20, T):
        w20 = ret[t - 20 : t]
        d20 = dv[t - 20 : t]
        with np.errstate(all="ignore"):
            vol20[t] = np.where(np.sum(np.isfinite(w20), axis=0) >= 15, np.nanstd(w20, axis=0, ddof=1) * math.sqrt(252.0), np.nan)
            adv20[t] = np.where(np.sum(np.isfinite(d20), axis=0) >= 15, np.nanmean(d20, axis=0), np.nan)
    for t in range(60, T):
        w60 = ret[t - 60 : t]
        with np.errstate(all="ignore"):
            vol60[t] = np.where(np.sum(np.isfinite(w60), axis=0) >= 40, np.nanstd(w60, axis=0, ddof=1) * math.sqrt(252.0), np.nan)

    def _build_scores(c_mat: np.ndarray, v60_mat: np.ndarray, i_ev: np.ndarray, a_ev: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
        r20 = kg._ret_lb(c_mat, 20)
        r60 = kg._ret_lb(c_mat, 60)
        # E2.2 corporate-action outlier guard inside signal construction
        ra20 = np.where(np.isfinite(r20) & np.isfinite(v60_mat) & (v60_mat > 0.05) & (np.abs(r20) < 0.65), r20 / v60_mat, np.nan)
        ra60 = np.where(np.isfinite(r60) & np.isfinite(v60_mat) & (v60_mat > 0.05) & (np.abs(r60) < 1.50), r60 / v60_mat, np.nan)
        p10k_20 = kg._graph_propagate(mats["A_10k_only"], ra20)
        pcmb_20 = kg._graph_propagate(mats["A_comb"], ra20)
        pcmb_60 = kg._graph_propagate(mats["A_comb"], ra60)
        return {
            "KG1_10K_Only_LeadLag_20d": t24._cs_rank_z(p10k_20 - 0.50 * ra20, mask, min_n=18),
            "KG1_10K_Combined_LeadLag_20d": t24._cs_rank_z(pcmb_20 - 0.50 * ra20, mask, min_n=18),
            "KG2_10K_Combined_Trend_60d": t24._cs_rank_z(pcmb_60, mask, min_n=18),
            "P0406_Initial13D_10d": _build_decay_impulse(i_ev, half_life=5.0),
            "P0406_Initial13D_30d": _build_decay_impulse(i_ev, half_life=15.0),
            "P0406_Initial13D_60d": _build_decay_impulse(i_ev, half_life=30.0),
            "P0406_Amend13DA_30d_Control": _build_decay_impulse(a_ev, half_life=15.0),
        }

    all_mask = np.ones(N, dtype=bool)
    sc_broad = _build_scores(close, vol60, sc13d_init, sc13d_amend, all_mask)
    sc_k100 = _build_scores(close, vol60, sc13d_init, sc13d_amend, k_mask)

    # E3.1 Bitwise Future-Perturbation Audit
    t_probe = next(i for i, d in enumerate(dates) if d >= "2025-01-01")
    cut = t_probe + 3
    c_p, v_p, i_p, a_p = close.copy(), vol60.copy(), sc13d_init.copy(), sc13d_amend.copy()
    c_p[cut:] *= 1.41
    v_p[cut:] *= 1.35
    i_p[cut:] += 1.0
    a_p[cut:] += 1.0
    sc_broad_p = _build_scores(c_p, v_p, i_p, a_p, all_mask)
    max_leak = 0.0
    for nm in sc_broad:
        is_ev = "13D" in nm
        _, W0 = t24._sim_book(ret, sc_broad[nm], vol20, slb, adv20, all_mask, top_k=None, rebal=5 if is_ev else 10, gross=2.0, cost_bps=5.0, use_borrow=True, min_adv=5_000_000.0, long_only_hedged=is_ev)
        _, Wp = t24._sim_book(ret, sc_broad_p[nm], vol20, slb, adv20, all_mask, top_k=None, rebal=5 if is_ev else 10, gross=2.0, cost_bps=5.0, use_borrow=True, min_adv=5_000_000.0, long_only_hedged=is_ev)
        max_leak = max(max_leak, float(np.max(np.abs(W0[:t_probe] - Wp[:t_probe]))))

    # Benchmarks for OOS correlation
    d_c4, r_c4_1, _ = t19.load_core4_finra_returns()
    d_p1, r_p1_1, _ = t19.load_kalshi100_returns()
    c4_al = np.array([{dt: float(v) for dt, v in zip(d_c4, r_c4_1)}.get(d, np.nan) for d in dates])
    p1_al = np.array([{dt: float(v) for dt, v in zip(d_p1, r_p1_1)}.get(d, np.nan) for d in dates])

    mkt = np.nanmean(np.where(np.isfinite(ret[:, k_mask]), ret[:, k_mask], np.nan), axis=1)
    mkt = np.where(np.isfinite(mkt), mkt, 0.0)
    is_m = np.array(["2023-06-01" <= d < "2025-01-01" for d in dates], dtype=bool)
    oos_m = np.array([d >= "2025-01-01" for d in dates], dtype=bool)

    print("\n=== BROAD SURVIVOR-FREE US EQUITIES: EXPANDED 10-K SUPPLY-CHAIN & PURE INITIAL SC 13D (IBKR SLB 5bp/10bp) ===")
    broad_res: dict[str, Any] = {}
    for nm, sc in sc_broad.items():
        is_ev = "13D" in nm
        reb = 5 if is_ev else (10 if "20d" in nm else 15)
        r1, _ = t24._sim_book(ret, sc, vol20, slb, adv20, all_mask, top_k=None, rebal=reb, gross=2.0, cost_bps=5.0, use_borrow=True, min_adv=5_000_000.0, long_only_hedged=is_ev)
        r2, _ = t24._sim_book(ret, sc, vol20, slb, adv20, all_mask, top_k=None, rebal=reb, gross=2.0, cost_bps=10.0, use_borrow=True, min_adv=5_000_000.0, long_only_hedged=is_ev)
        s_is = t24._stats(r1[is_m], mkt[is_m])
        s_is2 = t24._stats(r2[is_m], mkt[is_m])
        s_o1 = t24._stats(r1[oos_m], mkt[oos_m])
        s_o2 = t24._stats(r2[oos_m], mkt[oos_m])
        okc = oos_m & np.isfinite(c4_al)
        okp = oos_m & np.isfinite(p1_al)
        cc4 = float(np.corrcoef(r1[okc], c4_al[okc])[0, 1]) if np.std(r1[okc]) > 1e-8 else 0.0
        cp1 = float(np.corrcoef(r1[okp], p1_al[okp])[0, 1]) if np.std(r1[okp]) > 1e-8 else 0.0
        broad_res[nm] = {"is_1x": s_is, "is_2x": s_is2, "oos_1x": s_o1, "oos_2x": s_o2, "oos_corr_core4": round(cc4, 3), "oos_corr_pillar1": round(cp1, 3)}
        print(
            f"  {nm:30s} | IS={s_is['sr']:+5.2f} (2x={s_is2['sr']:+5.2f}) | OOS={s_o1['sr']:+5.2f} (2x={s_o2['sr']:+5.2f}, "
            f"CAGR={s_o1['cagr_pct']:+5.1f}%, DD={s_o1['mdd_pct']:+5.1f}%, Beta={s_o1['beta']:+4.2f}) | corr(C4)={cc4:+.2f} corr(P1)={cp1:+.2f}"
        )

    print("\n=== KALSHI-100 PERPS: EXPANDED 10-K SUPPLY-CHAIN GRAPH (Real 2.0bp Maker / 4.0bp 2x, Zero Borrow) ===")
    k100_res: dict[str, Any] = {}
    for nm in ("KG1_10K_Only_LeadLag_20d", "KG1_10K_Combined_LeadLag_20d", "KG2_10K_Combined_Trend_60d"):
        reb = 10 if "20d" in nm else 15
        r1, _ = t24._sim_book(ret, sc_k100[nm], vol20, slb, adv20, k_mask, top_k=10, rebal=reb, gross=2.0, cost_bps=2.0, use_borrow=False, min_adv=1_000_000.0)
        r2, _ = t24._sim_book(ret, sc_k100[nm], vol20, slb, adv20, k_mask, top_k=10, rebal=reb, gross=2.0, cost_bps=4.0, use_borrow=False, min_adv=1_000_000.0)
        s_is = t24._stats(r1[is_m], mkt[is_m])
        s_is2 = t24._stats(r2[is_m], mkt[is_m])
        s_o1 = t24._stats(r1[oos_m], mkt[oos_m])
        s_o2 = t24._stats(r2[oos_m], mkt[oos_m])
        okp = oos_m & np.isfinite(p1_al)
        cp1 = float(np.corrcoef(r1[okp], p1_al[okp])[0, 1]) if np.std(r1[okp]) > 1e-8 else 0.0
        k100_res[nm] = {"is_2bp": s_is, "is_4bp": s_is2, "oos_2bp": s_o1, "oos_4bp": s_o2, "oos_corr_pillar1": round(cp1, 3)}
        print(
            f"  {nm:30s} | IS={s_is['sr']:+5.2f} (4bp={s_is2['sr']:+5.2f}) | OOS@2bp={s_o1['sr']:+5.2f} (4bp={s_o2['sr']:+5.2f}, "
            f"CAGR={s_o1['cagr_pct']:+5.1f}%, DD={s_o1['mdd_pct']:+5.1f}%, Beta={s_o1['beta']:+4.2f}) | corr(P1)={cp1:+.2f}"
        )

    print(f"\n[E3.1] Bitwise Future-Perturbation Audit (10-K KG + Initial 13D): max_diff={max_leak} -> PASS={max_leak == 0.0}")

    # Closed-loop writeback to SQLite KG
    total_r = 0
    if KG_DB.exists():
        conn = sqlite3.connect(str(KG_DB))
        for venue, rdict, kis, ko1, ko2, kcr in [
            ("BROAD_10K_KG_SLB", broad_res, "is_1x", "oos_1x", "oos_2x", "oos_corr_core4"),
            ("K100_10K_KG_2BP", k100_res, "is_2bp", "oos_2bp", "oos_4bp", "oos_corr_pillar1"),
        ]:
            for nm, rec in rdict.items():
                lid = "P0406" if "13D" in nm else ("P1015" if "60d" in nm else "P0204")
                is_sr = float(rec[kis]["sr"])
                o1 = float(rec[ko1]["sr"])
                o2 = float(rec[ko2]["sr"])
                corr = float(rec.get(kcr, 0.0))
                status = "PROVEN_10K_KG" if (is_sr >= 0.30 and o1 >= 0.30 and o2 >= 0.20) else ("WATCH_OOS_POS" if o1 > 0.20 else "FALSIFIED_10K_KG")
                rid = f"proof:{venue.lower()}:{nm}"
                conn.execute(
                    "INSERT OR REPLACE INTO proof_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (rid, lid, venue, status, is_sr, o1, o2, corr, max_leak, json.dumps(rec)),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO nodes(node_id, node_type, label, meta_json) VALUES (?, 'ProofReceipt', ?, ?)",
                    (rid, f"{nm} ({venue}) [{status}]", json.dumps({"lemma_id": lid, "venue": venue, "status": status, "oos_1x": o1, "oos_2x": o2})),
                )
                etype = "PROVEN_BY" if "PROVEN" in status else "FALSIFIED_BY"
                conn.execute(
                    "INSERT OR REPLACE INTO edges(src, dst, edge_type, weight, rationale) VALUES (?, ?, ?, 1.0, ?)",
                    (f"lemma:{lid}", rid, etype, f"{venue} IS={is_sr:+.2f} OOS={o1:+.2f} (2x={o2:+.2f})"),
                )
        conn.commit()
        total_r = conn.execute("SELECT COUNT(*) FROM proof_receipts").fetchone()[0]
        conn.close()
        print(f"[KG WRITEBACK] Total Proof/Falsification receipts in SQLite KG = {total_r}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "e31_leakage_diff": max_leak,
                "e31_passed": (max_leak == 0.0),
                "linked_counts": {"10k_only": mats["n_10k_linked"], "combined_vc_10k": mats["n_comb_linked"]},
                "broad_results": broad_res,
                "kalshi100_results": k100_res,
                "kg_total_proof_receipts": total_r,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
