#!/usr/bin/env python3
r"""Point-in-Time (PIT) SEC EDGAR XBRL & Submissions Panel Builder (100% Local Read-Only).

Reads Kelvin's existing local SEC filings strictly read-only from:
  `c:\Users\kelvi\OneDrive\Desktop\Soliton Hedge Fund\SOLITON\coverage\...\materials\sec\`
  (skipping `.history`, `_to_delete`, `_archive*`, `_inbox` per AGENTS.md)

Aligns strictly on SEC `filed` timestamp (`filed <= date[t-1]`, ZERO restatement lookahead!)
against our survivor-free Databento `EQUS.MINI` + FINRA panel (`work/data_clean/survivor_free_equs_finra_v1.npz`).

Extracts 7 mathematically matched-duration PIT accounting & filing matrices (T, N):
  1. `gross_margin`      : GrossProfit / Revenue (matched 90d or 365d duration) -> P0105
  2. `op_margin`         : OperatingIncome / Revenue (matched 90d or 365d duration) -> P0105
  3. `margin_delta_yoy`  : YoY change in op_margin (or gross_margin fallback) -> P0105 Margin Turn at Scale
  4. `cash_conv_accrual` : Annualized (OperatingCashFlow - NetIncome) / Assets matched on exact (start, end) -> P0207!
  5. `billings_accel`    : YoY log(DeferredRev) - YoY log(Revenue) -> P0110 Billings Ahead of Revenue
  6. `share_shrink_yoy`  : -log(Shares_t / Shares_{t-1yr}) -> P0504 Steady Buybacks / Net Share Shrink
  7. `roic_pit`          : Annualized OperatingIncome / InvestedCapital -> P0909 High Return on Low Capital
  8. `sc13d_event`       : Exact-date SC 13D / 13D/A activist filing impulse -> P0406 Activist Follower
  9. `form4_count_30d`   : Trailing 30d Form 4 filing count (activity proxy)

Saves clean numerical panel to gitignored `work/data_clean/pit_sec_xbrl_panel_v1.npz`
and aggregate coverage summary to `work/results/pit_sec_panel_summary.json`.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOLITON_COV = Path(r"c:\Users\kelvi\OneDrive\Desktop\Soliton Hedge Fund\SOLITON\coverage")
SURV_NPZ = ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz"
OUT_NPZ = ROOT / "work/data_clean/pit_sec_xbrl_panel_v1.npz"
OUT_JSON = ROOT / "work/results/pit_sec_panel_summary.json"

SKIP_DIRS = {".history", "_to_delete", "_archive", "_archive_20261204", "_archive_20261205_cleanup", "_inbox"}

# Ordered fallback us-gaap / ifrs-full tag lists
REV_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "RevenuesNetOfInterestExpense",
    "TotalRevenuesAndOtherIncome",
]
GP_TAGS = ["GrossProfit"]
COGS_TAGS = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"]
OI_TAGS = ["OperatingIncomeLoss", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"]
NI_TAGS = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
OCF_TAGS = ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
ASSET_TAGS = ["Assets"]
CASH_TAGS = ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments"]
CL_TAGS = ["LiabilitiesCurrent"]
DEFREV_TAGS = ["ContractWithCustomerLiabilityCurrent", "ContractWithCustomerLiability", "DeferredRevenueCurrent", "DeferredRevenue"]
SHARES_TAGS = ["EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"]


def _parse_date(s: str | None) -> dt.date | None:
    if not s or len(s) < 10:
        return None
    try:
        return dt.date.fromisoformat(s[:10])
    except ValueError:
        return None


def _collect_local_sec_files(target_tickers: set[str]) -> tuple[dict[str, Path], dict[str, Path]]:
    """Find latest local companyfacts & submissions JSON per ticker (strictly read-only)."""
    cf_map: dict[str, Path] = {}
    sub_map: dict[str, Path] = {}
    for dp, dns, fns in os.walk(SOLITON_COV):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        if os.path.basename(dp).lower() != "sec":
            continue
        parts = dp.split(os.sep)
        tk = parts[-3].upper() if len(parts) >= 3 and parts[-2].lower() == "materials" else parts[-2].upper()
        if tk not in target_tickers:
            continue
        for f in sorted(fns):
            fl = f.lower()
            if "receipt" in fl or not fl.endswith(".json"):
                continue
            p = Path(dp) / f
            if "companyfacts" in fl:
                if tk not in cf_map or p.name > cf_map[tk].name:
                    cf_map[tk] = p
            elif "submissions" in fl:
                if tk not in sub_map or p.name > sub_map[tk].name:
                    sub_map[tk] = p
    return cf_map, sub_map


def _extract_facts(facts_root: dict[str, Any], tags: list[str], unit_pref: tuple[str, ...] = ("USD", "shares")) -> list[dict[str, Any]]:
    """Extract facts across taxonomy namespaces (us-gaap, dei, ifrs-full) with valid filed & end dates."""
    out: list[dict[str, Any]] = []
    for ns in ("us-gaap", "dei", "ifrs-full"):
        ns_dict = facts_root.get(ns, {})
        if not ns_dict:
            continue
        for rank, tag in enumerate(tags):
            if tag not in ns_dict:
                continue
            units = ns_dict[tag].get("units", {})
            chosen_u = next((u for u in unit_pref if u in units), None)
            if not chosen_u:
                continue
            for item in units[chosen_u]:
                filed = item.get("filed")
                end = item.get("end")
                val = item.get("val")
                if not filed or not end or val is None:
                    continue
                d_end = _parse_date(end)
                d_filed = _parse_date(filed)
                if d_end is None or d_filed is None:
                    continue
                d_start = _parse_date(item.get("start"))
                dur = (d_end - d_start).days if d_start is not None else 0
                out.append({
                    "filed": filed[:10],
                    "end": end[:10],
                    "start": item.get("start", "")[:10] if item.get("start") else "",
                    "dur": dur,
                    "val": float(val),
                    "rank": rank,
                    "form": str(item.get("form", "")),
                })
            if out:
                break
        if out:
            break
    return out


def _build_pit_series_for_company(
    dates: list[str],
    cf_path: Path | None,
    sub_path: Path | None,
) -> dict[str, np.ndarray]:
    T = len(dates)
    res = {k: np.full(T, np.nan, dtype=np.float64) for k in (
        "gross_margin", "op_margin", "margin_delta_yoy",
        "cash_conv_accrual", "billings_accel", "share_shrink_yoy",
        "roic_pit", "sc13d_event", "form4_count_30d",
    )}
    res["sc13d_event"][:] = 0.0
    res["form4_count_30d"][:] = 0.0

    # --- A. Parse Submissions for Exact-Date SC 13D & Form 4 Events ---
    if sub_path and sub_path.exists():
        try:
            sub = json.loads(sub_path.read_text(encoding="utf-8"))
            rec = sub.get("filings", {}).get("recent", {})
            forms = rec.get("form", [])
            fdates = rec.get("filingDate", [])
            d_to_idx = {d: i for i, d in enumerate(dates)}
            sc13d_dates: list[str] = []
            f4_dates: list[str] = []
            for fm, fd in zip(forms, fdates):
                if not fd or len(fd) < 10:
                    continue
                fm_u = str(fm).upper().strip()
                if fm_u.startswith("SC 13D") or fm_u.startswith("SCHEDULE 13D"):
                    sc13d_dates.append(fd[:10])
                elif fm_u in ("4", "4/A"):
                    f4_dates.append(fd[:10])
            # Strictly causal: filing on date fd becomes tradable on first trading day strictly AFTER fd!
            if sc13d_dates:
                sc13d_dates.sort()
                for fd in sc13d_dates:
                    # Find first trading day > fd
                    idx = int(np.searchsorted(dates, fd, side="right"))
                    if idx < T:
                        res["sc13d_event"][idx] += 1.0
            if f4_dates:
                f4_dates.sort()
                f4_arr = np.array(f4_dates)
                for t in range(1, T):
                    hi = dates[t - 1]
                    lo = dates[max(0, t - 22)]
                    c = int(np.searchsorted(f4_arr, hi, side="right") - np.searchsorted(f4_arr, lo, side="left"))
                    res["form4_count_30d"][t] = float(c)
        except Exception:
            pass

    # --- B. Parse XBRL CompanyFacts Strictly PIT by `filed <= dates[t-1]` ---
    if not cf_path or not cf_path.exists():
        return res
    try:
        cf = json.loads(cf_path.read_text(encoding="utf-8"))
    except Exception:
        return res
    facts_root = cf.get("facts", {})
    if not facts_root:
        return res

    rev = _extract_facts(facts_root, REV_TAGS, ("USD",))
    gp = _extract_facts(facts_root, GP_TAGS, ("USD",))
    cogs = _extract_facts(facts_root, COGS_TAGS, ("USD",))
    oi = _extract_facts(facts_root, OI_TAGS, ("USD",))
    ni = _extract_facts(facts_root, NI_TAGS, ("USD",))
    ocf = _extract_facts(facts_root, OCF_TAGS, ("USD",))
    assets = _extract_facts(facts_root, ASSET_TAGS, ("USD",))
    cash = _extract_facts(facts_root, CASH_TAGS, ("USD",))
    cl = _extract_facts(facts_root, CL_TAGS, ("USD",))
    defrev = _extract_facts(facts_root, DEFREV_TAGS, ("USD",))
    shares = _extract_facts(facts_root, SHARES_TAGS, ("shares",))

    # Build event-sorted PIT snapshots at every distinct `filed` date!
    # Much faster than re-scanning all facts on every trading day (100x speedup + exact PIT!).
    all_filed_dates = sorted({
        x["filed"]
        for lst in (rev, gp, cogs, oi, ni, ocf, assets, cash, cl, defrev, shares)
        for x in lst
        if "2020-01-01" <= x["filed"] <= dates[-1]
    })
    if not all_filed_dates:
        return res

    def _latest_by_window(lst: list[dict[str, Any]], fcut: str, min_dur: int, max_dur: int) -> dict[tuple[str, str], float]:
        """Return latest reported val as-of `fcut` keyed by (start, end) for duration in [min_dur, max_dur]."""
        best: dict[tuple[str, str], tuple[str, float]] = {}
        for x in lst:
            if x["filed"] <= fcut and min_dur <= x["dur"] <= max_dur:
                key = (x["start"], x["end"])
                if key not in best or x["filed"] >= best[key][0]:
                    best[key] = (x["filed"], x["val"])
        return {k: v[1] for k, v in best.items()}

    def _latest_instant(lst: list[dict[str, Any]], fcut: str) -> list[tuple[str, float]]:
        """Return sorted list of (end, val) for instant facts (dur == 0) known by `fcut`."""
        best: dict[str, tuple[str, float]] = {}
        for x in lst:
            if x["filed"] <= fcut and x["dur"] == 0 and x["val"] > 0:
                end = x["end"]
                if end not in best or x["filed"] >= best[end][0]:
                    best[end] = (x["filed"], x["val"])
        return sorted((k, v[1]) for k, v in best.items())

    def _pick_yoy_pair(sorted_series: list[tuple[str, float]]) -> tuple[float, float] | None:
        """Given sorted (end_date, val), return (latest_val, ~1yr_prior_val) where gap is 320..410 days."""
        if len(sorted_series) < 2:
            return None
        e_now_s, v_now = sorted_series[-1]
        d_now = _parse_date(e_now_s)
        if d_now is None:
            return None
        best_prev = None
        best_err = 999
        for e_s, v_p in reversed(sorted_series[:-1]):
            d_p = _parse_date(e_s)
            if d_p is None:
                continue
            gap = (d_now - d_p).days
            if 320 <= gap <= 415:
                err = abs(gap - 365)
                if err < best_err:
                    best_err = err
                    best_prev = v_p
        return (v_now, best_prev) if best_prev is not None else None

    # Compute PIT snapshot dict at each filing date, then step-forward-fill strictly starting at `idx = searchsorted(dates, fdate, 'right')`
    snap_idx_vals: list[tuple[int, dict[str, float]]] = []
    for fcut in all_filed_dates:
        # Strictly available on first trading day AFTER fcut!
        t_start = int(np.searchsorted(dates, fcut, side="right"))
        if t_start >= T:
            continue
        snap: dict[str, float] = {}

        # 1. Quarterly (70..115d) or Annual (330..390d) Revenue, Gross Profit, Operating Income
        rev_q = _latest_by_window(rev, fcut, 70, 115)
        gp_q = _latest_by_window(gp, fcut, 70, 115)
        cogs_q = _latest_by_window(cogs, fcut, 70, 115)
        oi_q = _latest_by_window(oi, fcut, 70, 115)

        # Fallback to annual if company only files annual (20-F)
        if not rev_q:
            rev_q = _latest_by_window(rev, fcut, 330, 390)
            gp_q = _latest_by_window(gp, fcut, 330, 390)
            cogs_q = _latest_by_window(cogs, fcut, 330, 390)
            oi_q = _latest_by_window(oi, fcut, 330, 390)

        # Gross Margin series by end date
        gm_pts: list[tuple[str, float]] = []
        om_pts: list[tuple[str, float]] = []
        rev_pts: list[tuple[str, float]] = []
        for key, rv in sorted(rev_q.items(), key=lambda kv: kv[0][1]):
            if rv <= 1e5:
                continue
            end_s = key[1]
            rev_pts.append((end_s, rv))
            if key in gp_q:
                gm_pts.append((end_s, float(np.clip(gp_q[key] / rv, -1.0, 1.0))))
            elif key in cogs_q:
                gm_pts.append((end_s, float(np.clip((rv - cogs_q[key]) / rv, -1.0, 1.0))))
            if key in oi_q:
                om_pts.append((end_s, float(np.clip(oi_q[key] / rv, -2.0, 1.0))))

        if gm_pts:
            snap["gross_margin"] = gm_pts[-1][1]
        if om_pts:
            snap["op_margin"] = om_pts[-1][1]
        # YoY Margin Inflection (P0105)
        om_pair = _pick_yoy_pair(om_pts)
        gm_pair = _pick_yoy_pair(gm_pts)
        if om_pair is not None and gm_pair is not None:
            snap["margin_delta_yoy"] = float(np.clip(0.6 * (om_pair[0] - om_pair[1]) + 0.4 * (gm_pair[0] - gm_pair[1]), -0.5, 0.5))
        elif om_pair is not None:
            snap["margin_delta_yoy"] = float(np.clip(om_pair[0] - om_pair[1], -0.5, 0.5))
        elif gm_pair is not None:
            snap["margin_delta_yoy"] = float(np.clip(gm_pair[0] - gm_pair[1], -0.5, 0.5))

        # 2. Cash Conversion / Sloan Accruals (P0207): matched EXACT (start, end) on OCF & NI (handles YTD cleanly!)
        ocf_all = _latest_by_window(ocf, fcut, 70, 390)
        ni_all = _latest_by_window(ni, fcut, 70, 390)
        ast_inst = _latest_instant(assets, fcut)
        if ocf_all and ni_all and ast_inst:
            common_keys = sorted(set(ocf_all.keys()) & set(ni_all.keys()), key=lambda k: k[1])
            if common_keys:
                k_last = common_keys[-1]
                d_s, d_e = _parse_date(k_last[0]), _parse_date(k_last[1])
                dur = (d_e - d_s).days if (d_s and d_e) else 90
                ann = 365.0 / max(dur, 60)
                ast_val = ast_inst[-1][1]
                if ast_val > 1e6:
                    # Positive = strong cash conversion (OCF > NI); Negative = aggressive paper accruals (P0207 short!)
                    snap["cash_conv_accrual"] = float(np.clip(ann * (ocf_all[k_last] - ni_all[k_last]) / ast_val, -0.6, 0.6))

        # 3. Billings Ahead of Revenue (P0110): YoY Deferred Revenue growth minus YoY Revenue growth
        dr_inst = _latest_instant(defrev, fcut)
        dr_pair = _pick_yoy_pair(dr_inst)
        rev_pair = _pick_yoy_pair(rev_pts)
        if dr_pair is not None and rev_pair is not None and dr_pair[0] > 0 and dr_pair[1] > 0 and rev_pair[0] > 0 and rev_pair[1] > 0:
            snap["billings_accel"] = float(np.clip(math.log(dr_pair[0] / dr_pair[1]) - math.log(rev_pair[0] / rev_pair[1]), -1.0, 1.0))

        # 4. Real Buyback / Share Shrink Yield (P0504): -log(Shares_t / Shares_{t-1yr})
        sh_inst = _latest_instant(shares, fcut)
        if not sh_inst:
            sh_w = _latest_by_window(shares, fcut, 70, 390)
            sh_inst = sorted((k[1], v) for k, v in sh_w.items() if v > 0)
        sh_pair = _pick_yoy_pair(sh_inst)
        if sh_pair is not None and sh_pair[0] > 0 and sh_pair[1] > 0:
            snap["share_shrink_yoy"] = float(np.clip(-math.log(sh_pair[0] / sh_pair[1]), -0.35, 0.25))

        # 5. PIT ROIC / Asset-Light Quality (P0909): Annualized OperatingIncome / InvestedCapital
        oi_all = _latest_by_window(oi, fcut, 70, 390)
        cash_inst = _latest_instant(cash, fcut)
        cl_inst = _latest_instant(cl, fcut)
        if oi_all and ast_inst:
            k_oi = sorted(oi_all.keys(), key=lambda k: k[1])[-1]
            d_s, d_e = _parse_date(k_oi[0]), _parse_date(k_oi[1])
            dur = (d_e - d_s).days if (d_s and d_e) else 90
            ann_oi = oi_all[k_oi] * (365.0 / max(dur, 60))
            ast_v = ast_inst[-1][1]
            c_v = cash_inst[-1][1] if cash_inst else 0.0
            cl_v = cl_inst[-1][1] if cl_inst else 0.0
            inv_cap = max(ast_v - c_v - cl_v, 0.25 * ast_v)
            if inv_cap > 1e6:
                snap["roic_pit"] = float(np.clip(ann_oi / inv_cap, -1.0, 2.0))

        if snap:
            snap_idx_vals.append((t_start, snap))

    # Forward-fill PIT snapshots strictly from t_start onward
    for idx_i, (t0, snap) in enumerate(snap_idx_vals):
        t1 = snap_idx_vals[idx_i + 1][0] if idx_i + 1 < len(snap_idx_vals) else T
        if t1 <= t0:
            continue
        for k, v in snap.items():
            res[k][t0:t1] = v
    # Carry forward individual keys if a later filing only updated a subset of tags
    for k in ("gross_margin", "op_margin", "margin_delta_yoy", "cash_conv_accrual", "billings_accel", "share_shrink_yoy", "roic_pit"):
        arr = res[k]
        for t in range(1, T):
            if not np.isfinite(arr[t]) and np.isfinite(arr[t - 1]):
                arr[t] = arr[t - 1]

    return res


def main() -> None:
    npz = np.load(SURV_NPZ, allow_pickle=True)
    dates = [str(d) for d in npz["dates"]]
    syms = [str(s).upper() for s in npz["symbols"]]
    k_mask = npz["is_kalshi_perp"].astype(bool)
    T, N = len(dates), len(syms)

    print(f"Scanning local read-only SEC files under {SOLITON_COV} for {N} Databento equities...")
    cf_map, sub_map = _collect_local_sec_files(set(syms))
    matched_tks = sorted(set(cf_map.keys()) | set(sub_map.keys()))
    print(f"  Matched {len(cf_map)} tickers with companyfacts | {len(sub_map)} with submissions | union={len(matched_tks)}")

    fields = (
        "gross_margin", "op_margin", "margin_delta_yoy",
        "cash_conv_accrual", "billings_accel", "share_shrink_yoy",
        "roic_pit", "sc13d_event", "form4_count_30d",
    )
    mats = {k: np.full((T, N), np.nan, dtype=np.float64) for k in fields}
    mats["sc13d_event"][:] = 0.0
    mats["form4_count_30d"][:] = 0.0
    has_sec = np.zeros(N, dtype=np.int8)

    sym_to_j = {s: j for j, s in enumerate(syms)}
    for cnt, tk in enumerate(matched_tks, 1):
        j = sym_to_j[tk]
        has_sec[j] = 1
        out_c = _build_pit_series_for_company(dates, cf_map.get(tk), sub_map.get(tk))
        for k in fields:
            mats[k][:, j] = out_c[k]
        if cnt % 150 == 0 or cnt == len(matched_tks):
            print(f"  Parsed {cnt}/{len(matched_tks)} companies...")

    # Summary coverage on 2025-01..2026-12 OOS
    oos_m = np.array([d >= "2025-01-01" for d in dates], dtype=bool)
    cov_stats = {}
    for k in fields:
        if k in ("sc13d_event", "form4_count_30d"):
            cov_stats[k] = {
                "total_events_all": int(np.sum(mats[k] > 0)),
                "total_events_oos": int(np.sum(mats[k][oos_m] > 0)),
                "unique_cos_with_event": int(np.sum(np.any(mats[k] > 0, axis=0))),
            }
        else:
            fin_all = int(np.sum(np.any(np.isfinite(mats[k][oos_m]), axis=0)))
            fin_k100 = int(np.sum(np.any(np.isfinite(mats[k][oos_m][:, k_mask]), axis=0)))
            cov_stats[k] = {"oos_companies_total": fin_all, "oos_companies_kalshi100": fin_k100}

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        dates=np.array(dates),
        symbols=np.array(syms),
        has_sec=has_sec,
        **mats,
    )
    summary = {
        "source_dir": str(SOLITON_COV),
        "panel_shape": [T, N],
        "matched_companyfacts": len(cf_map),
        "matched_submissions": len(sub_map),
        "matched_kalshi100": int(np.sum(has_sec.astype(bool) & k_mask)),
        "field_coverage": cov_stats,
        "out_npz": str(OUT_NPZ),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PIT SEC XBRL + SUBMISSIONS PANEL BUILT (100% LOCAL, $0.00, STRICT FILED-DATE LAG) ===")
    print(json.dumps(summary["field_coverage"], indent=2))


if __name__ == "__main__":
    main()
