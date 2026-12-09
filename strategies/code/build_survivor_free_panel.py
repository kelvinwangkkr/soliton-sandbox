#!/usr/bin/env python3
"""Build a survivor-free 2,000+ stock US equities + FINRA RegSHO + IBKR SLB + Kalshi 103-perp daily panel.

Two-stage design (strictly respects Databento E1.2 cost guard & sandbox separation):
  1. --fetch-symbols : Checks metadata.get_cost() BEFORE pulling ~16 quarterly single-day
     EQUS.MINI `definition` snapshots (aborts if total cost > $0.00 or forbidden ID touched)
     and caches instrument_id -> raw_symbol mappings to work/databento/equs_mini_id_map.json.
  2. --build-panel   : Pure local computation (no network). Joins:
       - work/databento/us_equities_daily_5y.dbn.zst (EQUS.MINI ohlcv-1d, 2023-03-28..2026-12-08)
       - work/data_raw/finra_regsho/CNMSshvol*.txt (1,259 daily files, all NMS symbols)
       - work/data_raw/ibkr_slb/slb_latest.json (20,139 live US borrow rates)
       - work/results/kalshi_perps_live_scan.json (103 live Kalshi single-stock perps)
     Outputs gitignored work/data_clean/survivor_free_equs_finra_v1.npz and summary JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import databento as db
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.venue_setup_check import load_work_env  # noqa: E402
from strategies.code.databento_pull_plan import assert_not_forbidden_databento_target  # noqa: E402

OUT_MAP = ROOT / "work/databento/equs_mini_id_map.json"
RAW_EQUS = ROOT / "work/databento/us_equities_daily_5y.dbn.zst"
FINRA_DIR = ROOT / "work/data_raw/finra_regsho"
SLB_PATH = ROOT / "work/data_raw/ibkr_slb/slb_latest.json"
KALSHI_SCAN_PATH = ROOT / "work/results/kalshi_perps_live_scan.json"
OUT_NPZ = ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz"
OUT_SUMMARY = ROOT / "work/data_clean/survivor_free_equs_finra_summary.json"

# Monthly/bi-monthly anchor dates spanning EQUS.MINI coverage (2023-03-28..2026-12-08)
# so even short-lived delisted stocks get mapped cleanly to raw_symbol.
ANCHOR_DATES = [
    ("2023-03-29", "2023-03-30"),
    ("2023-06-15", "2023-06-16"),
    ("2023-09-15", "2023-09-16"),
    ("2023-12-15", "2023-12-16"),
    ("2024-03-15", "2024-03-16"),
    ("2024-06-14", "2024-06-15"),
    ("2024-09-16", "2024-09-17"),
    ("2024-12-16", "2024-12-17"),
    ("2025-03-17", "2025-03-18"),
    ("2025-06-16", "2025-06-17"),
    ("2025-09-15", "2025-09-16"),
    ("2025-12-15", "2025-12-16"),
    ("2026-03-16", "2026-03-17"),
    ("2026-06-15", "2026-06-16"),
    ("2026-09-15", "2026-09-16"),
    ("2026-12-07", "2026-12-08"),
]

# Standard common stock/ETF ticker filter (1-5 uppercase letters, optional .A/.B)
COMMON_TICKER_RE = re.compile(r"^[A-Z]{1,4}(\.[AB])?$")


def fetch_symbol_map(max_cost_usd: float = 0.0) -> dict[str, Any]:
    load_work_env()
    key = os.environ.get("DATABENTO_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DATABENTO_API_KEY missing in environment or work/.env")
    client = db.Historical(key=key)

    dataset = "EQUS.MINI"
    schema = "definition"
    assert_not_forbidden_databento_target(dataset)

    # Step 1: E1.2 Cost estimation BEFORE any download
    total_cost = 0.0
    for start, end in ANCHOR_DATES:
        c = float(
            client.metadata.get_cost(
                dataset=dataset,
                schema=schema,
                symbols="ALL_SYMBOLS",
                stype_in="raw_symbol",
                start=start,
                end=end,
            )
        )
        total_cost += c
    print(f"[E1.2] Estimated cost for {len(ANCHOR_DATES)} single-day {dataset} {schema} snapshots: ${total_cost:.4f}")
    if total_cost > max_cost_usd + 1e-9:
        raise RuntimeError(f"Aborted: cost ${total_cost:.4f} exceeds cap ${max_cost_usd:.4f}")

    # Step 2: Pull lightweight definition snapshots & build instrument_id -> raw_symbol mapping
    id_to_sym: dict[str, str] = {}
    id_to_meta: dict[str, dict[str, Any]] = {}
    for start, end in ANCHOR_DATES:
        store = client.timeseries.get_range(
            dataset=dataset,
            schema=schema,
            symbols="ALL_SYMBOLS",
            stype_in="raw_symbol",
            start=start,
            end=end,
        )
        df = store.to_df()
        if df.empty:
            continue
        cols = [c for c in ["instrument_id", "raw_symbol", "instrument_class", "exchange", "security_type"] if c in df.columns]
        sub = df[cols].drop_duplicates(subset=["instrument_id"])
        for row in sub.itertuples(index=False):
            iid = str(int(row.instrument_id))
            sym = str(row.raw_symbol).strip().upper()
            if not sym or sym == "NAN":
                continue
            id_to_sym[iid] = sym
            if iid not in id_to_meta:
                id_to_meta[iid] = {
                    "raw_symbol": sym,
                    "first_anchor": start,
                    "last_anchor": start,
                    "instrument_class": str(getattr(row, "instrument_class", "")),
                    "exchange": str(getattr(row, "exchange", "")),
                }
            else:
                id_to_meta[iid]["last_anchor"] = start
                id_to_meta[iid]["raw_symbol"] = sym
        print(f"  {start}: +{len(sub):,} defs | cumulative unique instrument_ids={len(id_to_sym):,}")

    payload = {
        "dataset": dataset,
        "schema": schema,
        "anchors": [a[0] for a in ANCHOR_DATES],
        "estimated_cost_usd": total_cost,
        "unique_instrument_ids": len(id_to_sym),
        "id_to_symbol": id_to_sym,
        "id_to_meta": id_to_meta,
    }
    OUT_MAP.parent.mkdir(parents=True, exist_ok=True)
    OUT_MAP.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {len(id_to_sym):,} instrument_id mappings to {OUT_MAP}")
    return payload


def _extract_kalshi_single_stock_tickers() -> set[str]:
    if not KALSHI_SCAN_PATH.exists():
        return set()
    data = json.loads(KALSHI_SCAN_PATH.read_text(encoding="utf-8"))
    tickers: set[str] = set()
    rows = data if isinstance(data, list) else data.get("markets", data.get("perps", []))
    for row in rows:
        ac = str(row.get("asset_class", row.get("category", ""))).strip().lower()
        base = str(row.get("base", "")).strip().upper()
        if not base:
            sym = str(row.get("ticker", row.get("symbol", ""))).strip().upper()
            if sym.startswith("KX") and sym.endswith("PERP"):
                base = sym[2:-4]
        if ac == "equities" and base and COMMON_TICKER_RE.match(base):
            tickers.add(base)
    return tickers


def _detect_and_adjust_splits(close: np.ndarray, open_px: np.ndarray) -> tuple[np.ndarray, int]:
    """Detect unadjusted stock splits / reverse splits cleanly from overnight gaps.

    Databento EQUS.MINI ohlcv-1d is unadjusted raw trade prices.
    When an overnight gap `open[t] / close[t-1]` matches an exact common split ratio
    (e.g. 1/2, 1/3, 1/4, 1/5, 1/10, 1/20, 2/3, 3/4, or reverse splits 2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 50)
    within +/- 4% AND `|open/prev_close - 1| > 0.30`, adjust the return cleanly using `close[t] / open[t] - 1`
    (the intraday post-split move) so neither splits nor reverse splits corrupt alpha or vol.
    Note: Genuine bankruptcies/delistings do NOT land on clean integer reverse-split ratios overnight
    with normal intraday price stability; extreme non-split drops remain intact (survivor-free!).
    """
    T, N = close.shape
    ret = np.full((T, N), np.nan, dtype=np.float64)
    # Candidate exact split ratios: forward (1/k, 2/3, 3/4) and reverse (k)
    fwd_ratios = [1.0 / k for k in (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 50)] + [2.0 / 3.0, 3.0 / 4.0, 4.0 / 5.0]
    rev_ratios = [float(k) for k in (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 100)] + [1.5, 2.5]
    split_ratios = np.array(fwd_ratios + rev_ratios, dtype=np.float64)

    n_splits_detected = 0
    for t in range(1, T):
        prev_c = close[t - 1]
        cur_c = close[t]
        cur_o = open_px[t]
        valid = np.isfinite(prev_c) & np.isfinite(cur_c) & (prev_c > 0.0) & (cur_c > 0.0)
        raw_r = np.where(valid, cur_c / prev_c - 1.0, np.nan)

        # Check large jumps for split signatures
        big = valid & np.isfinite(cur_o) & (cur_o > 0.0) & ((raw_r > 0.45) | (raw_r < -0.32))
        if np.any(big):
            idxs = np.where(big)[0]
            for j in idxs:
                overnight_ratio = cur_o[j] / prev_c[j]
                # Distance to closest standard split ratio (relative error)
                rel_err = np.min(np.abs(overnight_ratio - split_ratios) / split_ratios)
                intraday_r = cur_c[j] / cur_o[j] - 1.0
                if rel_err < 0.045 and abs(intraday_r) < 0.35:
                    # Clean split detected: keep true post-split intraday return, strip artificial split jump
                    raw_r[j] = intraday_r
                    n_splits_detected += 1
        # Hard sanity clip only for obvious corrupt print (> +300% or < -95% single day)
        ret[t] = np.clip(raw_r, -0.95, 3.00)
    return ret, n_splits_detected


def build_panel(min_days: int = 40, min_median_adv: float = 1_500_000.0, min_median_price: float = 3.0) -> dict[str, Any]:
    if not OUT_MAP.exists():
        raise FileNotFoundError(f"Missing {OUT_MAP}. Run --fetch-symbols first.")
    if not RAW_EQUS.exists():
        raise FileNotFoundError(f"Missing {RAW_EQUS}.")

    sym_payload = json.loads(OUT_MAP.read_text(encoding="utf-8"))
    id_to_sym: dict[int, str] = {int(k): v for k, v in sym_payload["id_to_symbol"].items()}

    print(f"Loading {RAW_EQUS.name} ...")
    store = db.DBNStore.from_file(str(RAW_EQUS))
    df = store.to_df()
    # ts_event is index in databento to_df()
    df = df.reset_index()
    ts_col = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df["date"] = pd.to_datetime(df[ts_col], utc=True).dt.strftime("%Y-%m-%d")
    df["symbol"] = df["instrument_id"].map(id_to_sym)
    total_rows = len(df)
    mapped_rows = int(df["symbol"].notna().sum())
    print(f"Total OHLCV rows: {total_rows:,} | mapped to raw_symbol: {mapped_rows:,} ({100.0 * mapped_rows / total_rows:.1f}%)")

    df = df[df["symbol"].notna()].copy()
    # Keep standard common stock / ETF tickers (drops warrants/units/preferreds/test symbols)
    df = df[df["symbol"].str.match(COMMON_TICKER_RE, na=False)].copy()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["high"] = pd.to_numeric(df["high"], errors="coerce")
    df["low"] = pd.to_numeric(df["low"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df = df[(df["close"] > 0.0) & (df["volume"] >= 0.0)].copy()
    df["dollar_vol"] = df["close"] * df["volume"]

    # Deduplicate (date, symbol) keeping highest dollar volume if duplicate instrument_id ever overlapped
    df = df.sort_values(["date", "symbol", "dollar_vol"]).drop_duplicates(subset=["date", "symbol"], keep="last")

    # Compute per-symbol stats WITHOUT survivorship bias (include delisted stocks that traded >= min_days!)
    grp = df.groupby("symbol")
    stats = pd.DataFrame({
        "n_days": grp["close"].count(),
        "med_close": grp["close"].median(),
        "med_adv": grp["dollar_vol"].median(),
        "first_date": grp["date"].min(),
        "last_date": grp["date"].max(),
    })
    max_date = df["date"].max()
    kalshi_tickers = _extract_kalshi_single_stock_tickers()

    # Keep liquid survivor-free universe + force-include all Kalshi single-stock perps that have >= 20 days
    keep_mask = (
        ((stats["n_days"] >= min_days) & (stats["med_close"] >= min_median_price) & (stats["med_adv"] >= min_median_adv))
        | ((stats.index.isin(kalshi_tickers)) & (stats["n_days"] >= 20))
    )
    kept_syms = sorted(stats.index[keep_mask].tolist())
    delisted_kept = int((stats.loc[kept_syms, "last_date"] < "2026-11-15").sum())
    kalshi_overlap = sorted([s for s in kept_syms if s in kalshi_tickers])
    print(
        f"Filtered survivor-free universe: {len(kept_syms):,} tickers "
        f"(incl. {delisted_kept:,} delisted/inactive before 2026-11-15, "
        f"{len(kalshi_overlap)}/{len(kalshi_tickers)} Kalshi single-stock perps)"
    )

    df = df[df["symbol"].isin(kept_syms)].copy()
    dates = sorted(df["date"].unique().tolist())
    # Drop any partial/weekend dates with < 200 symbols
    date_counts = df.groupby("date")["symbol"].nunique()
    dates = sorted(date_counts[date_counts >= 200].index.tolist())
    df = df[df["date"].isin(dates)].copy()

    T, N = len(dates), len(kept_syms)
    date_idx = {d: i for i, d in enumerate(dates)}
    sym_idx = {s: j for j, s in enumerate(kept_syms)}

    close = np.full((T, N), np.nan, dtype=np.float64)
    open_px = np.full((T, N), np.nan, dtype=np.float64)
    high_px = np.full((T, N), np.nan, dtype=np.float64)
    low_px = np.full((T, N), np.nan, dtype=np.float64)
    vol = np.full((T, N), np.nan, dtype=np.float64)
    dvol = np.full((T, N), np.nan, dtype=np.float64)

    r_idx = df["date"].map(date_idx).to_numpy(dtype=np.int64)
    c_idx = df["symbol"].map(sym_idx).to_numpy(dtype=np.int64)
    close[r_idx, c_idx] = df["close"].to_numpy(dtype=np.float64)
    open_px[r_idx, c_idx] = df["open"].to_numpy(dtype=np.float64)
    high_px[r_idx, c_idx] = df["high"].to_numpy(dtype=np.float64)
    low_px[r_idx, c_idx] = df["low"].to_numpy(dtype=np.float64)
    vol[r_idx, c_idx] = df["volume"].to_numpy(dtype=np.float64)
    dvol[r_idx, c_idx] = df["dollar_vol"].to_numpy(dtype=np.float64)

    ret, n_splits = _detect_and_adjust_splits(close, open_px)
    print(f"Panel shape: T={T} trading days ({dates[0]}..{dates[-1]}) x N={N} symbols | splits cleaned={n_splits}")

    # Join FINRA RegSHO daily short volume (CNMSshvolYYYYMMDD.txt) across ALL N symbols!
    short_ratio = np.full((T, N), np.nan, dtype=np.float64)
    short_vol_arr = np.full((T, N), np.nan, dtype=np.float64)
    finra_files_matched = 0
    if FINRA_DIR.exists():
        for fpath in sorted(FINRA_DIR.glob("CNMSshvol*.txt")):
            m = re.search(r"(\d{8})", fpath.name)
            if not m:
                continue
            ds = m.group(1)
            d_iso = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"
            t_i = date_idx.get(d_iso)
            if t_i is None:
                continue
            finra_files_matched += 1
            with fpath.open("r", encoding="utf-8", errors="ignore") as fh:
                header = fh.readline()
                for line in fh:
                    parts = line.strip().split("|")
                    if len(parts) < 5:
                        continue
                    sym = parts[1].strip().upper()
                    j = sym_idx.get(sym)
                    if j is None:
                        continue
                    try:
                        sv = float(parts[2])
                        tv = float(parts[4])
                        if tv > 0.0:
                            short_ratio[t_i, j] = sv / tv
                            short_vol_arr[t_i, j] = sv
                    except ValueError:
                        continue
    finra_cov = float(np.isfinite(short_ratio).sum() / max(1, np.isfinite(close).sum()))
    print(f"FINRA RegSHO matched {finra_files_matched}/{T} days | cell coverage={100.0 * finra_cov:.1f}%")

    # Join IBKR live SLB borrow rates
    slb_fee_bps = np.full(N, np.nan, dtype=np.float64)
    slb_avail = np.full(N, np.nan, dtype=np.float64)
    if SLB_PATH.exists():
        slb_raw = json.loads(SLB_PATH.read_text(encoding="utf-8"))
        slb_map = slb_raw.get("rates", slb_raw.get("symbols", slb_raw)) if isinstance(slb_raw, dict) else {}
        for j, sym in enumerate(kept_syms):
            rec = slb_map.get(sym)
            if isinstance(rec, dict):
                fr = rec.get("borrow_fee_bps_ann")
                if fr is None:
                    fr = rec.get("fee_rate_bps")
                if fr is None and rec.get("fee_rate_pct") is not None:
                    fr = float(rec["fee_rate_pct"]) * 100.0
                if fr is not None:
                    slb_fee_bps[j] = float(fr)
                av = rec.get("available_shares")
                if av is not None:
                    slb_avail[j] = float(av)
    slb_cov = int(np.isfinite(slb_fee_bps).sum())
    print(f"IBKR SLB borrow rate matched: {slb_cov}/{N} ({100.0 * slb_cov / max(1, N):.1f}%)")

    is_kalshi_perp = np.array([1 if s in kalshi_tickers else 0 for s in kept_syms], dtype=np.int8)
    is_delisted = np.array([1 if stats.loc[s, "last_date"] < "2026-11-15" else 0 for s in kept_syms], dtype=np.int8)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        dates=np.array(dates, dtype="U10"),
        symbols=np.array(kept_syms, dtype="U10"),
        close=close,
        open=open_px,
        high=high_px,
        low=low_px,
        volume=vol,
        dollar_vol=dvol,
        ret=ret,
        short_ratio=short_ratio,
        short_vol=short_vol_arr,
        slb_fee_bps=slb_fee_bps,
        slb_avail=slb_avail,
        is_kalshi_perp=is_kalshi_perp,
        is_delisted=is_delisted,
    )

    summary = {
        "source_dbn": str(RAW_EQUS.name),
        "n_days": T,
        "date_start": dates[0],
        "date_end": dates[-1],
        "n_symbols": N,
        "n_delisted_in_panel": int(is_delisted.sum()),
        "n_kalshi_perps_in_panel": int(is_kalshi_perp.sum()),
        "kalshi_perps_matched": kalshi_overlap,
        "splits_cleaned": n_splits,
        "finra_days_matched": finra_files_matched,
        "finra_cell_coverage_pct": round(100.0 * finra_cov, 2),
        "ibkr_slb_matched": slb_cov,
        "filters": {
            "min_days": min_days,
            "min_median_adv_usd": min_median_adv,
            "min_median_price_usd": min_median_price,
        },
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote survivor-free panel to {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.1f} MB)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-symbols", action="store_true", help="Pull $0.00 EQUS.MINI quarterly definition snapshots")
    parser.add_argument("--build-panel", action="store_true", help="Build local survivor-free NPZ panel (no network)")
    parser.add_argument("--max-cost-usd", type=float, default=0.0)
    args = parser.parse_args()
    if args.fetch_symbols:
        fetch_symbol_map(max_cost_usd=args.max_cost_usd)
    if args.build_panel:
        build_panel()
    if not args.fetch_symbols and not args.build_panel:
        parser.print_help()


if __name__ == "__main__":
    main()
