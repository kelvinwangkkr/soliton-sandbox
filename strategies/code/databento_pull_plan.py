#!/usr/bin/env python3
"""Databento onboarding, E1.2 cost-guarded estimation, SHA-256 ingestion & E2.4 survivorship audit.

Safe by design:
  - Reads DATABENTO_API_KEY strictly from the environment (never stores or prints secrets).
  - Defaults to --estimate-only (prints exact dollar cost via metadata.get_cost()
    WITHOUT downloading or spending credits until --download is explicitly passed).
  - Enforces hard E1.2 per-run & monthly USD budget caps BEFORE calling timeseries.get_range().
  - Writes immutable raw .dbn.zst files + .receipt.json (SHA-256) strictly under gitignored work/databento/.
  - Includes --audit-downloaded to verify E2.4 survivorship-free delistings into work/data_clean/.

Usage (after creating work/.venv and installing databento + pyarrow/duckdb):
  $env:DATABENTO_API_KEY = "db-..."
  python strategies/code/databento_pull_plan.py --estimate-only
  python strategies/code/databento_pull_plan.py --download --phase equities_daily --max-run-cost-usd 100
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.module1_ingestion import check_databento_budget, run_with_bounded_retry, sha256_file  # noqa: E402
from execution.venue_setup_check import load_work_env  # noqa: E402


OUT_DIR = ROOT / "work/databento"
CLEAN_DIR = ROOT / "work/data_clean"
SPEND_LEDGER = OUT_DIR / "spend_ledger.json"

# Hard-blacklisted batch jobs / IDs that MUST NEVER be downloaded or fetched (Kelvin guardrail)
FORBIDDEN_DATABENTO_IDS = frozenset({"GLBX-20260922-GF8P85MH99"})


def assert_not_forbidden_databento_target(target: str) -> None:
    if any(bad in str(target) for bad in FORBIDDEN_DATABENTO_IDS):
        raise PermissionError(f"BLOCK_FORBIDDEN_DATABENTO_ID: '{target}' is explicitly blacklisted.")

DEFAULT_1M_PILOT_SYMBOLS = [
    "SPY", "QQQ", "IWM", "IGV", "XLK", "XLI", "XLF", "XLY", "XLC", "XLRE",
]
DEFAULT_OPRA_PILOT_SYMBOLS = ["SPY.OPT", "QQQ.OPT", "IWM.OPT"]


def build_pull_specs(
    *,
    phase: str = "all",
    symbols_1m_file: Path | None = None,
    opra_symbols_file: Path | None = None,
) -> list[dict[str, Any]]:
    syms_1m = list(DEFAULT_1M_PILOT_SYMBOLS)
    if symbols_1m_file and symbols_1m_file.exists():
        loaded = [ln.strip().upper() for ln in symbols_1m_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        if loaded:
            syms_1m = loaded

    syms_opra = list(DEFAULT_OPRA_PILOT_SYMBOLS)
    if opra_symbols_file and opra_symbols_file.exists():
        loaded = [ln.strip().upper() for ln in opra_symbols_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        if loaded:
            syms_opra = [s if s.endswith(".OPT") else f"{s}.OPT" for s in loaded]

    all_specs = [
        {
            "phase": "equities_daily",
            "name": "us_equities_daily_5y",
            "dataset": "EQUS.MINI",
            "schema": "ohlcv-1d",
            "stype_in": "raw_symbol",
            "symbols": "ALL_SYMBOLS",
            "start": "2023-03-28",
            "end": "2026-12-08",
            "purpose": "Full US NMS survivorship-free daily OHLCV (~10,000+ equities incl. 2023-2025 delistings; $0 on plan)",
        },
        {
            "phase": "equities_daily",
            "name": "us_equities_xnas_daily_5y",
            "dataset": "XNAS.ITCH",
            "schema": "ohlcv-1d",
            "stype_in": "raw_symbol",
            "symbols": "ALL_SYMBOLS",
            "start": "2021-01-01",
            "end": "2026-12-08",
            "purpose": "Full 5.9-yr Nasdaq ITCH survivorship-free daily OHLCV (2021-2026 incl. 2021-2025 delistings; $0 on plan)",
        },
        {
            "phase": "equities_1m",
            "name": "us_equities_1m_3y",
            "dataset": "EQUS.MINI",
            "schema": "ohlcv-1m",
            "stype_in": "raw_symbol",
            "symbols": syms_1m,
            "start": "2023-12-01",
            "end": "2026-12-04",
            "purpose": f"1-min intraday bars ({len(syms_1m)} symbols) for overnight-vs-intraday, 15:50 VWAP dislocation & 09:35 PEAD/spillover",
        },
        {
            "phase": "opra_options",
            "name": "opra_options_ohlcv_1y",
            "dataset": "OPRA.PILLAR",
            "schema": "ohlcv-1d",
            "stype_in": "parent",
            "symbols": syms_opra,
            "start": "2025-12-01",
            "end": "2026-12-04",
            "purpose": f"OPRA options daily OHLCV ({len(syms_opra)} roots) for IV skew, earnings implied-vs-realized move, and defined-risk $10k spreads",
        },
        {
            "phase": "opra_options",
            "name": "opra_options_def_1y",
            "dataset": "OPRA.PILLAR",
            "schema": "definition",
            "stype_in": "parent",
            "symbols": syms_opra,
            "start": "2025-12-01",
            "end": "2026-12-04",
            "purpose": "OPRA option contract strikes/expirations/put-call flags required for ATM straddle & 25-delta skew construction",
        },
    ]
    if phase == "all":
        return all_specs
    return [s for s in all_specs if s["phase"] == phase]


def _load_monthly_spent() -> float:
    if not SPEND_LEDGER.exists():
        return 0.0
    try:
        entries = json.loads(SPEND_LEDGER.read_text(encoding="utf-8"))
        ym = dt.date.today().strftime("%Y-%m")
        return float(sum(e.get("cost_usd", 0.0) for e in entries if str(e.get("date", "")).startswith(ym)))
    except Exception:  # noqa: BLE001
        return 0.0


def _append_spend(name: str, dataset: str, schema: str, cost_usd: float) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    if SPEND_LEDGER.exists():
        try:
            entries = json.loads(SPEND_LEDGER.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            entries = []
    entries.append(
        {
            "date": dt.date.today().isoformat(),
            "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "name": name,
            "dataset": dataset,
            "schema": schema,
            "cost_usd": round(float(cost_usd), 4),
        }
    )
    SPEND_LEDGER.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def audit_downloaded_equs() -> int:
    """Inspect downloaded us_equities_daily_5y.dbn.zst and write E2.4 survivorship audit metadata."""
    dbn_path = OUT_DIR / "us_equities_daily_5y.dbn.zst"
    if not dbn_path.exists():
        print(f"No downloaded EQUS.MINI file found at {dbn_path}. Run with --download first.")
        return 1
    try:
        import databento as db  # type: ignore[import-not-found]
    except ImportError:
        print("ERROR: `databento` package not installed in current Python environment.", file=sys.stderr)
        return 1

    store = db.DBNStore.from_file(str(dbn_path))
    df = store.to_df().reset_index()
    sym_col = "symbol" if ("symbol" in df.columns and df["symbol"].notna().any()) else "instrument_id"
    ts_col = "ts_event" if "ts_event" in df.columns else df.columns[0]
    if sym_col not in df.columns:
        print("ERROR: neither `symbol` nor `instrument_id` column found in decoded DBN frame.", file=sys.stderr)
        return 1

    last_ts = df.groupby(sym_col)[ts_col].max()
    last_dates = [ts.date() if hasattr(ts, "date") else dt.date.fromisoformat(str(ts)[:10]) for ts in last_ts]
    delist_21_25 = int(sum(1 for d in last_dates if dt.date(2021, 1, 1) <= d <= dt.date(2025, 12, 31)))
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    audit = {
        "audited_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source_file": dbn_path.name,
        "source_sha256": sha256_file(dbn_path),
        "total_unique_symbols": int(len(last_dates)),
        "total_rows": int(len(df)),
        "delistings_2021_2025": delist_21_25,
    }
    out_meta = CLEAN_DIR / "databento_equs_audit.json"
    out_meta.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[E2.4 AUDIT] Wrote {out_meta}: {audit}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="E1.2 Cost-guarded Databento estimator & downloader into work/databento/."
    )
    parser.add_argument(
        "--phase",
        choices=["all", "equities_daily", "equities_1m", "opra_options"],
        default="all",
        help="Subset of pull specs to estimate or download.",
    )
    parser.add_argument("--estimate-only", action="store_true", default=True, help="Query metadata.get_cost() only (default).")
    parser.add_argument("--download", action="store_true", help="Download datasets to work/databento/ (spends Databento credits).")
    parser.add_argument("--max-run-cost-usd", type=float, default=100.0, help="E1.2 hard per-run budget cap in USD.")
    parser.add_argument("--monthly-cap-usd", type=float, default=300.0, help="E1.2 hard monthly budget cap in USD.")
    parser.add_argument("--symbols-1m-file", type=Path, default=None, help="Optional newline-separated symbol list for EQUS.MINI 1-min pull.")
    parser.add_argument("--opra-symbols-file", type=Path, default=None, help="Optional newline-separated equity root list for OPRA.PILLAR pull.")
    parser.add_argument("--audit-downloaded", action="store_true", help="Audit downloaded EQUS.MINI daily DBN for E2.4 survivorship metadata.")
    args = parser.parse_args()

    if args.audit_downloaded:
        return audit_downloaded_equs()

    load_work_env()
    specs = build_pull_specs(
        phase=args.phase,
        symbols_1m_file=args.symbols_1m_file,
        opra_symbols_file=args.opra_symbols_file,
    )

    api_key = os.environ.get("DATABENTO_API_KEY", "").strip()
    if not api_key:
        print("DATABENTO_API_KEY is not set in environment. Planned E1.2-guarded pulls:")
        for spec in specs:
            print(
                f"  - [{spec['phase']:14s}] {spec['name']:24s} | {spec['dataset']:11s} | {spec['schema']:10s} | "
                f"{spec['start']}..{spec['end']} | {spec['purpose']}"
            )
        print(
            "\nNext steps:\n"
            "  1. Create venv in work/.venv and install `databento pyarrow duckdb pandas`.\n"
            "  2. Set $env:DATABENTO_API_KEY in PowerShell (never commit to Git).\n"
            "  3. Run: python strategies/code/databento_pull_plan.py --estimate-only"
        )
        return 0

    try:
        import databento as db  # type: ignore[import-not-found]
    except ImportError:
        print("ERROR: `databento` package not installed. Create venv under work/.venv and run `pip install databento`.", file=sys.stderr)
        return 1

    client = db.Historical(key=api_key)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly_spent = _load_monthly_spent()

    # Step 1: Always estimate ALL selected specs BEFORE any download (E1.2 Cost Guard)
    estimates: list[tuple[dict[str, Any], float]] = []
    total_cost = 0.0
    for spec in specs:
        assert_not_forbidden_databento_target(spec["name"])
        assert_not_forbidden_databento_target(spec["dataset"])
        cost, _ = run_with_bounded_retry(
            lambda s=spec: float(
                client.metadata.get_cost(
                    dataset=s["dataset"],
                    symbols=s["symbols"],
                    schema=s["schema"],
                    stype_in=s["stype_in"],
                    start=s["start"],
                    end=s["end"],
                )
            ),
            max_attempts=3,
            base_delay_sec=1.0,
        )
        estimates.append((spec, cost))
        total_cost += cost
        print(f"[COST] {spec['name']:24s} | {spec['dataset']:11s} {spec['schema']:10s} ({spec['start']}..{spec['end']}) -> ${cost:,.2f}")

    print(f"[TOTAL ESTIMATED COST] ${total_cost:,.2f} (month-to-date spent: ${monthly_spent:,.2f})")

    if not args.download:
        ok, msg = check_databento_budget(
            total_cost,
            per_run_cap_usd=args.max_run_cost_usd,
            monthly_spent_usd=monthly_spent,
            monthly_cap_usd=args.monthly_cap_usd,
        )
        print(f"[E1.2 BUDGET CHECK] {'PASS' if ok else 'OVER_CAP'}: {msg}")
        return 0

    # Hard abort before spending if over cap
    ok, msg = check_databento_budget(
        total_cost,
        per_run_cap_usd=args.max_run_cost_usd,
        monthly_spent_usd=monthly_spent,
        monthly_cap_usd=args.monthly_cap_usd,
    )
    if not ok:
        print(f"ABORT [E1.2 COST GUARD]: {msg}. Raise cap only with Kelvin's explicit sign-off.", file=sys.stderr)
        return 2

    # Step 2: Download with bounded retry + immutable SHA-256 receipts (E1.1)
    for spec, cost in estimates:
        out_path = OUT_DIR / f"{spec['name']}.dbn.zst"
        print(f"[DOWNLOAD] {spec['name']} -> {out_path} (est ${cost:,.2f}) ...")
        run_with_bounded_retry(
            lambda s=spec, p=out_path: client.timeseries.get_range(
                dataset=s["dataset"],
                symbols=s["symbols"],
                schema=s["schema"],
                stype_in=s["stype_in"],
                start=s["start"],
                end=s["end"],
                path=str(p),
            ),
            max_attempts=3,
            base_delay_sec=2.0,
        )
        digest = sha256_file(out_path)
        receipt = {
            "filename": out_path.name,
            "sha256": digest,
            "bytes": out_path.stat().st_size,
            "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "dataset": spec["dataset"],
            "schema": spec["schema"],
            "stype_in": spec["stype_in"],
            "start": spec["start"],
            "end": spec["end"],
            "estimated_cost_usd": round(cost, 4),
        }
        rec_path = OUT_DIR / f"{spec['name']}.receipt.json"
        rec_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        _append_spend(spec["name"], spec["dataset"], spec["schema"], cost)
        print(f"           Saved {out_path.name} ({out_path.stat().st_size:,} bytes, sha256={digest[:12]}...)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
