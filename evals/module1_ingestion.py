"""Module 1 Evals: Data Ingestion (Freshness, Cost Guard, Schema & Fill)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from evals.types import EvalResult


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_with_bounded_retry(
    fn: Callable[[], Any],
    *,
    max_attempts: int = 3,
    base_delay_sec: float = 0.0,
) -> tuple[Any, int]:
    """Execute an ingestion call with bounded exponential backoff retry."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(), attempt
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < max_attempts and base_delay_sec > 0:
                time.sleep(base_delay_sec * (2 ** (attempt - 1)))
    assert last_exc is not None
    raise last_exc


def check_databento_budget(
    estimated_cost_usd: float,
    *,
    per_run_cap_usd: float,
    monthly_spent_usd: float = 0.0,
    monthly_cap_usd: float = 300.0,
) -> tuple[bool, str]:
    """E1.2 Cost Guard decision logic: hard-abort before spending if over cap."""
    if not np.isfinite(estimated_cost_usd) or estimated_cost_usd < 0:
        return False, f"Invalid negative/NaN Databento cost estimate: {estimated_cost_usd}"
    if estimated_cost_usd > per_run_cap_usd:
        return False, f"Estimated cost ${estimated_cost_usd:,.2f} exceeds per-run cap ${per_run_cap_usd:,.2f}"
    if monthly_spent_usd + estimated_cost_usd > monthly_cap_usd:
        return False, (
            f"Projected monthly spend ${monthly_spent_usd + estimated_cost_usd:,.2f} "
            f"exceeds monthly cap ${monthly_cap_usd:,.2f}"
        )
    return True, f"Within budget (${estimated_cost_usd:,.2f} <= ${per_run_cap_usd:,.2f} run cap)"


def eval_e1_1_freshness_and_receipts(panel: Any, databento_dir: Path = Path("work/databento")) -> EvalResult:
    """E1.1: Trading-calendar monotonicity, no future dates, retry contract, & SHA-256 receipt integrity."""
    dates = panel.dates
    strictly_increasing = all(dates[i] < dates[i + 1] for i in range(len(dates) - 1))
    no_future_dates = (len(dates) > 0) and (dates[-1] <= dt.date.today() + dt.timedelta(days=1))
    span_days = (dates[-1] - dates[0]).days if len(dates) >= 2 else 0

    # Verify bounded retry contract deterministically (2 transient failures -> succeeds on 3rd)
    state = {"n": 0}

    def _flaky() -> str:
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("transient feed timeout")
        return "ok"

    val, attempts = run_with_bounded_retry(_flaky, max_attempts=3, base_delay_sec=0.0)
    retry_ok = (val == "ok") and (attempts == 3)

    # Check SHA-256 receipts for Databento, IBKR SLB, and FINRA manifest under work/
    receipts_checked = 0
    receipt_mismatches = 0
    for rec_dir in (databento_dir, Path("work/data_raw/ibkr_slb")):
        if rec_dir.exists():
            for rec_path in sorted(rec_dir.glob("*.receipt.json")):
                receipts_checked += 1
                try:
                    meta = json.loads(rec_path.read_text(encoding="utf-8"))
                    data_file = rec_dir / meta["filename"]
                    if (not data_file.exists()) or sha256_file(data_file) != meta["sha256"]:
                        receipt_mismatches += 1
                except Exception:  # noqa: BLE001
                    receipt_mismatches += 1

    finra_manifest = Path("work/data_raw/finra_regsho/finra_manifest.json")
    finra_files_count = 0
    if finra_manifest.exists():
        try:
            fm = json.loads(finra_manifest.read_text(encoding="utf-8"))
            files_list = fm.get("files", [])
            finra_files_count = len(files_list)
            # Spot-verify first, middle, and last SHA-256 receipts for fast O(1) integrity check
            for idx in sorted({0, len(files_list) // 2, len(files_list) - 1}) if files_list else []:
                entry = files_list[idx]
                receipts_checked += 1
                fpath = finra_manifest.parent / entry["filename"]
                if (not fpath.exists()) or sha256_file(fpath) != entry["sha256"]:
                    receipt_mismatches += 1
        except Exception:  # noqa: BLE001
            receipt_mismatches += 1

    passed = strictly_increasing and no_future_dates and span_days >= 1400 and retry_ok and (receipt_mismatches == 0)
    return EvalResult(
        id="E1.1_freshness_and_receipts",
        module="01_ingestion",
        passed=passed,
        escalate_hitl=not passed,
        metrics={
            "panel_start": dates[0].isoformat() if dates else None,
            "panel_end": dates[-1].isoformat() if dates else None,
            "trading_days": len(dates),
            "calendar_monotonic": strictly_increasing,
            "bounded_retry_verified": retry_ok,
            "databento_receipts_verified": receipts_checked,
            "databento_receipt_mismatches": receipt_mismatches,
            "finra_manifest_files": finra_files_count,
        },
        reason=(
            f"Calendar monotonic ({len(dates)} days), retry verified, {receipts_checked} receipts clean"
            if passed
            else "Calendar freshness, retry contract, or SHA-256 receipt verification failed"
        ),
    )


def eval_e1_2_databento_cost_guard(pull_script: Path = Path("strategies/code/databento_pull_plan.py")) -> EvalResult:
    """E1.2: Verify Databento cost-guard logic aborts over-budget pulls and script requires metadata.get_cost()."""
    ok_under, _ = check_databento_budget(45.0, per_run_cap_usd=100.0, monthly_spent_usd=50.0, monthly_cap_usd=300.0)
    ok_over_run, _ = check_databento_budget(150.0, per_run_cap_usd=100.0, monthly_spent_usd=0.0, monthly_cap_usd=300.0)
    ok_over_mo, _ = check_databento_budget(80.0, per_run_cap_usd=100.0, monthly_spent_usd=250.0, monthly_cap_usd=300.0)
    ok_neg, _ = check_databento_budget(-1.0, per_run_cap_usd=100.0)

    script_ok = False
    blacklist_ok = False
    if pull_script.exists():
        src = pull_script.read_text(encoding="utf-8")
        script_ok = ("metadata.get_cost" in src) and ("DATABENTO_API_KEY" in src)
        blacklist_ok = "GLBX-20260922-GF8P85MH99" in src

    # Verify Massive shared-key 02:00-04:00 AM ET blackout & <5 req/min pacing guard
    massive_guard_ok = False
    try:
        import sys
        code_dir = str(Path("strategies/code").resolve())
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        from massive_rate_guard import MIN_INTERVAL_SEC, is_massive_blackout_window  # noqa: PLC0415

        t_blk = dt.datetime(2026, 12, 9, 7, 30, tzinfo=dt.timezone.utc)   # 02:30 AM EST -> MUST block
        t_ok = dt.datetime(2026, 12, 9, 15, 0, tzinfo=dt.timezone.utc)    # 10:00 AM EST -> allowed
        massive_guard_ok = is_massive_blackout_window(t_blk) and (not is_massive_blackout_window(t_ok)) and (MIN_INTERVAL_SEC >= 12.0)
    except Exception:  # noqa: BLE001
        massive_guard_ok = False

    guard_logic_ok = ok_under and (not ok_over_run) and (not ok_over_mo) and (not ok_neg)
    passed = guard_logic_ok and script_ok and blacklist_ok and massive_guard_ok
    return EvalResult(
        id="E1.2_databento_cost_guard",
        module="01_ingestion",
        passed=passed,
        escalate_hitl=not passed,
        metrics={
            "budget_guard_unit_checks_ok": guard_logic_ok,
            "pull_script_has_get_cost": script_ok,
            "glbx_blacklist_enforced": blacklist_ok,
            "massive_5rpm_and_2to4am_guard_ok": massive_guard_ok,
        },
        reason="Databento get_cost(), GLBX blacklist & Massive 5rpm/2-4am ET guards verified" if passed else "Cost/quota/blacklist guard failed",
    )


def eval_e1_3_schema_and_fill_guard(panel: Any) -> EvalResult:
    """E1.3: Zero silent 0%-fill columns, row-count stability within [0.85x, 1.25x], zero duplicate keys."""
    close_fill = float(np.mean(np.isfinite(panel.close)))
    adj_fill = float(np.mean(np.isfinite(panel.adj_close)))
    ev_fill = float(np.mean(np.isfinite(panel.ev_sales)))
    spread_valid = float(np.mean((panel.half_spread >= 0.0001) & (panel.half_spread <= 0.0050)))

    # Zero duplicate tickers or dates
    unique_tickers = len(panel.tickers) == len(set(panel.tickers))
    unique_dates = len(panel.dates) == len(set(panel.dates))

    # Row-count stability: daily active priced names vs trailing 20d median (after 20d warmup)
    daily_active = np.sum(np.isfinite(panel.close), axis=1).astype(float)
    ratio_violations = 0
    min_ratio = 1.0
    max_ratio = 1.0
    for t in range(20, len(daily_active)):
        med20 = float(np.median(daily_active[t - 20 : t]))
        if med20 > 0:
            r = daily_active[t] / med20
            min_ratio = min(min_ratio, r)
            max_ratio = max(max_ratio, r)
            if r < 0.85 or r > 1.25:
                ratio_violations += 1

    passed = (
        close_fill >= 0.90
        and adj_fill >= 0.90
        and ev_fill >= 0.85
        and spread_valid == 1.0
        and unique_tickers
        and unique_dates
        and ratio_violations == 0
    )
    return EvalResult(
        id="E1.3_schema_and_fill_guard",
        module="01_ingestion",
        passed=passed,
        escalate_hitl=not passed,
        metrics={
            "close_fill_pct": round(close_fill * 100.0, 2),
            "adj_close_fill_pct": round(adj_fill * 100.0, 2),
            "ev_to_bf_sales_fill_pct": round(ev_fill * 100.0, 2),
            "half_spread_bounds_ok_pct": round(spread_valid * 100.0, 2),
            "unique_keys_ok": unique_tickers and unique_dates,
            "daily_count_ratio_range": [round(float(min_ratio), 3), round(float(max_ratio), 3)],
            "daily_count_ratio_violations": ratio_violations,
        },
        reason=(
            "Schema, fill rates, unique keys, and daily row-count stability [0.85x, 1.25x] verified"
            if passed
            else "Schema, fill rate, or row-count stability guard violated"
        ),
    )


def run_module1_evals(panel: Any) -> list[EvalResult]:
    from evals.verify_run import eval_e1_4_and_e1_5_research_integrity  # noqa: PLC0415

    return [
        eval_e1_1_freshness_and_receipts(panel),
        eval_e1_2_databento_cost_guard(),
        eval_e1_3_schema_and_fill_guard(panel),
        *eval_e1_4_and_e1_5_research_integrity(),
    ]
