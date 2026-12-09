#!/usr/bin/env python3
"""Zero-Spend ($0) Diagnostic Probe for Databento & Massive API Capabilities & Exact Cost Quotes.

Safe by design:
  - Loads DATABENTO_API_KEY and MASSIVE_API_KEY strictly from gitignored work/.env.
  - NEVER prints API keys or raw secrets.
  - Calls ONLY Databento `metadata.*` endpoints ($0.00 cost) and 1-row Massive read-only probes.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.venue_setup_check import load_work_env  # noqa: E402


def probe_databento() -> dict[str, Any]:
    api_key = os.environ.get("DATABENTO_API_KEY", "").strip()
    if not api_key:
        return {"error": "DATABENTO_API_KEY not set"}

    import databento as db  # type: ignore[import-not-found]

    client = db.Historical(key=api_key)
    datasets_of_interest = ["EQUS.MINI", "EQUS.SUMMARY", "DBEQ.BASIC", "XNAS.ITCH", "XNYS.PILLAR", "OPRA.PILLAR"]
    ranges: dict[str, Any] = {}
    for ds in datasets_of_interest:
        try:
            r = client.metadata.get_dataset_range(dataset=ds)
            ranges[ds] = {"start": str(r.get("start", ""))[:10], "end": str(r.get("end", ""))[:10]}
        except Exception as exc:  # noqa: BLE001
            ranges[ds] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    print("=== DATABENTO DATASET RANGES ($0 metadata query) ===")
    for ds, info in ranges.items():
        print(f"  {ds:14s}: {info}")

    # Build exact clamped cost quotes based on each dataset's actual start/end range
    def clamp_start(ds: str, want: str) -> str:
        st = ranges.get(ds, {}).get("start", want)
        return max(st, want) if st and len(st) == 10 else want

    def clamp_end(ds: str, want: str) -> str:
        en = ranges.get(ds, {}).get("end", want)
        return min(en, want) if en and len(en) == 10 else want

    etf_10 = ["SPY", "QQQ", "IWM", "IGV", "XLK", "XLI", "XLF", "XLY", "XLC", "XLRE"]
    quote_specs = [
        ("equs_mini_daily_all", "EQUS.MINI", "ohlcv-1d", "raw_symbol", "ALL_SYMBOLS", clamp_start("EQUS.MINI", "2021-01-01"), clamp_end("EQUS.MINI", "2026-12-08")),
        ("equs_mini_def_all", "EQUS.MINI", "definition", "raw_symbol", "ALL_SYMBOLS", clamp_start("EQUS.MINI", "2021-01-01"), clamp_end("EQUS.MINI", "2026-12-08")),
        ("equs_mini_1m_10etf", "EQUS.MINI", "ohlcv-1m", "raw_symbol", etf_10, clamp_start("EQUS.MINI", "2023-12-01"), clamp_end("EQUS.MINI", "2026-12-08")),
        ("dbeq_basic_daily_all", "DBEQ.BASIC", "ohlcv-1d", "raw_symbol", "ALL_SYMBOLS", clamp_start("DBEQ.BASIC", "2021-01-01"), clamp_end("DBEQ.BASIC", "2026-12-08")),
        ("xnas_itch_daily_all", "XNAS.ITCH", "ohlcv-1d", "raw_symbol", "ALL_SYMBOLS", clamp_start("XNAS.ITCH", "2021-01-01"), clamp_end("XNAS.ITCH", "2026-12-08")),
        ("opra_ohlcv_1d_3etf_1y", "OPRA.PILLAR", "ohlcv-1d", "parent", ["SPY.OPT", "QQQ.OPT", "IWM.OPT"], clamp_start("OPRA.PILLAR", "2025-12-01"), clamp_end("OPRA.PILLAR", "2026-12-08")),
        ("opra_def_3etf_1y", "OPRA.PILLAR", "definition", "parent", ["SPY.OPT", "QQQ.OPT", "IWM.OPT"], clamp_start("OPRA.PILLAR", "2025-12-01"), clamp_end("OPRA.PILLAR", "2026-12-08")),
        ("opra_ohlcv_1d_nvda_meta_1y", "OPRA.PILLAR", "ohlcv-1d", "parent", ["NVDA.OPT", "META.OPT", "MSFT.OPT", "AMZN.OPT", "AAPL.OPT"], clamp_start("OPRA.PILLAR", "2025-12-01"), clamp_end("OPRA.PILLAR", "2026-12-08")),
    ]

    print("\n=== DATABENTO EXACT COST QUOTES ($0.00 SPENT) ===")
    quotes: list[dict[str, Any]] = []
    for name, ds, schema, stype, syms, st, en in quote_specs:
        if "error" in ranges.get(ds, {}):
            continue
        try:
            cost = float(
                client.metadata.get_cost(
                    dataset=ds,
                    symbols=syms,
                    schema=schema,
                    stype_in=stype,
                    start=st,
                    end=en,
                )
            )
            size_b = int(
                client.metadata.get_billable_size(
                    dataset=ds,
                    symbols=syms,
                    schema=schema,
                    stype_in=stype,
                    start=st,
                    end=en,
                )
            )
            row = {"name": name, "dataset": ds, "schema": schema, "start": st, "end": en, "cost_usd": round(cost, 4), "billable_mb": round(size_b / 1e6, 2)}
            quotes.append(row)
            print(f"  {name:28s} | {ds:11s} {schema:10s} ({st}..{en}) -> ${cost:8.2f} ({row['billable_mb']:8.2f} MB)")
        except Exception as exc:  # noqa: BLE001
            print(f"  {name:28s} | ERROR: {type(exc).__name__}: {str(exc)[:140]}")
            quotes.append({"name": name, "dataset": ds, "schema": schema, "error": str(exc)[:140]})

    return {"ranges": ranges, "quotes": quotes}


def probe_massive() -> dict[str, Any]:
    api_key = os.environ.get("MASSIVE_API_KEY", "").strip()
    if not api_key:
        return {"error": "MASSIVE_API_KEY not set"}

    # Massive.com (formerly Polygon.io) uses Authorization: Bearer <key> on api.massive.com
    endpoints = [
        ("active_stocks", "https://api.massive.com/v3/reference/tickers?market=stocks&active=true&limit=2"),
        ("delisted_stocks", "https://api.massive.com/v3/reference/tickers?market=stocks&active=false&limit=2"),
        ("dividends", "https://api.massive.com/v3/reference/dividends?ticker=AAPL&limit=2"),
        ("splits", "https://api.massive.com/v3/reference/splits?ticker=NVDA&limit=2"),
        ("daily_aggs_5y", "https://api.massive.com/v2/aggs/ticker/AAPL/range/1/day/2021-12-01/2026-12-04?adjusted=true&limit=5"),
        ("minute_aggs", "https://api.massive.com/v2/aggs/ticker/SPY/range/1/minute/2026-12-04/2026-12-04?limit=5"),
        ("grouped_daily_all_us", "https://api.massive.com/v2/aggs/grouped/locale/us/market/stocks/2026-12-04?adjusted=true"),
        ("options_contracts", "https://api.massive.com/v3/reference/options/contracts?underlying_ticker=SPY&limit=2"),
        ("sec_financials", "https://api.massive.com/vX/reference/financials?ticker=AAPL&limit=2"),
    ]

    print("\n=== MASSIVE API ENDPOINT & TIER PROBE (READ-ONLY) ===")
    results: dict[str, Any] = {}
    for name, url in endpoints:
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "SOLITON/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            cnt = data.get("count") or data.get("resultsCount") or len(data.get("results", []))
            status = data.get("status", "OK")
            results[name] = {"ok": True, "status": status, "count": cnt}
            print(f"  [OK   ] {name:22s} | status={status} count={cnt}")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:140]
            results[name] = {"ok": False, "http": exc.code, "msg": body}
            print(f"  [HTTP {exc.code}] {name:22s} | {body}")
        except Exception as exc:  # noqa: BLE001
            results[name] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:100]}"}
            print(f"  [ERR  ] {name:22s} | {type(exc).__name__}: {str(exc)[:100]}")
    return results


def main() -> int:
    load_work_env()
    db_res = probe_databento()
    ms_res = probe_massive()
    out = ROOT / "work/results/databento_massive_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"databento": db_res, "massive": ms_res}, indent=2), encoding="utf-8")
    print(f"\nSaved probe summary (gitignored): {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
