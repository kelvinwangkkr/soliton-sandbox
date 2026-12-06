"""Unified Institutional Coverage Registry, Watermark Queue & Manual-Pull Reminder Engine.

Tracks per-name, per-source freshness across the full 2,900+ security coverage universe
(T0 Active/Pre-Print, T1 Core Coverage, T2 Broad Universe) in a lightweight SQLite store
whose normalized schema maps 1:1 to Postgres tables in the institutional monorepo.

Design principles:
- Primary consensus = Bloomberg (FMP consensus estimates are inaccurate and excluded).
- Broad baseline prices/filings/SI/borrow/transcripts = Cloud Run (Tiingo, EDGAR, FINRA,
  IBorrowDesk, FMP transcripts), supplemented by Bloomberg (consensus, implied moves,
  non-US SI) and Quartr (earnings calls, conferences, earnings decks, IR presentations).
- Active HF holders & manager letters = hfbestideas MCP (budget-capped, on-demand/quarterly).
- Manual sell-side notes/models (AlphaSense) = earnings-triggered reminders (T-7 pre-print
  and T+1 post-print), automatically cleared once a fresh file/receipt lands.
- Zero external dependencies (Python 3.12 stdlib only), injectable clock for deterministic
  testing, and zero licensed rows or secrets written to Git.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Tiers, Sources & Institutional SLA / Daily Rate-Limit Budget Policies
# ---------------------------------------------------------------------------

TIER_T0 = "T0_ACTIVE"
TIER_T1 = "T1_CORE"
TIER_T2 = "T2_UNIVERSE"

TIER_PRIORITY: dict[str, int] = {
    TIER_T0: 0,
    TIER_T1: 1,
    TIER_T2: 2,
}


@dataclass(frozen=True)
class SourcePolicy:
    name: str
    mode: str  # "automated_cloud" | "automated_local" | "mcp_budgeted" | "manual_reminded"
    sla_days_t0: int
    sla_days_t1: int
    sla_days_t2: int | None  # None = not scheduled routinely for T2 (event-driven/on-demand)
    default_daily_budget: int
    est_cells_per_name_t1: int = 0
    est_cells_per_name_t2: int = 0
    description: str = ""


SOURCE_POLICIES: dict[str, SourcePolicy] = {
    "bbg_consensus": SourcePolicy(
        name="bbg_consensus",
        mode="automated_local",
        sla_days_t0=2,
        sla_days_t1=2,
        sla_days_t2=30,
        default_daily_budget=120,  # T2 rotating lean cap (~1,440 cells/day)
        est_cells_per_name_t1=25,
        est_cells_per_name_t2=12,
        description="Bloomberg primary consensus estimates (replaces inaccurate FMP estimates)",
    ),
    "prices": SourcePolicy(
        name="prices",
        mode="automated_cloud",
        sla_days_t0=2,
        sla_days_t1=2,
        sla_days_t2=5,
        default_daily_budget=3000,
        description="Daily OHLCV prices (Tiingo Cloud Run primary; BBG fallback for non-US)",
    ),
    "short_interest": SourcePolicy(
        name="short_interest",
        mode="automated_cloud",
        sla_days_t0=18,
        sla_days_t1=18,
        sla_days_t2=21,
        default_daily_budget=3000,
        description="FINRA bi-monthly short interest supplemented by Bloomberg (esp. non-US)",
    ),
    "borrow": SourcePolicy(
        name="borrow",
        mode="automated_cloud",
        sla_days_t0=2,
        sla_days_t1=2,
        sla_days_t2=7,
        default_daily_budget=3000,
        description="IBorrowDesk daily borrow fee/availability supplemented by Bloomberg",
    ),
    "bbg_implied_move": SourcePolicy(
        name="bbg_implied_move",
        mode="automated_local",
        sla_days_t0=5,
        sla_days_t1=7,
        sla_days_t2=None,
        default_daily_budget=50,
        est_cells_per_name_t1=4,
        description="Bloomberg weekly options implied earnings move",
    ),
    "sec_filings": SourcePolicy(
        name="sec_filings",
        mode="automated_cloud",
        sla_days_t0=1,
        sla_days_t1=2,
        sla_days_t2=7,
        default_daily_budget=3000,
        description="SEC EDGAR 10-K/10-Q/8-K/20-F, Form 4, Schedule 13D/13G (Raj Cloud Run)",
    ),
    "quartr": SourcePolicy(
        name="quartr",
        mode="automated_cloud",
        sla_days_t0=1,
        sla_days_t1=1,
        sla_days_t2=None,
        default_daily_budget=75,
        description="Quartr transcripts (earnings, conferences, investor days), decks & IR docs",
    ),
    "ir_presentations": SourcePolicy(
        name="ir_presentations",
        mode="automated_cloud",
        sla_days_t0=3,
        sla_days_t1=7,
        sla_days_t2=None,
        default_daily_budget=75,
        description="Earnings presentations, shareholder letters & investor day slide decks",
    ),
    "hfbestideas": SourcePolicy(
        name="hfbestideas",
        mode="mcp_budgeted",
        sla_days_t0=45,
        sla_days_t1=90,
        sla_days_t2=None,
        default_daily_budget=10,  # Hard cap respecting 100 req / 50 pitch daily limit
        description="Active HF holders & quarterly manager letters via hfbestideas MCP",
    ),
    "sellside": SourcePolicy(
        name="sellside",
        mode="manual_reminded",
        sla_days_t0=14,
        sla_days_t1=45,
        sla_days_t2=None,
        default_daily_budget=15,
        description="Manual AlphaSense sell-side notes & broker models (earnings-reminded)",
    ),
    "daloopa": SourcePolicy(
        name="daloopa",
        mode="automated_cloud",
        sla_days_t0=7,
        sla_days_t1=14,
        sla_days_t2=None,
        default_daily_budget=100,
        description="Daloopa structured historical financials & non-GAAP KPIs",
    ),
}

ALL_SOURCES: tuple[str, ...] = tuple(SOURCE_POLICIES.keys())

DATE_RE = re.compile(r"(202[0-9])[-_]?([01]\d)[-_]?([0-3]\d)")
MONTH_MAP = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

# ---------------------------------------------------------------------------
# Database Schema & Connection Helpers
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS securities (
    ticker TEXT PRIMARY KEY,
    relpath TEXT NOT NULL DEFAULT '',
    company TEXT NOT NULL DEFAULT '',
    region TEXT NOT NULL DEFAULT '',
    country TEXT NOT NULL DEFAULT '',
    tier TEXT NOT NULL DEFAULT 'T2_UNIVERSE',
    cik TEXT NOT NULL DEFAULT '',
    figi TEXT NOT NULL DEFAULT '',
    bbg_security TEXT NOT NULL DEFAULT '',
    quartr_company_id TEXT NOT NULL DEFAULT '',
    currency TEXT NOT NULL DEFAULT 'USD',
    is_sec_filer INTEGER NOT NULL DEFAULT 1,
    has_model_dir INTEGER NOT NULL DEFAULT 0,
    next_earnings_date TEXT NOT NULL DEFAULT '',
    earnings_date_status TEXT NOT NULL DEFAULT '',
    next_event_date TEXT NOT NULL DEFAULT '',
    next_event_desc TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS source_watermarks (
    ticker TEXT NOT NULL,
    source TEXT NOT NULL,
    last_pulled_at TEXT NOT NULL DEFAULT '',
    latest_data_dt TEXT NOT NULL DEFAULT '',
    file_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'missing',
    sla_days INTEGER,
    notes TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (ticker, source),
    FOREIGN KEY (ticker) REFERENCES securities(ticker) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS pull_runs (
    run_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL DEFAULT '',
    requested_count INTEGER NOT NULL DEFAULT 0,
    succeeded_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    circuit_breaker_tripped INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_securities_tier ON securities(tier);
CREATE INDEX IF NOT EXISTS idx_securities_earnings ON securities(next_earnings_date);
CREATE INDEX IF NOT EXISTS idx_watermarks_source_status ON source_watermarks(source, status);
"""


def connect_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(SCHEMA_SQL)
    return conn


def _parse_iso_date(val: str | None) -> date | None:
    if not val:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", val.strip())
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _sla_for_tier(source: str, tier: str) -> int | None:
    pol = SOURCE_POLICIES[source]
    if tier == TIER_T0:
        return pol.sla_days_t0
    if tier == TIER_T1:
        return pol.sla_days_t1
    return pol.sla_days_t2


def compute_watermark_status(
    source: str,
    tier: str,
    last_pulled_at: str,
    latest_data_dt: str,
    *,
    as_of: date,
    is_sec_filer: bool = True,
    explicit_na: bool = False,
) -> tuple[str, int | None]:
    """Compute canonical freshness status ('ok', 'stale', 'missing', 'na')."""
    if explicit_na:
        return "na", None
    if source == "sec_filings" and not is_sec_filer:
        return "na", None
    sla = _sla_for_tier(source, tier)
    if sla is None:
        # Not routinely scheduled for this tier unless populated
        ref = _parse_iso_date(last_pulled_at) or _parse_iso_date(latest_data_dt)
        return ("ok" if ref else "na"), None
    ref = _parse_iso_date(last_pulled_at) or _parse_iso_date(latest_data_dt)
    if ref is None:
        return "missing", sla
    age_days = (as_of - ref).days
    return ("ok" if age_days <= sla else "stale"), sla


# ---------------------------------------------------------------------------
# Parsers for Existing Local Ecosystem Files
# ---------------------------------------------------------------------------


def parse_calendar_markdown(calendar_path: Path, ref_year: int = 2026) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Parse CALENDAR_46_to_*.md for (next_earnings_date, status) and (next_event_date, desc).

    Returns:
        earnings_map: {ticker: (YYYY-MM-DD, 'confirmed'|'estimated'|'delayed')}
        events_map:   {ticker: (YYYY-MM-DD, event_description)}
    """
    earnings_map: dict[str, tuple[str, str]] = {}
    events_map: dict[str, tuple[str, str]] = {}
    if not calendar_path.is_file():
        return earnings_map, events_map

    text = calendar_path.read_text(encoding="utf-8", errors="ignore")
    section = ""
    date_day_mon = re.compile(r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(?:\s+(\d{4}))?\b", re.I)

    def extract_date(s: str) -> str:
        m = date_day_mon.search(s)
        if not m:
            return ""
        day = int(m.group(1))
        mon = MONTH_MAP[m.group(2).lower()]
        yr = int(m.group(3)) if m.group(3) else (ref_year + 1 if mon <= 4 else ref_year)
        try:
            return date(yr, mon, day).isoformat()
        except ValueError:
            return ""

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("## "):
            section = line[3:].strip().lower()
            continue
        if not line.startswith("|") or line.startswith("|---") or line.startswith("| Name") or line.startswith("| Date"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if section.startswith("company events") and len(cells) >= 3:
            dt = extract_date(cells[0])
            t = cells[1].upper()
            ev = cells[2]
            if dt and re.match(r"^[A-Z0-9.-]{1,10}$", t):
                # Keep the earliest upcoming event (or overwrite if none)
                if t not in events_map or dt > events_map[t][0]:
                    events_map[t] = (dt, ev)
        elif section.startswith("next print") and len(cells) >= 3:
            t = cells[0].upper()
            nxt = cells[1]
            st_raw = cells[2].lower()
            if not re.match(r"^[A-Z0-9.-]{1,10}$", t):
                continue
            if "delayed" in nxt.lower() or "no date" in st_raw:
                earnings_map[t] = ("", "delayed")
            else:
                dt = extract_date(nxt)
                if dt:
                    status = "confirmed" if ("announced" in st_raw or "confirmed" in st_raw) else "estimated"
                    earnings_map[t] = (dt, status)
    return earnings_map, events_map


def _latest_date_in_csv(path: Path, date_col: str = "date") -> str:
    if not path.is_file():
        return ""
    try:
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or date_col not in reader.fieldnames:
                return ""
            best = ""
            for row in reader:
                v = (row.get(date_col) or "").strip()[:10]
                if len(v) == 10 and v[4] == "-" and v > best:
                    best = v
            return best
    except Exception:
        return ""


def _scan_dir_stats(directory: Path) -> tuple[int, str, str]:
    """Return (file_count, latest_mtime_YYYY-MM-DD, latest_filename_date_YYYY-MM-DD)."""
    if not directory.is_dir():
        return 0, "", ""
    count = 0
    latest_mt = 0.0
    latest_doc = ""
    for p in directory.rglob("*"):
        if not p.is_file():
            continue
        count += 1
        try:
            mt = p.stat().st_mtime
            if mt > latest_mt:
                latest_mt = mt
        except OSError:
            pass
        for m in DATE_RE.finditer(p.name):
            y, mo, da = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if 1 <= mo <= 12 and 1 <= da <= 31:
                dt = f"{y:04d}-{mo:02d}-{da:02d}"
                if dt > latest_doc:
                    latest_doc = dt
    mt_str = datetime.fromtimestamp(latest_mt).strftime("%Y-%m-%d") if latest_mt > 0 else ""
    return count, mt_str, latest_doc


def _extract_receipt_metadata(ticker_dir: Path) -> tuple[str, str]:
    """Return (quartr_company_id, latest_quartr_receipt_date) from local receipts."""
    quartr_id = ""
    latest_q_dt = ""
    for rp in sorted(ticker_dir.glob("sourcepack_addendum_receipt_*.json"), reverse=True):
        try:
            data = json.loads(rp.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if isinstance(data, dict):
            qid = data.get("quartr_company_id")
            if qid and not quartr_id:
                quartr_id = str(qid)
            is_q = (
                "quartr" in rp.name.lower()
                or str(data.get("provider", "")).lower() == "quartr"
                or bool(qid)
            )
            if is_q:
                m = DATE_RE.search(rp.name)
                if m:
                    dt = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                    if dt > latest_q_dt:
                        latest_q_dt = dt
        if quartr_id and latest_q_dt:
            break
    return quartr_id, latest_q_dt


# ---------------------------------------------------------------------------
# Disk Sync Across All 2,922+ Names
# ---------------------------------------------------------------------------


def sync_from_disk(
    conn: sqlite3.Connection,
    *,
    coverage_root: Path,
    region_map_csv: Path,
    open_list_json: Path | None = None,
    mvp_tickers: Sequence[str] | None = None,
    calendar_md: Path | None = None,
    as_of: date | None = None,
    t0_lookahead_days: int = 14,
    t0_lookback_days: int = 3,
) -> dict[str, int]:
    """Populate/refresh the entire coverage registry from disk."""
    today = as_of or date.today()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    open_tickers: set[str] = set()
    bbg_overrides: dict[str, str] = {}
    if open_list_json and open_list_json.is_file():
        ol = json.loads(open_list_json.read_text(encoding="utf-8"))
        open_tickers = {str(t).upper() for t in ol.get("open_for_writes", [])}
        for t, cfg in ol.get("bloomberg", {}).items():
            if isinstance(cfg, dict) and cfg.get("security"):
                bbg_overrides[str(t).upper()] = str(cfg["security"])
        for t, sec in ol.get("universe_snapshot", {}).get("securities", {}).items():
            bbg_overrides.setdefault(str(t).upper(), str(sec))

    mvp_set = {t.upper() for t in (mvp_tickers or [])}
    t1_set = open_tickers | mvp_set

    earnings_map, events_map = (
        parse_calendar_markdown(calendar_md, ref_year=today.year)
        if calendar_md and calendar_md.is_file()
        else ({}, {})
    )

    stats = {"total": 0, "t0": 0, "t1": 0, "t2": 0, "missing_folders": 0}
    seen_tickers: set[str] = set()

    with region_map_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        rows = list(csv.DictReader(f))

    cur = conn.cursor()
    for row in rows:
        ticker = (row.get("ticker") or "").strip().upper()
        if not ticker or ticker in seen_tickers:
            continue
        seen_tickers.add(ticker)
        relpath = (row.get("relpath") or "").strip().replace("\\", "/")
        company = (row.get("company") or "").strip()
        region = (row.get("region") or "").strip()
        country = (row.get("country") or "").strip()

        earn_dt, earn_status = earnings_map.get(ticker, ("", ""))
        ev_dt, ev_desc = events_map.get(ticker, ("", ""))

        # Determine Tier (auto-promote T1 names with imminent/recent earnings into T0_ACTIVE)
        tier = TIER_T1 if ticker in t1_set else TIER_T2
        earn_parsed = _parse_iso_date(earn_dt)
        if tier == TIER_T1 and earn_parsed is not None:
            delta = (earn_parsed - today).days
            if -t0_lookback_days <= delta <= t0_lookahead_days:
                tier = TIER_T0

        tdir = coverage_root / relpath if relpath else coverage_root / ticker
        folder_exists = tdir.is_dir()
        if not folder_exists:
            stats["missing_folders"] += 1

        cik = ""
        figi = ""
        currency = "USD"
        quartr_id = ""
        latest_q_receipt = ""
        has_model_dir = 0
        is_sec_filer = 0 if (country and country.upper() not in {"US", "USA"} and region.lower() == "europe" and ticker == "ENR") else 1

        bbg_sec = bbg_overrides.get(ticker, f"{ticker} US Equity")
        if bbg_sec and not bbg_sec.endswith("US Equity") and region.lower() in {"europe", "asia"}:
            # Non-US primary listing without ADR/20-F unless company.json carries a CIK
            is_sec_filer = 0

        if folder_exists:
            has_model_dir = 1 if (tdir / "models").is_dir() else 0
            cj = tdir / "company.json"
            if cj.is_file():
                try:
                    cdata = json.loads(cj.read_text(encoding="utf-8", errors="ignore"))
                    cik = str(cdata.get("cik") or "").strip()
                    if cik and cik.isdigit():
                        cik = cik.zfill(10)
                        is_sec_filer = 1
                    figi = str(cdata.get("figi") or cdata.get("composite_figi") or "").strip()
                    if cdata.get("currency"):
                        currency = str(cdata["currency"]).strip().upper()
                except Exception:
                    pass
            if tier in (TIER_T0, TIER_T1):
                quartr_id, latest_q_receipt = _extract_receipt_metadata(tdir)
                if not cik:
                    sec_dir = tdir / "materials" / "sec"
                    if sec_dir.is_dir():
                        for rf in sorted(sec_dir.glob("*.receipt.json"))[:15]:
                            try:
                                raw_rf = rf.read_text(encoding="utf-8-sig", errors="ignore")
                                rd = json.loads(raw_rf)
                                cand = str(rd.get("cik") or rd.get("entity_cik") or "").strip()
                                if not cand:
                                    for uk in ("url", "source_url", "filing_url", "index_url"):
                                        m_ed = re.search(r"/edgar/data/0*(\d{4,10})/", str(rd.get(uk) or ""))
                                        if m_ed:
                                            cand = m_ed.group(1)
                                            break
                                if cand and cand.isdigit():
                                    cik = cand.zfill(10)
                                    is_sec_filer = 1
                                    break
                            except Exception:
                                continue
                if (tdir / "materials" / "filings_de").is_dir() and not cik:
                    is_sec_filer = 0

        cur.execute(
            """
            INSERT INTO securities (
                ticker, relpath, company, region, country, tier, cik, figi,
                bbg_security, quartr_company_id, currency, is_sec_filer,
                has_model_dir, next_earnings_date, earnings_date_status,
                next_event_date, next_event_desc, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                relpath=excluded.relpath,
                company=CASE WHEN excluded.company != '' THEN excluded.company ELSE securities.company END,
                region=excluded.region,
                country=excluded.country,
                tier=excluded.tier,
                cik=CASE WHEN excluded.cik != '' THEN excluded.cik ELSE securities.cik END,
                figi=CASE WHEN excluded.figi != '' THEN excluded.figi ELSE securities.figi END,
                bbg_security=excluded.bbg_security,
                quartr_company_id=CASE WHEN excluded.quartr_company_id != '' THEN excluded.quartr_company_id ELSE securities.quartr_company_id END,
                currency=excluded.currency,
                is_sec_filer=excluded.is_sec_filer,
                has_model_dir=excluded.has_model_dir,
                next_earnings_date=CASE WHEN excluded.next_earnings_date != '' THEN excluded.next_earnings_date ELSE securities.next_earnings_date END,
                earnings_date_status=CASE WHEN excluded.earnings_date_status != '' THEN excluded.earnings_date_status ELSE securities.earnings_date_status END,
                next_event_date=CASE WHEN excluded.next_event_date != '' THEN excluded.next_event_date ELSE securities.next_event_date END,
                next_event_desc=CASE WHEN excluded.next_event_desc != '' THEN excluded.next_event_desc ELSE securities.next_event_desc END,
                updated_at=excluded.updated_at
            """,
            (
                ticker,
                relpath,
                company,
                region,
                country,
                tier,
                cik,
                figi,
                bbg_sec,
                quartr_id,
                currency,
                is_sec_filer,
                has_model_dir,
                earn_dt,
                earn_status,
                ev_dt,
                ev_desc,
                now_iso,
            ),
        )

        # Populate watermarks
        md_dir = tdir / "market-data"
        mat_dir = tdir / "materials"

        if tier in (TIER_T0, TIER_T1) and folder_exists:
            # Deep per-source scan for T0 & T1 core names
            cons_dt = _latest_date_in_csv(md_dir / f"consensus_{ticker}.csv", "pulled_at") or _latest_date_in_csv(
                md_dir / f"consensus_{ticker}.csv", "date"
            )
            snap_p = md_dir / f"snapshot_{ticker}.csv"
            snap_mt = datetime.fromtimestamp(snap_p.stat().st_mtime).strftime("%Y-%m-%d") if snap_p.is_file() else ""
            px_dt = _latest_date_in_csv(md_dir / f"prices_{ticker}.csv", "date")
            si_dt = _latest_date_in_csv(md_dir / f"short_interest_{ticker}.csv", "settlement_date") or _latest_date_in_csv(
                md_dir / f"short_interest_{ticker}.csv", "date"
            )
            si_pulled = _latest_date_in_csv(md_dir / f"short_interest_{ticker}.csv", "pulled_at") or si_dt

            # Weekly implied move file date
            im_files = sorted(md_dir.glob(f"implied_move_{ticker}_*.csv"))
            im_dt = ""
            if im_files:
                m = DATE_RE.search(im_files[-1].name)
                if m:
                    im_dt = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"

            sec_n, sec_mt, sec_doc = _scan_dir_stats(mat_dir / "sec")
            tr_n, tr_mt, tr_doc = _scan_dir_stats(mat_dir / "transcripts")
            ir_n, ir_mt, ir_doc = _scan_dir_stats(mat_dir / "ir")
            ss_n, ss_mt, ss_doc = _scan_dir_stats(mat_dir / "sellside")
            pos_n, pos_mt, pos_doc = _scan_dir_stats(mat_dir / "positioning")
            mod_n, mod_mt, _ = _scan_dir_stats(tdir / "models")

            quartr_pulled = max(latest_q_receipt, tr_mt) if (latest_q_receipt or tr_mt) else ""
            quartr_doc = tr_doc

            # Check if hfbestideas files exist in positioning
            hfb_files = list((mat_dir / "positioning").glob("*hfbestideas*")) if (mat_dir / "positioning").is_dir() else []
            hfb_mt = (
                datetime.fromtimestamp(max(p.stat().st_mtime for p in hfb_files)).strftime("%Y-%m-%d")
                if hfb_files
                else ""
            )

            # Check if daloopa files exist in models/
            dal_files = list((tdir / "models").glob("*daloopa*")) if (tdir / "models").is_dir() else []
            dal_mt = (
                datetime.fromtimestamp(max(p.stat().st_mtime for p in dal_files)).strftime("%Y-%m-%d")
                if dal_files
                else ""
            )

            source_obs: dict[str, tuple[str, str, int, bool, str]] = {
                "bbg_consensus": (cons_dt or snap_mt, cons_dt, 1 if cons_dt else 0, False, "BBG primary consensus"),
                "prices": (px_dt or snap_mt, px_dt, 1 if px_dt else 0, False, "BBG/Tiingo daily prices"),
                "short_interest": (si_pulled, si_dt, 1 if si_dt else 0, False, "FINRA + BBG supplement"),
                "borrow": ("", "", 0, False, "Pending Raj IBorrowDesk onboarding"),
                "bbg_implied_move": (im_dt, im_dt, len(im_files), False, "Weekly BBG implied move"),
                "sec_filings": (sec_mt, sec_doc, sec_n, is_sec_filer == 0, "Local SEC; moves to Raj EDGAR"),
                "quartr": (quartr_pulled, quartr_doc, tr_n, False, "Quartr calls/confs/decks"),
                "ir_presentations": (ir_mt, ir_doc, ir_n, False, "IR decks & investor days"),
                "hfbestideas": (hfb_mt, hfb_mt, len(hfb_files), False, "hfbestideas MCP (active HF holders/letters)"),
                "sellside": (ss_mt, ss_doc, ss_n, False, "Manual AlphaSense sell-side packs"),
                "daloopa": (dal_mt, dal_mt, len(dal_files), False, "Daloopa structured KPIs/models"),
            }
        else:
            # Fast stat-only scan for T2 (2,850+ names) so full universe syncs in seconds
            snap_p = md_dir / f"snapshot_{ticker}.csv" if folder_exists else None
            snap_mt = (
                datetime.fromtimestamp(snap_p.stat().st_mtime).strftime("%Y-%m-%d")
                if (snap_p and snap_p.is_file())
                else ""
            )
            source_obs = {
                "bbg_consensus": (snap_mt, snap_mt, 1 if snap_mt else 0, False, "T2 rotating lean consensus"),
                "prices": (snap_mt, snap_mt, 1 if snap_mt else 0, False, "Pending Raj Tiingo onboarding"),
                "short_interest": (snap_mt, snap_mt, 1 if snap_mt else 0, False, "Pending Raj FINRA onboarding"),
                "borrow": ("", "", 0, False, "Pending Raj IBorrowDesk onboarding"),
                "bbg_implied_move": ("", "", 0, True, "T0/T1 only"),
                "sec_filings": ("", "", 0, is_sec_filer == 0, "Pending Raj EDGAR onboarding"),
                "quartr": ("", "", 0, False, "T2 event-driven"),
                "ir_presentations": ("", "", 0, False, "T2 event-driven"),
                "hfbestideas": ("", "", 0, True, "On-demand only"),
                "sellside": ("", "", 0, True, "Manual T0/T1 only"),
                "daloopa": ("", "", 0, True, "T0/T1 only"),
            }

        for src, (pulled, data_dt, fcnt, explicit_na, notes) in source_obs.items():
            status, sla = compute_watermark_status(
                src,
                tier,
                pulled,
                data_dt,
                as_of=today,
                is_sec_filer=bool(is_sec_filer),
                explicit_na=explicit_na,
            )
            cur.execute(
                """
                INSERT INTO source_watermarks (
                    ticker, source, last_pulled_at, latest_data_dt, file_count, status, sla_days, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, source) DO UPDATE SET
                    last_pulled_at=CASE
                        WHEN excluded.last_pulled_at != '' AND excluded.last_pulled_at >= source_watermarks.last_pulled_at
                        THEN excluded.last_pulled_at
                        ELSE source_watermarks.last_pulled_at
                    END,
                    latest_data_dt=CASE
                        WHEN excluded.latest_data_dt != '' AND excluded.latest_data_dt >= source_watermarks.latest_data_dt
                        THEN excluded.latest_data_dt
                        ELSE source_watermarks.latest_data_dt
                    END,
                    file_count=MAX(excluded.file_count, source_watermarks.file_count),
                    status=excluded.status,
                    sla_days=excluded.sla_days,
                    notes=excluded.notes
                """,
                (ticker, src, pulled, data_dt, fcnt, status, sla, notes),
            )

        stats["total"] += 1
        if tier == TIER_T0:
            stats["t0"] += 1
        elif tier == TIER_T1:
            stats["t1"] += 1
        else:
            stats["t2"] += 1

    conn.commit()
    return stats


# ---------------------------------------------------------------------------
# Atomic Watermark Updates & Budget-Capped Priority Queue
# ---------------------------------------------------------------------------


def record_pull(
    conn: sqlite3.Connection,
    *,
    ticker: str,
    source: str,
    pulled_at: str | None = None,
    data_dt: str | None = None,
    file_count: int | None = None,
    status_override: str | None = None,
    notes: str = "",
    as_of: date | None = None,
) -> None:
    """Atomically commit a single ticker's pull watermark (safe on mid-batch interruption)."""
    if source not in SOURCE_POLICIES:
        raise ValueError(f"Unknown source {source!r}; valid: {', '.join(ALL_SOURCES)}")
    t = ticker.upper()
    today = as_of or date.today()
    pulled_val = pulled_at or today.isoformat()
    data_val = data_dt or pulled_val

    row = conn.execute("SELECT tier, is_sec_filer FROM securities WHERE ticker = ?", (t,)).fetchone()
    if row is None:
        raise KeyError(f"Ticker {t!r} not found in securities registry")
    tier = row["tier"]
    is_sec = bool(row["is_sec_filer"])

    if status_override:
        status = status_override
        sla = _sla_for_tier(source, tier)
    else:
        status, sla = compute_watermark_status(
            source, tier, pulled_val, data_val, as_of=today, is_sec_filer=is_sec
        )

    existing = conn.execute(
        "SELECT file_count FROM source_watermarks WHERE ticker = ? AND source = ?", (t, source)
    ).fetchone()
    fc = file_count if file_count is not None else (existing["file_count"] if existing else 0)

    conn.execute(
        """
        INSERT INTO source_watermarks (
            ticker, source, last_pulled_at, latest_data_dt, file_count, status, sla_days, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticker, source) DO UPDATE SET
            last_pulled_at=excluded.last_pulled_at,
            latest_data_dt=CASE WHEN excluded.latest_data_dt != '' THEN excluded.latest_data_dt ELSE source_watermarks.latest_data_dt END,
            file_count=excluded.file_count,
            status=excluded.status,
            sla_days=excluded.sla_days,
            notes=CASE WHEN excluded.notes != '' THEN excluded.notes ELSE source_watermarks.notes END
        """,
        (t, source, pulled_val, data_val, fc, status, sla, notes),
    )
    conn.commit()


def next_batch(
    conn: sqlite3.Connection,
    *,
    source: str,
    limit: int | None = None,
    tiers: Sequence[str] | None = None,
    as_of: date | None = None,
    include_fresh: bool = False,
) -> list[dict[str, str]]:
    """Return the highest-priority budget-capped batch of tickers due for `source`.

    Ordering:
      1. Tier priority (T0_ACTIVE -> T1_CORE -> T2_UNIVERSE)
      2. Upcoming earnings proximity (imminent earnings first)
      3. Staleness (never-pulled first, then oldest last_pulled_at)
      4. Alphabetical ticker tie-breaker
    """
    if source not in SOURCE_POLICIES:
        raise ValueError(f"Unknown source {source!r}")
    today = as_of or date.today()
    pol = SOURCE_POLICIES[source]
    cap = limit if limit is not None else pol.default_daily_budget
    allowed_tiers = set(tiers) if tiers else {TIER_T0, TIER_T1, TIER_T2}

    rows = conn.execute(
        """
        SELECT s.ticker, s.tier, s.bbg_security, s.quartr_company_id, s.cik,
               s.next_earnings_date, s.is_sec_filer,
               w.last_pulled_at, w.latest_data_dt, w.status
        FROM securities s
        LEFT JOIN source_watermarks w ON s.ticker = w.ticker AND w.source = ?
        """,
        (source,),
    ).fetchall()

    candidates: list[tuple[tuple, dict[str, str]]] = []
    for r in rows:
        tier = r["tier"]
        if tier not in allowed_tiers:
            continue
        if r["status"] == "na":
            continue
        if source == "sec_filings" and not r["is_sec_filer"]:
            continue

        pulled = r["last_pulled_at"] or ""
        data_dt = r["latest_data_dt"] or ""
        status, sla = compute_watermark_status(
            source, tier, pulled, data_dt, as_of=today, is_sec_filer=bool(r["is_sec_filer"])
        )
        if status == "na":
            continue
        if not include_fresh and status == "ok":
            continue

        earn_dt = _parse_iso_date(r["next_earnings_date"])
        # Imminent earnings (within [-3, +14] days) get priority boost 0, else 1
        imminent = 0 if (earn_dt is not None and -3 <= (earn_dt - today).days <= 14) else 1
        days_to_earn = abs((earn_dt - today).days) if earn_dt is not None else 9999
        pulled_sort = pulled if pulled else "0000-00-00"

        sort_key = (TIER_PRIORITY.get(tier, 9), imminent, days_to_earn, pulled_sort, r["ticker"])
        candidates.append(
            (
                sort_key,
                {
                    "ticker": r["ticker"],
                    "tier": tier,
                    "status": status,
                    "last_pulled_at": pulled,
                    "latest_data_dt": data_dt,
                    "bbg_security": r["bbg_security"],
                    "quartr_company_id": r["quartr_company_id"],
                    "cik": r["cik"],
                    "next_earnings_date": r["next_earnings_date"],
                },
            )
        )

    candidates.sort(key=lambda item: item[0])
    return [item[1] for item in candidates[:cap]]


# ---------------------------------------------------------------------------
# Earnings-Triggered Manual Pull Reminder Engine (AlphaSense + Pre-Print Checks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reminder:
    priority: str  # P0_CRITICAL | P1_HIGH | P2_INFO
    kind: str
    ticker: str
    tier: str
    trigger_date: str
    days_delta: int
    action: str
    reason: str


def generate_reminders(
    conn: sqlite3.Connection,
    *,
    as_of: date | None = None,
    pre_days: int = 7,
    post_days: int = 5,
    tiers: Sequence[str] = (TIER_T0, TIER_T1),
) -> list[Reminder]:
    """Generate actionable reminders for manual pulls (AlphaSense) & pre-print hygiene."""
    today = as_of or date.today()
    allowed = set(tiers)

    sec_rows = conn.execute(
        """
        SELECT ticker, company, tier, has_model_dir, next_earnings_date,
               earnings_date_status, next_event_date, next_event_desc
        FROM securities
        """
    ).fetchall()

    wm_rows = conn.execute(
        "SELECT ticker, source, last_pulled_at, latest_data_dt, file_count, status FROM source_watermarks"
    ).fetchall()
    wm_map: dict[tuple[str, str], sqlite3.Row] = {(w["ticker"], w["source"]): w for w in wm_rows}

    reminders: list[Reminder] = []

    for s in sec_rows:
        t = s["ticker"]
        tier = s["tier"]
        if tier not in allowed:
            continue

        earn_dt = _parse_iso_date(s["next_earnings_date"])
        ss = wm_map.get((t, "sellside"))
        ss_pulled = _parse_iso_date(ss["last_pulled_at"] if ss else "")
        qt = wm_map.get((t, "quartr"))
        qt_pulled = _parse_iso_date(qt["last_pulled_at"] if qt else "")
        hfb = wm_map.get((t, "hfbestideas"))
        hfb_pulled = _parse_iso_date(hfb["last_pulled_at"] if hfb else "")

        if earn_dt is not None:
            delta = (earn_dt - today).days

            # 1. PRE-EARNINGS MANUAL ALPHASENSE REMINDER (T-7 to T-0)
            if 0 <= delta <= pre_days:
                if ss_pulled is None or (today - ss_pulled).days > 7:
                    prio = "P0_CRITICAL" if delta <= 3 else "P1_HIGH"
                    reminders.append(
                        Reminder(
                            priority=prio,
                            kind="ALPHASENSE_PRE_PRINT",
                            ticker=t,
                            tier=tier,
                            trigger_date=earn_dt.isoformat(),
                            days_delta=delta,
                            action=f"Manually pull AlphaSense pre-earnings sell-side previews & broker models for {t}",
                            reason=f"Prints in {delta}d ({earn_dt.isoformat()}, {s['earnings_date_status'] or 'scheduled'}); last sell-side pull: {ss_pulled.isoformat() if ss_pulled else 'NEVER'}",
                        )
                    )

                # Pre-print Quartr freshness check
                if qt_pulled is None or (today - qt_pulled).days > 3:
                    reminders.append(
                        Reminder(
                            priority="P1_HIGH",
                            kind="QUARTR_PRE_PRINT",
                            ticker=t,
                            tier=tier,
                            trigger_date=earn_dt.isoformat(),
                            days_delta=delta,
                            action=f"Run Quartr sweep for {t} (recent conferences, IR decks, transcripts)",
                            reason=f"Prints in {delta}d ({earn_dt.isoformat()}); last Quartr check: {qt_pulled.isoformat() if qt_pulled else 'NEVER'}",
                        )
                    )

                # Pre-print hfbestideas check
                if hfb_pulled is None or (today - hfb_pulled).days > 45:
                    reminders.append(
                        Reminder(
                            priority="P2_INFO",
                            kind="HFBESTIDEAS_PRE_PRINT",
                            ticker=t,
                            tier=tier,
                            trigger_date=earn_dt.isoformat(),
                            days_delta=delta,
                            action=f"Query hfbestideas MCP for {t} active HF holders & recent letters",
                            reason=f"Prints in {delta}d ({earn_dt.isoformat()}); last hfbestideas pull: {hfb_pulled.isoformat() if hfb_pulled else 'NEVER'}",
                        )
                    )

            # 2. POST-EARNINGS MANUAL ALPHASENSE + QUARTR REMINDER (T+1 to T+5)
            if -post_days <= delta < 0:
                if ss_pulled is None or ss_pulled < earn_dt:
                    reminders.append(
                        Reminder(
                            priority="P0_CRITICAL",
                            kind="ALPHASENSE_POST_PRINT",
                            ticker=t,
                            tier=tier,
                            trigger_date=earn_dt.isoformat(),
                            days_delta=delta,
                            action=f"Manually pull AlphaSense post-earnings sell-side reaction notes & updated models for {t}",
                            reason=f"Printed {abs(delta)}d ago ({earn_dt.isoformat()}); last sell-side pull ({ss_pulled.isoformat() if ss_pulled else 'NEVER'}) predates print",
                        )
                    )
                if qt_pulled is None or qt_pulled < earn_dt:
                    reminders.append(
                        Reminder(
                            priority="P0_CRITICAL",
                            kind="QUARTR_POST_PRINT",
                            ticker=t,
                            tier=tier,
                            trigger_date=earn_dt.isoformat(),
                            days_delta=delta,
                            action=f"Pull & file {t} post-earnings Quartr transcript, earnings deck & 10-Q/8-K",
                            reason=f"Printed {abs(delta)}d ago ({earn_dt.isoformat()}); last Quartr pull ({qt_pulled.isoformat() if qt_pulled else 'NEVER'}) predates print",
                        )
                    )

            # 3. Missing models/ folder ahead of print (within 14 days)
            if 0 <= delta <= 14 and not s["has_model_dir"]:
                reminders.append(
                    Reminder(
                        priority="P1_HIGH",
                        kind="MODEL_MISSING",
                        ticker=t,
                        tier=tier,
                        trigger_date=earn_dt.isoformat(),
                        days_delta=delta,
                        action=f"Create/sync financial model for {t} (Daloopa or analyst workbook)",
                        reason=f"Prints in {delta}d ({earn_dt.isoformat()}) and no models/ folder exists yet",
                    )
                )

        # 4. Upcoming Investor Day / Conference Event reminder
        ev_dt = _parse_iso_date(s["next_event_date"])
        if ev_dt is not None:
            ev_delta = (ev_dt - today).days
            ev_desc = s["next_event_desc"] or "Company event"
            is_major = any(k in ev_desc.lower() for k in ("investor day", "analyst day", "capital markets"))
            if -2 <= ev_delta <= 4 and (is_major or ev_delta <= 0):
                reminders.append(
                    Reminder(
                        priority="P1_HIGH" if is_major else "P2_INFO",
                        kind="EVENT_FOLLOWUP",
                        ticker=t,
                        tier=tier,
                        trigger_date=ev_dt.isoformat(),
                        days_delta=ev_delta,
                        action=f"Capture Quartr transcript & IR deck for {t}: {ev_desc}",
                        reason=f"Event date {ev_dt.isoformat()} ({'in ' + str(ev_delta) + 'd' if ev_delta >= 0 else str(abs(ev_delta)) + 'd ago'})",
                    )
                )

    prio_rank = {"P0_CRITICAL": 0, "P1_HIGH": 1, "P2_INFO": 2}
    reminders.sort(key=lambda r: (prio_rank.get(r.priority, 9), abs(r.days_delta), r.ticker, r.kind))
    return reminders


def format_reminders_markdown(reminders: Sequence[Reminder], as_of: date) -> str:
    lines = [
        f"# SOLITON Manual Pull & Pre-Print Reminder Digest ({as_of.isoformat()})",
        "",
        f"Total active reminders: **{len(reminders)}**",
        "",
    ]
    if not reminders:
        lines.append("All upcoming prints and events have fresh sell-side, Quartr, and model coverage.")
        return "\n".join(lines) + "\n"

    lines.append("| Priority | Kind | Ticker | Event Date | Delta | Action | Why |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in reminders:
        d_str = f"T-{r.days_delta}" if r.days_delta >= 0 else f"T+{abs(r.days_delta)}"
        lines.append(
            f"| **{r.priority}** | `{r.kind}` | **{r.ticker}** | {r.trigger_date} | {d_str} | {r.action} | {r.reason} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Reporting & Raj Institutional Master Export
# ---------------------------------------------------------------------------


def status_summary(conn: sqlite3.Connection) -> dict[str, dict[str, dict[str, int]]]:
    """Return nested counts: summary[tier][source][status] = count."""
    rows = conn.execute(
        """
        SELECT s.tier, w.source, w.status, COUNT(*) AS cnt
        FROM securities s
        JOIN source_watermarks w ON s.ticker = w.ticker
        GROUP BY s.tier, w.source, w.status
        """
    ).fetchall()
    out: dict[str, dict[str, dict[str, int]]] = {}
    for r in rows:
        out.setdefault(r["tier"], {}).setdefault(r["source"], {})[r["status"]] = int(r["cnt"])
    return out


def export_raj_master(
    conn: sqlite3.Connection,
    out_csv: Path,
    *,
    tiers: Sequence[str] = (TIER_T0, TIER_T1),
) -> int:
    """Export clean security master CSV for Raj's Cloud Run onboarding."""
    placeholders = ",".join("?" for _ in tiers)
    rows = conn.execute(
        f"""
        SELECT ticker, tier, company, cik, figi, bbg_security, quartr_company_id,
               currency, is_sec_filer, region, country, relpath,
               next_earnings_date, earnings_date_status
        FROM securities
        WHERE tier IN ({placeholders})
        ORDER BY CASE tier WHEN 'T0_ACTIVE' THEN 0 WHEN 'T1_CORE' THEN 1 ELSE 2 END, ticker
        """,
        tuple(tiers),
    ).fetchall()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ticker",
        "tier",
        "company",
        "cik",
        "figi",
        "bbg_security",
        "quartr_company_id",
        "currency",
        "is_sec_filer",
        "region",
        "country",
        "relpath",
        "next_earnings_date",
        "earnings_date_status",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})
    return len(rows)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SOLITON 2,900+ Coverage Registry & Reminder Engine")
    parser.add_argument("--db", type=Path, required=True, help="Path to SQLite registry file")
    parser.add_argument("--as-of", type=str, default="", help="Override date YYYY-MM-DD (default today)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync-disk", help="Sync all 2,900+ names from disk into SQLite")
    p_sync.add_argument("--coverage-root", type=Path, required=True)
    p_sync.add_argument("--region-map", type=Path, required=True)
    p_sync.add_argument("--open-list", type=Path, default=None)
    p_sync.add_argument("--mvp-csv", type=Path, default=None)
    p_sync.add_argument("--calendar-md", type=Path, default=None)

    sub.add_parser("status", help="Print coverage freshness summary by tier & source")

    p_batch = sub.add_parser("next-batch", help="Output budget-capped priority pull queue")
    p_batch.add_argument("--source", required=True, choices=ALL_SOURCES)
    p_batch.add_argument("--limit", type=int, default=None)
    p_batch.add_argument("--tiers", type=str, default="T0_ACTIVE,T1_CORE,T2_UNIVERSE")
    p_batch.add_argument("--out-json", type=Path, default=None)

    p_rem = sub.add_parser("reminders", help="Generate earnings-triggered manual pull reminders")
    p_rem.add_argument("--pre-days", type=int, default=7)
    p_rem.add_argument("--post-days", type=int, default=5)
    p_rem.add_argument("--out-md", type=Path, default=None)
    p_rem.add_argument("--out-json", type=Path, default=None)

    p_rec = sub.add_parser("record-pull", help="Atomically record a ticker pull watermark")
    p_rec.add_argument("--ticker", required=True)
    p_rec.add_argument("--source", required=True, choices=ALL_SOURCES)
    p_rec.add_argument("--pulled-at", default="")
    p_rec.add_argument("--data-dt", default="")
    p_rec.add_argument("--status", default="")
    p_rec.add_argument("--notes", default="")

    p_exp = sub.add_parser("export-raj-master", help="Export security master CSV for Raj")
    p_exp.add_argument("--out-csv", type=Path, required=True)
    p_exp.add_argument("--tiers", type=str, default="T0_ACTIVE,T1_CORE")

    args = parser.parse_args(argv)
    as_of = _parse_iso_date(args.as_of) or date.today()
    conn = connect_db(args.db)

    try:
        if args.cmd == "sync-disk":
            mvp: list[str] = []
            if args.mvp_csv and args.mvp_csv.is_file():
                with args.mvp_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                    for r in csv.DictReader(f):
                        t = (r.get("ticker") or r.get("Ticker") or "").strip().upper()
                        if t:
                            mvp.append(t)
            st = sync_from_disk(
                conn,
                coverage_root=args.coverage_root,
                region_map_csv=args.region_map,
                open_list_json=args.open_list,
                mvp_tickers=mvp,
                calendar_md=args.calendar_md,
                as_of=as_of,
            )
            print(json.dumps({"as_of": as_of.isoformat(), "synced": st}, indent=2))
            return 0

        if args.cmd == "status":
            s = status_summary(conn)
            print(json.dumps({"as_of": as_of.isoformat(), "summary": s}, indent=2))
            return 0

        if args.cmd == "next-batch":
            tiers = [x.strip() for x in args.tiers.split(",") if x.strip()]
            batch = next_batch(conn, source=args.source, limit=args.limit, tiers=tiers, as_of=as_of)
            payload = {"as_of": as_of.isoformat(), "source": args.source, "count": len(batch), "batch": batch}
            if args.out_json:
                args.out_json.parent.mkdir(parents=True, exist_ok=True)
                args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(json.dumps(payload, indent=2))
            return 0

        if args.cmd == "reminders":
            rems = generate_reminders(conn, as_of=as_of, pre_days=args.pre_days, post_days=args.post_days)
            md = format_reminders_markdown(rems, as_of=as_of)
            if args.out_md:
                args.out_md.parent.mkdir(parents=True, exist_ok=True)
                args.out_md.write_text(md, encoding="utf-8")
            if args.out_json:
                args.out_json.parent.mkdir(parents=True, exist_ok=True)
                args.out_json.write_text(
                    json.dumps([r.__dict__ for r in rems], indent=2), encoding="utf-8"
                )
            print(md)
            return 0

        if args.cmd == "record-pull":
            record_pull(
                conn,
                ticker=args.ticker,
                source=args.source,
                pulled_at=args.pulled_at or None,
                data_dt=args.data_dt or None,
                status_override=args.status or None,
                notes=args.notes,
                as_of=as_of,
            )
            print(json.dumps({"ok": True, "ticker": args.ticker.upper(), "source": args.source}))
            return 0

        if args.cmd == "export-raj-master":
            tiers = [x.strip() for x in args.tiers.split(",") if x.strip()]
            n = export_raj_master(conn, args.out_csv, tiers=tiers)
            print(json.dumps({"exported": n, "out_csv": str(args.out_csv)}))
            return 0
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
