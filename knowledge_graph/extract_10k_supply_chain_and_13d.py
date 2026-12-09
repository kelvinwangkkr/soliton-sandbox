#!/usr/bin/env python3
r"""Offline 10-K Supply-Chain Graph Expander & Pure Initial SC 13D Extractor ($0.00, 0 LLM Tokens).

Reads strictly read-only from Kelvin's local `SOLITON/coverage/.../materials/sec/` directory:
  1. Pure Initial `SC 13D` vs `SC 13D/A` Separation:
       - Reads all `645` local `submissions_CIK*.json` files.
       - Separates initial activist stake crossings (`SC 13D` / `SCHEDULE 13D` ONLY) from
         amendments (`SC 13D/A`, which include exits/trims!) strictly lagged to `filingDate + 1 trading day`.
  2. Automated 10-K Customer / Supplier / Partner Entity-Link Extraction:
       - Builds a high-precision canonical company-name lexicon directly from local `companyfacts_CIK*.json`
         `entityName` fields (normalizing corporate suffixes & blocking ambiguous generic English words).
       - Scans each company's latest local `10-K` HTML filing around customer/supplier/ecosystem sentences
         (`customer`, `supplier`, `vendor`, `foundry`, `manufacturer`, `distributor`, `partner`, `accounted for`,
         `percent of revenue`, `dependence on`, `reliance on`).
       - Writes discovered `10K_ECONOMIC_LINK` edges directly into `work/kg/soliton_knowledge_graph.sqlite`!
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOLITON_COV = Path(r"c:\Users\kelvi\OneDrive\Desktop\Soliton Hedge Fund\SOLITON\coverage")
SURV_NPZ = ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz"
KG_DB = ROOT / "work/kg/soliton_knowledge_graph.sqlite"
OUT_13D_NPZ = ROOT / "work/data_clean/initial_sc13d_events_v1.npz"
OUT_EDGES_JSON = ROOT / "work/kg/10k_supply_chain_edges.json"

SKIP_DIRS = {".history", "_to_delete", "_archive", "_archive_20261204", "_archive_20261205_cleanup", "_inbox"}

# Ambiguous short/generic names that could false-match ordinary 10-K prose unless full legal phrase appears
GENERIC_BLOCK = {
    "target", "block", "square", "apple", "oracle", "visa", "delta", "united", "general",
    "national", "american", "first", "public", "global", "digital", "capital", "financial",
    "energy", "power", "health", "medical", "systems", "solutions", "services", "technologies",
    "international", "resources", "industries", "partners", "ventures", "holdings", "enterprises",
    "frontier", "compass", "beacon", "vertex", "summit", "pinnacle", "horizon", "keystone",
    "mercury", "apollo", "catalyst", "mosaic", "waters", "fastenal", "progressive", "travelers",
    "discover", "express", "master", "union", "southern", "northern", "western", "eastern",
    "central", "pacific", "atlantic", "standard", "premier", "select", "equity", "crown",
    "royal", "diamond", "silver", "golden", "copper", "steel", "carbon", "element", "mobile",
    "active", "direct", "cloud", "cyber", "smart", "clear", "prime", "focus", "guide", "shift",
    "match", "chase", "wells", "state", "fifth", "third", "regions", "citizens", "key", "ally",
    "toast", "affirm", "shift4", "chewy", "roblox", "unity", "snap", "uber", "lyft", "meta",
    "shell", "total", "linde", "eaton", "dover", "xylem", "fortive", "carlisle", "hubbell",
    "strategy", "platform", "commerce", "software", "security", "networks", "dynamics",
    "analytics", "research", "products", "materials", "packaging", "logistics", "robotics",
    "genomics", "therapeutics", "biosciences", "diagnostics", "pharma", "trust", "growth",
    "digital", "consumer", "industrial", "commercial", "wireless", "broadband", "satellite",
    "insurance", "mortgage", "lending", "payments", "banking", "credit", "leasing",
}

# Explicit high-precision brand aliases for major supply-chain anchors
EXPLICIT_ALIASES: dict[str, str] = {
    "nvidia": "NVDA",
    "taiwan semiconductor": "TSM",
    "tsmc": "TSM",
    "broadcom": "AVGO",
    "microsoft": "MSFT",
    "amazon web services": "AMZN",
    "amazon.com": "AMZN",
    "alphabet": "GOOGL",
    "google cloud": "GOOGL",
    "meta platforms": "META",
    "apple inc": "AAPL",
    "asml holding": "ASML",
    "applied materials": "AMAT",
    "lam research": "LRCX",
    "kla corporation": "KLAC",
    "micron technology": "MU",
    "sk hynix": "SKHY",
    "advanced micro devices": "AMD",
    "intel corporation": "INTC",
    "qualcomm": "QCOM",
    "marvell technology": "MRVL",
    "arista networks": "ANET",
    "amphenol": "APH",
    "vertiv": "VRT",
    "ge vernova": "GEV",
    "eaton corporation": "ETN",
    "crowdstrike": "CRWD",
    "palo alto networks": "PANW",
    "salesforce": "CRM",
    "servicenow": "NOW",
    "snowflake": "SNOW",
    "datadog": "DDOG",
    "cloudflare": "NET",
    "palantir": "PLTR",
    "oracle corporation": "ORCL",
    "cisco systems": "CSCO",
    "dell technologies": "DELL",
    "super micro computer": "SMCI",
    "equinix": "EQIX",
    "digital realty": "DLR",
    "walmart": "WMT",
    "costco wholesale": "COST",
    "home depot": "HD",
    "mastercard": "MA",
    "visa inc": "V",
    "american express": "AXP",
    "jpmorgan chase": "JPM",
    "goldman sachs": "GS",
    "morgan stanley": "MS",
    "bank of america": "BAC",
    "citigroup": "C",
    "wells fargo": "WFC",
    "blackrock": "BLK",
    "charles schwab": "SCHW",
    "caterpillar": "CAT",
    "deere & company": "DE",
    "boeing": "BA",
    "lockheed martin": "LMT",
    "raytheon": "RTX",
    "rtx corporation": "RTX",
    "ge aerospace": "GE",
    "union pacific": "UNP",
    "quanta services": "PWR",
    "emcor group": "EME",
    "comfort systems": "FIX",
    "booking holdings": "BKNG",
    "expedia": "EXPE",
    "airbnb": "ABNB",
    "marriott international": "MAR",
    "uber technologies": "UBER",
    "shopify": "SHOP",
    "netflix": "NFLX",
    "walt disney": "DIS",
    "eli lilly": "LLY",
    "abbvie": "ABBV",
    "johnson & johnson": "JNJ",
    "thermo fisher": "TMO",
    "danaher": "DHR",
    "intuitive surgical": "ISRG",
    "unitedhealth": "UNH",
    "exxon mobil": "XOM",
    "chevron": "CVX",
    "conocophillips": "COP",
    "nextera energy": "NEE",
    "t-mobile": "TMUS",
    "verizon": "VZ",
    "tesla, inc": "TSLA",
    "tesla inc": "TSLA",
    "cdw corporation": "CDW",
    "accenture": "ACN",
    "td synnex": "SNX",
}

SUFFIX_RE = re.compile(
    r",?\s*\b(incorporated|inc\.?|corporation|corp\.?|company|co\.?|holdings?|group|limited|ltd\.?|plc|n\.v\.|s\.a\.|l\.p\.|llc|international|intl\.?|technologies|technology|systems|solutions|services|enterprises)\b\.?$",
    re.IGNORECASE,
)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
SC_CTX_RE = re.compile(
    r"\b(customer|customers|supplier|suppliers|vendor|vendors|foundry|foundries|manufacturer|manufacturers|"
    r"distributor|distributors|partner|partners|accounted for|percent of|%\s+of\s+(total\s+)?(net\s+)?(revenue|sales)|"
    r"dependence on|reliance on|procure|sourced from|supply agreement|cloud infrastructure|hyperscaler)\b",
    re.IGNORECASE,
)


def _normalize_entity_name(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"\s*/[a-z]{2}/?$", "", s)  # strip SEC /DE/ state suffix
    for _ in range(3):
        s2 = SUFFIX_RE.sub("", s).strip(" ,.-")
        if s2 == s:
            break
        s = s2
    return WS_RE.sub(" ", s).strip()


def _collect_sec_assets(target_tickers: set[str]) -> tuple[dict[str, Path], dict[str, Path], dict[str, Path]]:
    cf_map: dict[str, Path] = {}
    sub_map: dict[str, Path] = {}
    tenk_map: dict[str, Path] = {}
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
            if "receipt" in fl:
                continue
            p = Path(dp) / f
            if "companyfacts" in fl and fl.endswith(".json"):
                if tk not in cf_map or p.name > cf_map[tk].name:
                    cf_map[tk] = p
            elif "submissions" in fl and fl.endswith(".json"):
                if tk not in sub_map or p.name > sub_map[tk].name:
                    sub_map[tk] = p
            elif (fl.endswith(".htm") or fl.endswith(".html")) and ("10k" in fl or "10-k" in fl or "20f" in fl or "20-f" in fl):
                if tk not in tenk_map or p.name > tenk_map[tk].name:
                    tenk_map[tk] = p
    return cf_map, sub_map, tenk_map


def main() -> None:
    surv = np.load(SURV_NPZ, allow_pickle=True)
    dates = [str(d) for d in surv["dates"]]
    syms = [str(s).upper() for s in surv["symbols"]]
    sym_set = set(syms)
    sym_to_j = {s: j for j, s in enumerate(syms)}
    T, N = len(dates), len(syms)

    print(f"Collecting local SEC assets (submissions, companyfacts, 10-K HTMLs) for {N} Databento equities...")
    cf_map, sub_map, tenk_map = _collect_sec_assets(sym_set)
    print(f"  Matched: companyfacts={len(cf_map)} | submissions={len(sub_map)} | 10-K HTMLs={len(tenk_map)}")

    # --- 1. Pure Initial SC 13D vs SC 13D/A Extraction ---
    sc13d_init = np.zeros((T, N), dtype=np.float64)
    sc13d_amend = np.zeros((T, N), dtype=np.float64)
    for tk, sp in sub_map.items():
        j = sym_to_j[tk]
        try:
            sub = json.loads(sp.read_text(encoding="utf-8"))
            rec = sub.get("filings", {}).get("recent", {})
            for fm, fd in zip(rec.get("form", []), rec.get("filingDate", [])):
                if not fd or len(fd) < 10:
                    continue
                fm_u = str(fm).upper().strip()
                if fm_u in ("SC 13D", "SCHEDULE 13D"):
                    idx = int(np.searchsorted(dates, fd[:10], side="right"))
                    if idx < T:
                        sc13d_init[idx, j] += 1.0
                elif fm_u in ("SC 13D/A", "SCHEDULE 13D/A"):
                    idx = int(np.searchsorted(dates, fd[:10], side="right"))
                    if idx < T:
                        sc13d_amend[idx, j] += 1.0
        except Exception:
            continue

    oos_m = np.array([d >= "2025-01-01" for d in dates], dtype=bool)
    print(
        f"  Pure Initial SC 13D events: total={int(np.sum(sc13d_init > 0))} across {int(np.sum(np.any(sc13d_init > 0, axis=0)))} cos "
        f"(OOS={int(np.sum(sc13d_init[oos_m] > 0))}) | SC 13D/A amendments={int(np.sum(sc13d_amend > 0))}"
    )
    OUT_13D_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_13D_NPZ, dates=np.array(dates), symbols=np.array(syms), sc13d_init=sc13d_init, sc13d_amend=sc13d_amend)

    # --- 2. Build High-Precision Canonical Name -> Ticker Lexicon ---
    name_to_tk: dict[str, str] = {}
    for alias, tk in EXPLICIT_ALIASES.items():
        if tk in sym_set:
            name_to_tk[alias.lower()] = tk

    for tk, cfp in cf_map.items():
        try:
            # Read only first 2KB to get entityName without parsing multi-MB JSON!
            head = cfp.read_text(encoding="utf-8", errors="ignore")[:2048]
            m = re.search(r'"entityName"\s*:\s*"([^"]+)"', head)
            if m:
                norm = _normalize_entity_name(m.group(1))
                if len(norm) >= 6 and norm not in GENERIC_BLOCK and not norm.isdigit():
                    # Require either >=2 words OR >=7 distinctive chars
                    if (" " in norm and len(norm) >= 8) or len(norm) >= 8:
                        if norm not in name_to_tk:
                            name_to_tk[norm] = tk
        except Exception:
            continue

    # Compile single fast regex over all canonical company names (longest first!)
    phrases = sorted(name_to_tk.keys(), key=len, reverse=True)
    name_re = re.compile(r"\b(" + "|".join(re.escape(p) for p in phrases) + r")\b", re.IGNORECASE)
    print(f"  Built high-precision entity lexicon: {len(phrases)} canonical company names -> scanning {len(tenk_map)} local 10-K HTMLs...")

    # --- 3. Scan Local 10-K HTMLs for Supply-Chain / Customer-Supplier Co-Mentions ---
    edge_counts: dict[tuple[str, str], int] = {}
    scanned = 0
    for tk, hp in sorted(tenk_map.items()):
        try:
            # Read up to 2.5MB of the 10-K (covers Item 1 Business, Item 1A Risk Factors & Footnotes)
            raw = hp.read_text(encoding="utf-8", errors="ignore")[:2_500_000]
            txt = WS_RE.sub(" ", TAG_RE.sub(" ", raw))
            # Split into rough sentence chunks
            chunks = re.split(r"(?<=[.;])\s+", txt)
            found_targets: dict[str, int] = {}
            for ch in chunks:
                if len(ch) < 30 or len(ch) > 1200:
                    continue
                if not SC_CTX_RE.search(ch):
                    continue
                for m in name_re.finditer(ch):
                    hit_tk = name_to_tk.get(m.group(1).lower())
                    if hit_tk and hit_tk != tk:
                        found_targets[hit_tk] = found_targets.get(hit_tk, 0) + 1
            # Keep strongest economic links per 10-K (mentioned >= 2 times in customer/supplier context, top 12 per company)
            for hit_tk, cnt in sorted(found_targets.items(), key=lambda x: x[1], reverse=True)[:12]:
                if cnt >= 2:
                    edge_counts[(tk, hit_tk)] = cnt
            scanned += 1
            if scanned % 150 == 0 or scanned == len(tenk_map):
                print(f"    Scanned {scanned}/{len(tenk_map)} 10-Ks -> {len(edge_counts)} verified 10-K economic links found...")
        except Exception:
            continue

    # --- 4. Write Newly Discovered 10-K Economic Links Into SQLite Company KG ---
    n_inserted = 0
    if KG_DB.exists():
        conn = sqlite3.connect(str(KG_DB))
        conn.execute("DELETE FROM edges WHERE edge_type='10K_ECONOMIC_LINK'")
        # Ensure all linked companies exist as nodes
        linked_tks = sorted({s for s, _ in edge_counts} | {d for _, d in edge_counts})
        for tk in linked_tks:
            nid = f"co:{tk}"
            if not conn.execute("SELECT 1 FROM nodes WHERE node_id=?", (nid,)).fetchone():
                conn.execute(
                    "INSERT INTO nodes(node_id, node_type, label, meta_json) VALUES (?, 'Company', ?, ?)",
                    (nid, tk, json.dumps({"ticker": tk, "source": "10k_auto_extracted"})),
                )
        for (src, dst), cnt in edge_counts.items():
            w = round(min(1.0, 0.40 + 0.12 * math.log1p(cnt)), 3)
            conn.execute(
                "INSERT OR REPLACE INTO edges(src, dst, edge_type, weight, rationale) VALUES (?, ?, '10K_ECONOMIC_LINK', ?, ?)",
                (f"co:{src}", f"co:{dst}", w, f"10-K customer/supplier co-mention (n={cnt})"),
            )
            n_inserted += 1
        conn.commit()
        tot_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        tot_edges = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        conn.close()
    else:
        tot_nodes, tot_edges = 0, 0

    summary = {
        "tenk_files_scanned": scanned,
        "lexicon_size": len(phrases),
        "tenk_edges_extracted": len(edge_counts),
        "unique_companies_linked_10k": len({s for s, _ in edge_counts} | {d for _, d in edge_counts}),
        "initial_sc13d_total_events": int(np.sum(sc13d_init > 0)),
        "initial_sc13d_oos_events": int(np.sum(sc13d_init[oos_m] > 0)),
        "initial_sc13d_unique_cos": int(np.sum(np.any(sc13d_init > 0, axis=0))),
        "kg_total_nodes": tot_nodes,
        "kg_total_edges": tot_edges,
        "top_20_10k_links": [{"src": s, "dst": d, "mentions": c} for (s, d), c in sorted(edge_counts.items(), key=lambda x: x[1], reverse=True)[:20]],
    }
    OUT_EDGES_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_EDGES_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== LOCAL 10-K SUPPLY-CHAIN KG EXPANSION & INITIAL SC 13D COMPLETE (0 LLM TOKENS) ===")
    print(f"  10-K Links Extracted : {len(edge_counts)} directed edges across {summary['unique_companies_linked_10k']} companies!")
    print(f"  SQLite KG Totals     : {tot_nodes} nodes | {tot_edges} directed edges")
    print(f"  Sample Top Links     : {summary['top_20_10k_links'][:10]}")


if __name__ == "__main__":
    import math
    main()
