#!/usr/bin/env python3
r"""SOLITON Unified Strategy + Company Knowledge Graph Builder (Fractal / Plasma-Wiki Compatible).

Runs 100% offline in Python (0 LLM tokens!) and builds two synchronized artifacts inside gitignored `work/`:
  1. Typed SQLite Property Graph: `work/kg/soliton_knowledge_graph.sqlite`
       - Nodes: Company (250+), Theme (14), ValueChainStage (8), PeerGroup (68),
                StrategyLemma (162), WikiPageManifest (1,637), ProofReceipt (16+)
       - Directed Edges: IN_THEME, AT_STAGE, PEER_OF, SUPPLIES_TO, DEMAND_DRIVER_FOR,
                         CREDIT_CYCLE_LINK, VALUE_CHAIN_LINK, DISTRIBUTION_FOR,
                         APPLICABLE_TO_THEME, PROVEN_BY, FALSIFIED_BY
  2. Plasma-Wiki Indexed Markdown Knowledge Base: `work/company_wiki/`
       - Compact deterministic `_index.md` + `themes/*.md` + `companies/*.md` + `lemmas/*.md`
       - Zero raw licensed vendor rows or broker targets exported (clean structural topology only!)

Read-only inputs (never modified):
  - `Soliton Hedge Fund/SOLITON/research/strategy_process_v1/types_of_trade.json`
  - `Soliton Hedge Fund/SOLITON/research/strategy_process_v1/strategy_wiki_latest.zip` (manifest only)
  - `Soliton Hedge Fund/SOLITON/coverage/index.json` (ticker + status metadata only)
"""

from __future__ import annotations

import json
import sqlite3
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "strategies/code"))
sys.path.insert(0, str(ROOT / "knowledge_graph"))

import backtest_lib as bl  # noqa: E402
import company_ontology_schema as cos  # noqa: E402

SOLITON_RO = Path(r"c:\Users\kelvi\OneDrive\Desktop\Soliton Hedge Fund\SOLITON")
TYPES_OF_TRADE = SOLITON_RO / "research/strategy_process_v1/types_of_trade.json"
STRATEGY_WIKI_ZIP = SOLITON_RO / "research/strategy_process_v1/strategy_wiki_latest.zip"
COVERAGE_INDEX = SOLITON_RO / "coverage/index.json"

SURV_NPZ = ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz"
ONT_RES_JSON = ROOT / "work/results/ontology_backtest_results.json"
K100_RES_JSON = ROOT / "work/results/ontology_kalshi_transfer_results.json"

KG_DB = ROOT / "work/kg/soliton_knowledge_graph.sqlite"
KG_SUMMARY = ROOT / "work/kg/soliton_kg_summary.json"
WIKI_DIR = ROOT / "work/company_wiki"


def _init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS nodes;
        DROP TABLE IF EXISTS edges;
        DROP TABLE IF EXISTS proof_receipts;
        DROP TABLE IF EXISTS wiki_manifest;

        CREATE TABLE nodes (
            node_id TEXT PRIMARY KEY,
            node_type TEXT NOT NULL,
            label TEXT NOT NULL,
            meta_json TEXT NOT NULL
        );

        CREATE TABLE edges (
            src TEXT NOT NULL,
            dst TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            weight REAL NOT NULL DEFAULT 1.0,
            rationale TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (src, dst, edge_type)
        );

        CREATE TABLE proof_receipts (
            receipt_id TEXT PRIMARY KEY,
            lemma_id TEXT NOT NULL,
            venue TEXT NOT NULL,
            status TEXT NOT NULL,
            is_sr REAL,
            oos_sr_1x REAL,
            oos_sr_2x REAL,
            oos_corr REAL,
            e31_leakage REAL,
            meta_json TEXT NOT NULL
        );

        CREATE TABLE wiki_manifest (
            path TEXT PRIMARY KEY,
            section TEXT NOT NULL,
            filename TEXT NOT NULL
        );

        CREATE INDEX idx_nodes_type ON nodes(node_type);
        CREATE INDEX idx_edges_src ON edges(src);
        CREATE INDEX idx_edges_dst ON edges(dst);
        CREATE INDEX idx_edges_type ON edges(edge_type);
        """
    )


def _upsert_node(conn: sqlite3.Connection, nid: str, ntype: str, label: str, meta: dict[str, Any]) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO nodes(node_id, node_type, label, meta_json) VALUES (?, ?, ?, ?)",
        (nid, ntype, label, json.dumps(meta, sort_keys=True)),
    )


def _upsert_edge(conn: sqlite3.Connection, src: str, dst: str, etype: str, weight: float = 1.0, rationale: str = "") -> None:
    conn.execute(
        "INSERT OR REPLACE INTO edges(src, dst, edge_type, weight, rationale) VALUES (?, ?, ?, ?, ?)",
        (src, dst, etype, float(weight), rationale),
    )


def build_knowledge_graph() -> dict[str, Any]:
    KG_DB.parent.mkdir(parents=True, exist_ok=True)
    WIKI_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("themes", "companies", "lemmas", "proofs"):
        (WIKI_DIR / sub).mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(KG_DB))
    _init_db(conn)

    # 1. Load company universes (Bloomberg 184 + Kalshi-100 + SOLITON coverage metadata)
    panel = bl.load_panel()
    bbg_tickers = [t.split()[0].upper() for t in panel.tickers]
    bbg_set = set(bbg_tickers)

    npz = np.load(SURV_NPZ, allow_pickle=True)
    k100_set = {str(s).upper() for s, m in zip(npz["symbols"], npz["is_kalshi_perp"]) if int(m) == 1}
    surv_set = {str(s).upper() for s in npz["symbols"]}

    cov_meta: dict[str, dict[str, Any]] = {}
    if COVERAGE_INDEX.exists():
        cidx = json.loads(COVERAGE_INDEX.read_text(encoding="utf-8"))
        for item in cidx.get("companies", []):
            tk = str(item.get("ticker", "")).split()[0].upper()
            if tk:
                cov_meta[tk] = {
                    "display_name": item.get("display_name", tk),
                    "coverage_status": item.get("status", "unknown"),
                }

    t2theme = cos.ticker_to_theme()
    all_companies = sorted(bbg_set | k100_set | set(t2theme.keys()) | set(cov_meta.keys()))

    # 2. Insert Themes & Value-Chain Stages
    for theme, members in cos.THEME_CLUSTERS.items():
        stage = cos.THEME_VALUE_CHAIN_STAGE.get(theme, "L0_Other")
        _upsert_node(conn, f"stage:{stage}", "ValueChainStage", stage, {"stage": stage})
        _upsert_node(conn, f"theme:{theme}", "Theme", theme, {"n_schema_members": len(members), "stage": stage})
        _upsert_edge(conn, f"theme:{theme}", f"stage:{stage}", "AT_STAGE", 1.0, "Theme value-chain position")

    # 3. Insert Company Nodes + IN_THEME edges
    for tk in all_companies:
        theme = t2theme.get(tk, "Unassigned_Other")
        meta = {
            "ticker": tk,
            "in_bbg_5y_panel": tk in bbg_set,
            "in_kalshi_100_perps": tk in k100_set,
            "in_databento_2150": tk in surv_set,
            "in_soliton_coverage": tk in cov_meta,
            "theme": theme,
            "stage": cos.THEME_VALUE_CHAIN_STAGE.get(theme, "L0_Other"),
        }
        if tk in cov_meta:
            meta["display_name"] = cov_meta[tk]["display_name"]
            meta["coverage_status"] = cov_meta[tk]["coverage_status"]
        _upsert_node(conn, f"co:{tk}", "Company", tk, meta)
        if theme != "Unassigned_Other":
            _upsert_edge(conn, f"co:{tk}", f"theme:{theme}", "IN_THEME", 1.0, "Company primary theme cluster")

    # 4. Insert Peer-Group Nodes & PEER_OF Edges from all 68 Bloomberg/SOLITON peer groups
    n_peer_edges = 0
    for pg_name, idxs in panel.peer_groups.items():
        pg_id = f"peer_group:{pg_name}"
        pg_tks = [bbg_tickers[i] for i in idxs if i < len(bbg_tickers)]
        _upsert_node(conn, pg_id, "PeerGroup", pg_name, {"members": pg_tks, "n_members": len(pg_tks)})
        for tk in pg_tks:
            _upsert_edge(conn, f"co:{tk}", pg_id, "IN_PEER_GROUP", 1.0, pg_name)
        for i in range(len(pg_tks)):
            for j in range(len(pg_tks)):
                if i != j:
                    _upsert_edge(conn, f"co:{pg_tks[i]}", f"co:{pg_tks[j]}", "PEER_OF", 1.0, f"Shared peer group: {pg_name}")
                    n_peer_edges += 1

    # 5. Insert Directed Economic Value-Chain Edges (SUPPLIES_TO, DEMAND_DRIVER_FOR, etc.)
    n_vc_edges = 0
    for srcs, dsts, etype, w, rat in cos.VALUE_CHAIN_LINKS:
        for s in srcs:
            for d in dsts:
                if s != d:
                    _upsert_edge(conn, f"co:{s}", f"co:{d}", etype, w, rat)
                    n_vc_edges += 1

    # 6. Ingest all 162 Strategy Lemmas from types_of_trade.json
    lemmas_list: list[dict[str, Any]] = []
    if TYPES_OF_TRADE.exists():
        tot = json.loads(TYPES_OF_TRADE.read_text(encoding="utf-8"))
        lemmas_list = tot.get("lemmas", [])
        tier_a_kw = ("margin", "revision", "earnings", "short", "book", "buyback", "climb", "sell-off", "miss", "collapse", "industry", "trend", "regime", "value", "quality", "multiple", "over-earning", "gap", "deceleration", "chain")
        tier_b_kw = ("spin-off", "merger", "tender", "rights", "activist", "filing", "lock-up", "relisting", "delisting", "index", "insider", "chief executive", "readout", "approval", "deal", "acquirer", "liquidation", "reorganisation")
        for l in lemmas_list:
            lid = str(l.get("id", ""))
            st = str(l.get("strategy", "unknown"))
            title = str(l.get("title", ""))
            txt = (title + " " + str(l.get("incremental", ""))).lower()
            if any(k in txt for k in tier_b_kw):
                tier = "TierB_Needs_SEC_Event_Feed"
            elif any(k in txt for k in tier_a_kw):
                tier = "TierA_Quantifiable_Now"
            else:
                tier = "TierC_Discretionary_Private"
            _upsert_node(conn, f"lemma:{lid}", "StrategyLemma", title, {"id": lid, "strategy": st, "tier": tier, "title": title})
            for th in cos.LEMMA_THEME_MAP.get(lid, []):
                _upsert_edge(conn, f"lemma:{lid}", f"theme:{th}", "APPLICABLE_TO_THEME", 1.0, f"{lid} applicable theme")

    # 7. Index Strategy Wiki Archive Manifest (1,637 files -> 0 tokens, deterministic lookup!)
    n_wiki_files = 0
    if STRATEGY_WIKI_ZIP.exists():
        with zipfile.ZipFile(STRATEGY_WIKI_ZIP) as zf:
            for nm in zf.namelist():
                if nm.endswith("/"):
                    continue
                parts = nm.split("/")
                sec = "/".join(parts[1:3]) if len(parts) >= 3 else parts[0]
                conn.execute(
                    "INSERT OR REPLACE INTO wiki_manifest(path, section, filename) VALUES (?, ?, ?)",
                    (nm, sec, parts[-1]),
                )
                n_wiki_files += 1

    # 8. Ingest Empirical Proof & Falsification Receipts (Closed-Loop Theory -> Lemma -> Proof!)
    n_receipts = 0
    proof_rows: list[dict[str, Any]] = []
    if ONT_RES_JSON.exists():
        ores = json.loads(ONT_RES_JSON.read_text(encoding="utf-8"))
        e31 = float(ores.get("e31_leakage_diff", 0.0))
        for nm, rec in ores.get("lemmas", {}).items():
            lid = nm.split("_")[0]
            oos1 = float(rec["oos_1x"]["sr"])
            oos2 = float(rec["oos_2x"]["sr"])
            is1 = float(rec["is_1x"]["sr"])
            corr = float(rec.get("oos_corr_vs_core4", 0.0))
            status = "PROVEN_OOS" if (oos1 > 0.30 and oos2 > 0.10) else ("WATCH_LOW_CORR" if oos1 > 0.0 else "FALSIFIED_MECHANICAL")
            rid = f"proof:bbg5y:{nm}"
            conn.execute(
                "INSERT OR REPLACE INTO proof_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (rid, lid, "IBKR_BBG5Y_10K", status, is1, oos1, oos2, corr, e31, json.dumps(rec)),
            )
            _upsert_node(conn, rid, "ProofReceipt", f"{nm} [{status}]", {"lemma_id": lid, "status": status, "oos_1x_sr": oos1, "oos_2x_sr": oos2})
            etype = "PROVEN_BY" if status == "PROVEN_OOS" else "FALSIFIED_BY"
            _upsert_edge(conn, f"lemma:{lid}", rid, etype, 1.0, f"IBKR 5y OOS SR={oos1:+.2f} (2x={oos2:+.2f})")
            proof_rows.append({"receipt_id": rid, "lemma_id": lid, "name": nm, "venue": "IBKR_BBG5Y_10K", "status": status, "is_sr": is1, "oos_1x": oos1, "oos_2x": oos2, "corr": corr})
            n_receipts += 1

    if K100_RES_JSON.exists():
        kres = json.loads(K100_RES_JSON.read_text(encoding="utf-8"))
        for nm, rec in kres.get("kalshi100_transfer", {}).items():
            parts = nm.split("_")
            lid = parts[1] if len(parts) > 1 else nm
            oos1 = float(rec["oos_2bp"]["sr"])
            oos2 = float(rec["oos_4bp"]["sr"])
            is1 = float(rec["is_2bp"]["sr"])
            corr = float(rec.get("oos_corr_vs_pillar1", 0.0))
            status = "PROVEN_PCA_TRANSFER" if (is1 > 0.0 and oos1 > 0.50 and oos2 > 0.45) else "FAILED_IS_GATE"
            rid = f"proof:k100:{nm}"
            conn.execute(
                "INSERT OR REPLACE INTO proof_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (rid, lid, "KALSHI100_2BP", status, is1, oos1, oos2, corr, 0.0, json.dumps(rec)),
            )
            _upsert_node(conn, rid, "ProofReceipt", f"{nm} [{status}]", {"lemma_id": lid, "status": status, "oos_2bp_sr": oos1})
            etype = "PROVEN_BY" if "PROVEN" in status else "FALSIFIED_BY"
            _upsert_edge(conn, f"lemma:{lid}", rid, etype, 1.0, f"Kalshi-100 OOS@2bp={oos1:+.2f} (IS={is1:+.2f})")
            proof_rows.append({"receipt_id": rid, "lemma_id": lid, "name": nm, "venue": "KALSHI100_2BP", "status": status, "is_sr": is1, "oos_1x": oos1, "oos_2x": oos2, "corr": corr})
            n_receipts += 1

    conn.commit()

    # 9. Emit Plasma-Wiki Compatible Indexed Markdown Tree (`work/company_wiki/`)
    _write_plasma_wiki(conn, all_companies, proof_rows)

    # Summary stats
    node_counts = dict(conn.execute("SELECT node_type, COUNT(*) FROM nodes GROUP BY node_type").fetchall())
    edge_counts = dict(conn.execute("SELECT edge_type, COUNT(*) FROM edges GROUP BY edge_type").fetchall())
    summary = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "sqlite_path": str(KG_DB),
        "company_wiki_dir": str(WIKI_DIR),
        "node_counts": node_counts,
        "total_nodes": sum(node_counts.values()),
        "edge_counts": edge_counts,
        "total_edges": sum(edge_counts.values()),
        "wiki_manifest_files_indexed": n_wiki_files,
        "proof_receipts_indexed": n_receipts,
        "universes": {
            "total_companies": len(all_companies),
            "bbg_5y_panel": len(bbg_set),
            "kalshi_100_perps": len(k100_set),
            "databento_2150_overlap": sum(1 for tk in all_companies if tk in surv_set),
            "soliton_coverage_index": len(cov_meta),
        },
    }
    KG_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    conn.close()

    print("=== SOLITON STRATEGY + COMPANY KNOWLEDGE GRAPH BUILT (0 LLM TOKENS) ===")
    print(f"  SQLite DB : {KG_DB}")
    print(f"  PlasmaWiki: {WIKI_DIR}")
    print(f"  Nodes     : {summary['total_nodes']} -> {node_counts}")
    print(f"  Edges     : {summary['total_edges']} -> {edge_counts}")
    print(f"  Wiki Zip  : {n_wiki_files} strategy_wiki files indexed | {n_receipts} Proof/Falsification receipts linked")
    return summary


def _write_plasma_wiki(conn: sqlite3.Connection, all_companies: list[str], proof_rows: list[dict[str, Any]]) -> None:
    """Write deterministic Plasma-Wiki markdown pages + `.wiki` index inside gitignored `work/company_wiki/`."""
    # `.wiki` config marker (matching Plasma-Wiki convention)
    (WIKI_DIR / ".wiki").write_text(
        json.dumps({"name": "soliton_company_and_strategy_kg", "version": 1, "format": "plasma-wiki-compatible"}, indent=2),
        encoding="utf-8",
    )

    # `_index.md` compact structural map (<400 tokens for agents!)
    idx_lines = [
        "# SOLITON Company & Strategy Knowledge Graph (Plasma-Wiki Index)",
        "",
        f"- **Companies Indexed:** `{len(all_companies)}` (Kalshi-100 + Bloomberg 5Y + SOLITON Coverage)",
        f"- **Theme Clusters:** `{len(cos.THEME_CLUSTERS)}`",
        f"- **Empirical Proof Receipts:** `{len(proof_rows)}`",
        "",
        "## Theme Directory",
    ]
    for theme, syms in cos.THEME_CLUSTERS.items():
        stage = cos.THEME_VALUE_CHAIN_STAGE.get(theme, "")
        idx_lines.append(f"- [{theme}](themes/{theme}.md) (`{stage}`, `{len(syms)}` names): {', '.join(syms[:10])}{'...' if len(syms) > 10 else ''}")
    idx_lines.append("")
    idx_lines.append("## Empirical Proof & Falsification Ledger")
    idx_lines.append("- See [proofs/ledger.md](proofs/ledger.md)")
    (WIKI_DIR / "_index.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    # Theme pages
    for theme, syms in cos.THEME_CLUSTERS.items():
        stage = cos.THEME_VALUE_CHAIN_STAGE.get(theme, "")
        lines = [f"# Theme: {theme}", "", f"- **Value-Chain Stage:** `{stage}`", f"- **Members ({len(syms)}):** " + ", ".join(f"[{s}](../companies/{s}.md)" for s in sorted(syms)), ""]
        # Applicable lemmas
        lemmas = conn.execute("SELECT src FROM edges WHERE dst=? AND edge_type='APPLICABLE_TO_THEME'", (f"theme:{theme}",)).fetchall()
        if lemmas:
            lines.append("## Mapped Strategy Lemmas")
            for (lsrc,) in lemmas:
                lid = lsrc.replace("lemma:", "")
                lines.append(f"- `{lid}`")
        (WIKI_DIR / "themes" / f"{theme}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Company pages (compact structural ontology cards — zero licensed vendor rows!)
    for tk in all_companies:
        nid = f"co:{tk}"
        row = conn.execute("SELECT meta_json FROM nodes WHERE node_id=?", (nid,)).fetchone()
        meta = json.loads(row[0]) if row else {}
        out_edges = conn.execute("SELECT dst, edge_type, weight, rationale FROM edges WHERE src=? ORDER BY edge_type, dst", (nid,)).fetchall()
        in_edges = conn.execute("SELECT src, edge_type, weight, rationale FROM edges WHERE dst=? ORDER BY edge_type, src", (nid,)).fetchall()
        lines = [
            f"# {tk} — Company Ontology Card",
            "",
            f"- **Theme:** `{meta.get('theme', 'Unassigned_Other')}` | **Stage:** `{meta.get('stage', 'L0_Other')}`",
            f"- **Venues / Panels:** Kalshi-100=`{meta.get('in_kalshi_100_perps')}`, BBG-5Y=`{meta.get('in_bbg_5y_panel')}`, Databento-2150=`{meta.get('in_databento_2150')}`",
            "",
        ]
        vc_out = [e for e in out_edges if e[1] not in ("IN_THEME", "IN_PEER_GROUP", "PEER_OF")]
        vc_in = [e for e in in_edges if e[1] not in ("IN_THEME", "IN_PEER_GROUP", "PEER_OF")]
        peers = sorted({e[0].replace("co:", "") for e in out_edges if e[1] == "PEER_OF"})
        if vc_out:
            lines.append("## Downstream / Outbound Economic Links")
            for dst, et, w, _ in vc_out:
                lines.append(f"- `{et}` -> `{dst.replace('co:', '')}` (w={w:.2f})")
            lines.append("")
        if vc_in:
            lines.append("## Upstream / Inbound Economic Drivers")
            for src, et, w, _ in vc_in:
                lines.append(f"- `{src.replace('co:', '')}` --`{et}`--> `{tk}` (w={w:.2f})")
            lines.append("")
        if peers:
            lines.append(f"## Fundamental Peers ({len(peers)})")
            lines.append(", ".join(peers))
            lines.append("")
        (WIKI_DIR / "companies" / f"{tk}.md").write_text("\n".join(lines), encoding="utf-8")

    # Proof ledger page
    plines = [
        "# SOLITON Empirical Proof & Falsification Ledger",
        "",
        "| Lemma | Strategy / Test | Venue | Status | IS SR | OOS 1x SR | OOS 2x SR | Corr |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for pr in sorted(proof_rows, key=lambda x: x["oos_1x"], reverse=True):
        plines.append(
            f"| `{pr['lemma_id']}` | `{pr['name']}` | `{pr['venue']}` | **{pr['status']}** | {pr['is_sr']:+.2f} | {pr['oos_1x']:+.2f} | {pr['oos_2x']:+.2f} | {pr['corr']:+.2f} |"
        )
    (WIKI_DIR / "proofs" / "ledger.md").write_text("\n".join(plines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_knowledge_graph()
