#!/usr/bin/env python3
"""Deterministic Plasma-Wiki-Style CLI for the SOLITON Strategy + Company Knowledge Graph.

Allows any Fractal / subagent worker to traverse companies, value-chain edges, peer groups,
strategy lemmas, and empirical proof receipts in <1,000 tokens without loading raw wikis!

Commands:
  python knowledge_graph/wiki_cli.py map
  python knowledge_graph/wiki_cli.py search <query>
  python knowledge_graph/wiki_cli.py read <node_id_or_ticker>
  python knowledge_graph/wiki_cli.py neighbors <ticker> [--depth 2]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KG_DB = ROOT / "work/kg/soliton_knowledge_graph.sqlite"
WIKI_DIR = ROOT / "work/company_wiki"


def _conn() -> sqlite3.Connection:
    if not KG_DB.exists():
        raise FileNotFoundError(f"KG database not found at {KG_DB}. Run `python knowledge_graph/soliton_kg_builder.py` first.")
    return sqlite3.connect(str(KG_DB))


def cmd_map() -> None:
    idx = WIKI_DIR / "_index.md"
    if idx.exists():
        print(idx.read_text(encoding="utf-8"))
    else:
        c = _conn()
        print("Nodes:", dict(c.execute("SELECT node_type, COUNT(*) FROM nodes GROUP BY node_type").fetchall()))
        print("Edges:", dict(c.execute("SELECT edge_type, COUNT(*) FROM edges GROUP BY edge_type").fetchall()))


def cmd_search(q: str, limit: int = 20) -> None:
    c = _conn()
    pat = f"%{q}%"
    rows = c.execute(
        "SELECT node_id, node_type, label FROM nodes WHERE node_id LIKE ? OR label LIKE ? OR meta_json LIKE ? ORDER BY node_type, node_id LIMIT ?",
        (pat, pat, pat, limit),
    ).fetchall()
    print(f"Search '{q}' -> {len(rows)} matches:")
    for nid, nt, lbl in rows:
        print(f"  [{nt:14s}] {nid:34s} :: {lbl}")


def cmd_read(target: str) -> None:
    tk = target.upper().replace("CO:", "")
    p = WIKI_DIR / "companies" / f"{tk}.md"
    if p.exists():
        print(p.read_text(encoding="utf-8"))
        return
    c = _conn()
    for cand in (target, f"co:{tk}", f"lemma:{target.upper()}", f"theme:{target}"):
        row = c.execute("SELECT node_id, node_type, label, meta_json FROM nodes WHERE node_id=?", (cand,)).fetchone()
        if row:
            print(f"[{row[1]}] {row[0]} :: {row[2]}")
            print(json.dumps(json.loads(row[3]), indent=2))
            outs = c.execute("SELECT edge_type, dst, weight, rationale FROM edges WHERE src=? LIMIT 25", (row[0],)).fetchall()
            if outs:
                print("Outbound edges:")
                for et, dst, w, rat in outs:
                    print(f"  -{et}({w:.2f})-> {dst}  ({rat})")
            return
    print(f"Node not found: {target}")


def cmd_neighbors(ticker: str, depth: int = 1) -> None:
    c = _conn()
    start = f"co:{ticker.upper().replace('CO:', '')}"
    frontier = {start}
    visited = {start}
    for d in range(1, depth + 1):
        nxt: set[str] = set()
        print(f"--- Hop {d} from {start} ---")
        for u in sorted(frontier):
            for et, v, w in c.execute("SELECT edge_type, dst, weight FROM edges WHERE src=? AND dst LIKE 'co:%'", (u,)).fetchall():
                print(f"  {u} --[{et} {w:.2f}]--> {v}")
                if v not in visited:
                    nxt.add(v)
            for et, v, w in c.execute("SELECT edge_type, src, weight FROM edges WHERE dst=? AND src LIKE 'co:%'", (u,)).fetchall():
                print(f"  {v} --[{et} {w:.2f}]--> {u}")
                if v not in visited:
                    nxt.add(v)
        visited |= nxt
        frontier = nxt


def cmd_radar(top_k: int = 6) -> None:
    """Print today's top LONG & SHORT Kalshi-100 stocks by proven KG1_SupplyChain_LeadLag_20d (P0204/P1015)."""
    import math
    import numpy as np
    import sys

    sys.path.insert(0, str(ROOT / "strategies/code"))
    import kg_company_ontology_signals as kg

    npz = np.load(ROOT / "work/data_clean/survivor_free_equs_finra_v1.npz", allow_pickle=True)
    dates = [str(x) for x in npz["dates"]]
    k_mask = npz["is_kalshi_perp"].astype(bool)
    syms = [str(s) for s in npz["symbols"][k_mask]]
    close = npz["close"][:, k_mask]
    ret = npz["ret"][:, k_mask]
    T, N = ret.shape
    vol60 = np.full((T, N), np.nan)
    for t in range(60, T):
        w = ret[t - 60 : t]
        with np.errstate(all="ignore"):
            vol60[t] = np.where(np.sum(np.isfinite(w), axis=0) >= 40, np.nanstd(w, axis=0, ddof=1) * math.sqrt(252.0), np.nan)
    mats = kg.load_kg_matrices(syms)
    r20 = kg._ret_lb(close, 20)
    ra20 = np.where(np.isfinite(r20) & np.isfinite(vol60) & (vol60 > 0.05), r20 / vol60, np.nan)
    vc_r20 = kg._graph_propagate(mats["A_vc"], ra20)
    sc = kg._cs_z(vc_r20 - 0.50 * ra20)[-1]
    # E2.2 corporate-action sanity guard: exclude extreme >65% 20d price jumps/drops from live radar
    ok = np.where(np.isfinite(sc) & np.isfinite(r20[-1]) & (np.abs(r20[-1]) < 0.65))[0]
    order = ok[np.argsort(sc[ok])]

    c = _conn()
    print(f"=== LIVE KG1 SUPPLY-CHAIN READ-THROUGH RADAR (as of {dates[-1]} | P0204/P1015 | corr=-0.19 vs Pillar 1) ===")
    print("  TOP LONG (Upstream/Demand Drivers Surging, Stock Lagging):")
    for idx in reversed(order[-top_k:]):
        tk = syms[idx]
        drivers = [r[0].replace("co:", "") for r in c.execute("SELECT src FROM edges WHERE dst=? AND edge_type IN ('SUPPLIES_TO','DEMAND_DRIVER_FOR','CREDIT_CYCLE_LINK','VALUE_CHAIN_LINK','DISTRIBUTION_FOR') LIMIT 5", (f"co:{tk}",)).fetchall()]
        print(f"    LONG  {tk:5s} | z={sc[idx]:+5.2f} | own_r20={r20[-1, idx]*100:+5.1f}% | vc_drivers={','.join(drivers) or 'peer_reverse'}")
    print("  TOP SHORT (Upstream/Demand Drivers Rolling Over, Stock Extended):")
    for idx in order[:top_k]:
        tk = syms[idx]
        drivers = [r[0].replace("co:", "") for r in c.execute("SELECT src FROM edges WHERE dst=? AND edge_type IN ('SUPPLIES_TO','DEMAND_DRIVER_FOR','CREDIT_CYCLE_LINK','VALUE_CHAIN_LINK','DISTRIBUTION_FOR') LIMIT 5", (f"co:{tk}",)).fetchall()]
        print(f"    SHORT {tk:5s} | z={sc[idx]:+5.2f} | own_r20={r20[-1, idx]*100:+5.1f}% | vc_drivers={','.join(drivers) or 'peer_reverse'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SOLITON Knowledge Graph & Plasma-Wiki CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("map")
    ps = sub.add_parser("search")
    ps.add_argument("query")
    ps.add_argument("--limit", type=int, default=20)
    pr = sub.add_parser("read")
    pr.add_argument("target")
    pn = sub.add_parser("neighbors")
    pn.add_argument("ticker")
    pn.add_argument("--depth", type=int, default=1)
    prad = sub.add_parser("radar")
    prad.add_argument("--top-k", type=int, default=6)
    args = ap.parse_args()
    if args.cmd == "map":
        cmd_map()
    elif args.cmd == "search":
        cmd_search(args.query, args.limit)
    elif args.cmd == "read":
        cmd_read(args.target)
    elif args.cmd == "neighbors":
        cmd_neighbors(args.ticker, args.depth)
    elif args.cmd == "radar":
        cmd_radar(args.top_k)


if __name__ == "__main__":
    main()
