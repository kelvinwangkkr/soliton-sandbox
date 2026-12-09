#!/usr/bin/env python3
"""Live Grok (xAI) X/Twitter Thematic & Catalyst Scanner for Pillar 3 on Kalshi Perpetuals.

Reads XAI_API_KEY strictly from gitignored work/.env (never prints or logs keys).
1. Queries xAI /v1/models to pick the best available Grok model (prefers grok-4-fast / grok-4 / grok-3).
2. Uses xAI Live Search (X + Web news) to scan real-time X/FinTwit narrative momentum,
   conference buzz (RSA, GTC, AWS re:Invent, FOMC/CPI), earnings/FDA catalysts, and maps
   high-conviction beta-neutral LONG vs SHORT pairs strictly onto Kalshi's 103 single-stock perps!
3. Saves structured JSON strictly under gitignored work/results/grok_x_catalysts_latest.json.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.venue_setup_check import load_work_env  # noqa: E402

SCAN_PATH = ROOT / "work/results/kalshi_perps_live_scan.json"
OUT_JSON = ROOT / "work/results/grok_x_catalysts_latest.json"
XAI_BASE = "https://api.x.ai/v1"


def _xai_request(path: str, key: str, body: dict[str, Any] | None = None, timeout: int = 45) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "User-Agent": "SOLITON-THEMATIC/1.0",
    }
    data = None
    method = "GET"
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(XAI_BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        err = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"xAI HTTP {exc.code} on {path}: {err}") from exc


def pick_best_model(key: str) -> tuple[str, list[str]]:
    res = _xai_request("/models", key)
    ids = [str(m.get("id", "")) for m in res.get("data", []) if m.get("id")]
    prefs = [
        "grok-4-1-fast-reasoning",
        "grok-4-fast-reasoning",
        "grok-4-fast",
        "grok-4",
        "grok-3",
        "grok-3-mini",
    ]
    for p in prefs:
        for mid in ids:
            if mid == p or mid.startswith(p):
                return mid, ids
    return (ids[0] if ids else "grok-3"), ids


def get_kalshi_stock_universe() -> list[str]:
    if not SCAN_PATH.exists():
        return ["NVDA", "AMD", "AVGO", "MU", "MSFT", "GOOGL", "META", "AMZN", "AAPL", "TSLA", "CRWD", "PANW", "PLTR", "MA", "V", "BAC", "GS", "JPM", "LLY", "AMGN", "XOM", "CVX", "GEV", "ETN"]
    d = json.loads(SCAN_PATH.read_text(encoding="utf-8"))
    return sorted({
        str(m.get("base", "")).upper()
        for m in d.get("markets", [])
        if str(m.get("asset_class", "")).lower() == "equities" and m.get("base")
    })


def scan_live_x_catalysts() -> dict[str, Any]:
    load_work_env()
    key = os.environ.get("XAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("XAI_API_KEY missing in work/.env")

    model, avail_models = pick_best_model(key)
    stock_list = get_kalshi_stock_universe()
    today_str = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    prompt = (
        f"Today is {today_str}. Search live X (Twitter) FinTwit, tech/AI/macro posts, podcasts, and breaking market news from the past 7 days.\n"
        f"Identify the TOP 4 actionable, near-term thematic/catalyst LONG vs SHORT pair trades (beta-neutral!) using ONLY tickers from this exact Kalshi single-stock perpetuals list:\n"
        f"{', '.join(stock_list)}\n\n"
        "Also score our 4 existing themes (T1_AI_Compute_Cyber_vs_LegacyWFE_SW, T2_PaymentRails_vs_CreditBanks, "
        "T3_AI_Power_Electrification_vs_LegacyOil, T4_Biopharma_Innovation_vs_LegacyPharma) from -1.0 to +1.0 based on LIVE X momentum.\n\n"
        "Return STRICT JSON only with keys:\n"
        "{\n"
        '  "as_of_utc": "...",\n'
        '  "breaking_macro_risk": "1-sentence summary of biggest next-48h macro/CPI/Fed risk on X",\n'
        '  "existing_theme_x_scores": {"T1_...": {"score": 0.0, "x_buzz": "..."}, ...},\n'
        '  "top_catalyst_pairs": [\n'
        '    {"theme": "...", "catalyst_event": "...", "horizon_days": 14, "conviction_0_to_1": 0.75, "longs": ["TICKER"], "shorts": ["TICKER"], "x_evidence": "concise summary of what X/Substack/podcasts are saying", "invalidation_trigger": "..."}\n'
        "  ]\n"
        "}"
    )

    # Try Responses API with x_search tool first (latest xAI live X search), fallback to chat/completions
    raw_text = ""
    api_used = ""
    try:
        resp = _xai_request(
            "/responses",
            key,
            body={
                "model": model,
                "tools": [{"type": "x_search"}, {"type": "web_search"}],
                "input": prompt,
            },
            timeout=60,
        )
        api_used = "responses+x_search+web_search"
        # Extract text output from xAI responses structure
        for item in resp.get("output", []):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") in ("output_text", "text"):
                        raw_text += str(c.get("text", ""))
        if not raw_text and "output_text" in resp:
            raw_text = str(resp["output_text"])
    except Exception as exc_resp:
        api_used = f"chat_completions (responses fallback: {str(exc_resp)[:80]})"
        resp = _xai_request(
            "/chat/completions",
            key,
            body={
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are an institutional equity long/short thematic catalyst strategist. Return strict valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.15,
            },
            timeout=60,
        )
        raw_text = resp["choices"][0]["message"]["content"]

    # Clean markdown code fences or bold wrappers (**{...}**)
    cleaned = raw_text.strip().strip("*").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0].strip()
    if "{" in cleaned and "}" in cleaned:
        cleaned = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]

    try:
        parsed = json.loads(cleaned)
    except Exception:
        parsed = {"raw_text": raw_text}

    out = {
        "scanned_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model_used": model,
        "available_models_count": len(avail_models),
        "api_used": api_used,
        "result": parsed,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Grok Live X Catalyst Scan OK | model={model} | api={api_used}")
    print(json.dumps(parsed, indent=2)[:2800])
    return out


if __name__ == "__main__":
    scan_live_x_catalysts()
