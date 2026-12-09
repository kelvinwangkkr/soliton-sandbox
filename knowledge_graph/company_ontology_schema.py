#!/usr/bin/env python3
"""Institutional Company Ontology Schema for SOLITON Knowledge Graph (Fractal / Plasma-Wiki compatible).

Defines clean, static structural economic relationships (Themes, Value-Chain Stages,
Directed Supply-Chain & Demand-Driver Edges) across the union of:
  - Kalshi-100 Single-Stock Perps (100 liquid US equities)
  - SOLITON 5-Year Fundamental Panel (184 equities + 68 peer groups)

Strictly ZERO forward-looking information: every theme and value-chain link reflects
structural industrial taxonomy (e.g., wafer-fab equipment -> foundry -> AI silicon -> hyperscalers,
data-center power/cooling -> DC REITs/hyperscalers, payments -> retail/commerce).
"""

from __future__ import annotations

# 14 Fundamental Theme Clusters (ticker -> theme)
THEME_CLUSTERS: dict[str, list[str]] = {
    "AI_Compute_Silicon": [
        "NVDA", "AMD", "AVGO", "ARM", "MRVL", "INTC", "QCOM",
    ],
    "Semi_CapEquip_Foundry": [
        "ASML", "AMAT", "LRCX", "KLAC", "TSM", "TXN", "ADI",
    ],
    "AI_Memory_Storage_Networking": [
        "MU", "SKHY", "STX", "WDC", "SNDK", "DELL", "ANET", "APH", "CSCO",
    ],
    "Hyperscalers_AI_Cloud_DC": [
        "MSFT", "AMZN", "GOOGL", "META", "ORCL", "NBIS", "CRWV", "EQIX", "DLR",
    ],
    "AI_Cybersecurity": [
        "CRWD", "PANW",
    ],
    "Enterprise_SaaS_IT_Services": [
        "CRM", "ADBE", "PLTR", "IBM", "ACN", "INTU", "NAVN", "PCOR", "TTAN",
        "GDDY", "WIX", "CDW", "CNXN", "NSIT", "PLUS", "SNX", "TCX", "BGSI",
    ],
    "DataCenter_Power_Grid_Industrials": [
        "ETN", "GEV", "VRT", "PWR", "FIX", "EME", "NVT", "CAT", "DE", "GE",
        "BA", "LMT", "RTX", "UNP", "ACM", "J", "PRIM", "MAIR", "CGNX", "CNM", "DCO",
    ],
    "Consumer_Internet_Travel_Ads": [
        "APP", "NFLX", "DIS", "UBER", "LYFT", "ABNB", "BKNG", "EXPE", "MAR",
        "DKNG", "GENI", "LYV", "STUB", "ZETA", "OPRA", "ANGI", "W", "SHOP", "BABA",
    ],
    "Payments_Fintech_Brokerage": [
        "V", "MA", "AXP", "ADP", "XYZ", "HOOD", "SOFI", "NU", "TOST", "WU", "SCHW",
    ],
    "MoneyCenter_AssetMgr_Banks": [
        "JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "IEP",
    ],
    "Pharma_MedTech_Healthcare": [
        "LLY", "ABBV", "JNJ", "MRK", "AMGN", "GILD", "PFE", "UNH", "TMO", "DHR", "ISRG", "ABT",
    ],
    "Consumer_Retail_Staples": [
        "WMT", "COST", "HD", "TJX", "MCD", "SBUX", "KO", "PEP", "PG", "PM",
        "FTDR", "DRVN", "MNRO",
    ],
    "Energy_Materials_Power": [
        "XOM", "COP", "CVX", "LIN", "NEM", "NEE",
    ],
    "Hardware_Auto_Telecom_REIT": [
        "AAPL", "TSLA", "TMUS", "VZ", "PLD", "WELL", "SPCX", "WSE",
    ],
}

# Value-Chain Stage per Theme (for hierarchical ontology navigation)
THEME_VALUE_CHAIN_STAGE: dict[str, str] = {
    "Semi_CapEquip_Foundry": "L1_Upstream_Tools_Foundry",
    "Energy_Materials_Power": "L1_Upstream_Resources_Power",
    "AI_Memory_Storage_Networking": "L2_Core_Components_Interconnect",
    "AI_Compute_Silicon": "L2_Core_Compute_Silicon",
    "DataCenter_Power_Grid_Industrials": "L2_Physical_Infra_Electrification",
    "Hyperscalers_AI_Cloud_DC": "L3_Cloud_Hyperscale_Platforms",
    "AI_Cybersecurity": "L3_Cloud_Security_ControlPlane",
    "Enterprise_SaaS_IT_Services": "L4_Enterprise_Application_Layer",
    "Consumer_Internet_Travel_Ads": "L4_Consumer_Digital_Platforms",
    "Payments_Fintech_Brokerage": "L4_Transaction_Rails_Fintech",
    "MoneyCenter_AssetMgr_Banks": "L3_Capital_Credit_Intermediation",
    "Pharma_MedTech_Healthcare": "L4_Healthcare_LifeSciences",
    "Consumer_Retail_Staples": "L5_End_Consumer_Distribution",
    "Hardware_Auto_Telecom_REIT": "L4_Devices_Networks_RealAssets",
}

# Directed Economic Supply-Chain & Demand-Readthrough Edges:
# (source_group, target_group, edge_type, weight, rationale)
# Used directly to test P0204 ("A read-through along the supply chain") & P1015 ("The turn passes along the chain")!
VALUE_CHAIN_LINKS: list[tuple[list[str], list[str], str, float, str]] = [
    (
        ["ASML", "AMAT", "LRCX", "KLAC"],
        ["TSM", "INTC", "MU", "SKHY", "TXN", "ADI"],
        "SUPPLIES_TO",
        1.0,
        "Wafer-fab equipment capex -> foundry & memory wafer capacity",
    ),
    (
        ["TSM", "MU", "SKHY", "STX", "WDC", "SNDK"],
        ["NVDA", "AMD", "AVGO", "ARM", "MRVL", "QCOM", "AAPL", "DELL"],
        "SUPPLIES_TO",
        1.0,
        "Leading-edge foundry & HBM/storage supply -> AI silicon & hardware OEMs",
    ),
    (
        ["NVDA", "AMD", "AVGO", "ANET", "APH", "DELL", "CSCO"],
        ["MSFT", "AMZN", "GOOGL", "META", "ORCL", "CRWV", "NBIS"],
        "SUPPLIES_TO",
        1.0,
        "AI accelerators, optics & networking gear -> hyperscaler & neocloud clusters",
    ),
    (
        ["ETN", "GEV", "VRT", "PWR", "FIX", "EME", "NVT", "NEE"],
        ["EQIX", "DLR", "MSFT", "AMZN", "GOOGL", "META", "ORCL", "CRWV", "NBIS"],
        "SUPPLIES_TO",
        0.9,
        "Electrical switchgear, turbines, liquid cooling & grid EPC -> data centers & hyperscalers",
    ),
    (
        ["MSFT", "AMZN", "GOOGL", "META", "ORCL"],
        ["NVDA", "AVGO", "AMD", "ANET", "APH", "MU", "TSM", "VRT", "ETN", "GEV", "EQIX", "DLR", "CRWD", "PANW"],
        "DEMAND_DRIVER_FOR",
        0.85,
        "Hyperscaler capex & cloud workload expansion drives silicon, cooling, DC REITs & cloud security",
    ),
    (
        ["V", "MA", "AXP", "TOST", "XYZ", "ADP"],
        ["AMZN", "WMT", "COST", "HD", "TJX", "SHOP", "MCD", "SBUX", "BKNG", "ABNB", "UBER"],
        "DEMAND_DRIVER_FOR",
        0.75,
        "Card & merchant payment volume trends read through to retail, commerce & travel demand",
    ),
    (
        ["JPM", "BAC", "WFC", "C", "GS", "MS", "BLK"],
        ["SCHW", "HOOD", "SOFI", "AXP", "PLD", "EQIX", "CAT", "DE", "PWR"],
        "CREDIT_CYCLE_LINK",
        0.70,
        "Money-center credit growth & capital-markets activity lead brokerage, REIT & industrial capex",
    ),
    (
        ["BKNG", "EXPE", "ABNB", "MAR"],
        ["UBER", "LYFT", "LYV", "STUB", "DIS", "DKNG"],
        "DEMAND_DRIVER_FOR",
        0.70,
        "Online lodging & travel bookings read through to mobility, live events & leisure demand",
    ),
    (
        ["CAT", "DE", "ACM", "J", "UNP"],
        ["PWR", "EME", "FIX", "PRIM", "ETN", "CNM", "MAIR", "NVT"],
        "VALUE_CHAIN_LINK",
        0.80,
        "Heavy equipment, rail freight & engineering backlog read through to specialty contractors",
    ),
    (
        ["AAPL", "TSLA"],
        ["TSM", "QCOM", "TXN", "ADI", "APH", "AVGO", "MU"],
        "DEMAND_DRIVER_FOR",
        0.75,
        "Flagship consumer device & EV production cycles drive analog, RF, connector & memory demand",
    ),
    (
        ["CDW", "CNXN", "NSIT", "PLUS", "SNX", "ACN"],
        ["MSFT", "ORCL", "CRM", "CRWD", "PANW", "CSCO", "DELL", "IBM"],
        "DISTRIBUTION_FOR",
        0.80,
        "Enterprise IT resellers & systems integrators provide early read-through on enterprise software/security demand",
    ),
    (
        ["TMO", "DHR", "ISRG", "ABT"],
        ["LLY", "ABBV", "JNJ", "MRK", "AMGN", "GILD", "PFE"],
        "SUPPLIES_TO",
        0.75,
        "Life-science tools & diagnostics equipment supply biopharma R&D and manufacturing pipelines",
    ),
]

# Ontology Strategy Lemmas -> Primary Applicable Company Themes
LEMMA_THEME_MAP: dict[str, list[str]] = {
    "P0204": ["Semi_CapEquip_Foundry", "AI_Compute_Silicon", "AI_Memory_Storage_Networking", "DataCenter_Power_Grid_Industrials"],
    "P0210": ["Hyperscalers_AI_Cloud_DC", "AI_Cybersecurity", "Payments_Fintech_Brokerage", "Pharma_MedTech_Healthcare"],
    "P0212": ["AI_Compute_Silicon", "AI_Cybersecurity", "DataCenter_Power_Grid_Industrials", "Enterprise_SaaS_IT_Services"],
    "P0510": ["MoneyCenter_AssetMgr_Banks", "Energy_Materials_Power", "Consumer_Retail_Staples", "DataCenter_Power_Grid_Industrials"],
    "P0646": ["Hyperscalers_AI_Cloud_DC", "MoneyCenter_AssetMgr_Banks", "Consumer_Retail_Staples"],
    "P0647": ["Enterprise_SaaS_IT_Services", "Consumer_Internet_Travel_Ads", "AI_Compute_Silicon", "Payments_Fintech_Brokerage"],
    "P0710": ["Energy_Materials_Power", "MoneyCenter_AssetMgr_Banks", "DataCenter_Power_Grid_Industrials"],
    "P0714": ["AI_Cybersecurity", "AI_Compute_Silicon", "DataCenter_Power_Grid_Industrials", "Hyperscalers_AI_Cloud_DC"],
    "P1013": ["MoneyCenter_AssetMgr_Banks", "DataCenter_Power_Grid_Industrials", "Consumer_Retail_Staples"],
    "P1015": ["Semi_CapEquip_Foundry", "AI_Memory_Storage_Networking", "DataCenter_Power_Grid_Industrials"],
}


def ticker_to_theme() -> dict[str, str]:
    out: dict[str, str] = {}
    for theme, syms in THEME_CLUSTERS.items():
        for s in syms:
            out[s.upper()] = theme
    return out
