"""
Market Intelligence Agent — separate from the company research agent.

Answers: "What is the market this company operates in?"
Produces: industry reports, competitor annual reports, government stats,
          industry news — all saved to market_agent/output/<company>/

Usage:
    python market_agent.py --company "Tesco PLC" --country gb
    python market_agent.py --company "Apple Inc" --ticker AAPL --country us
"""

import os
import sys
import json
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / "scraping_agent" / ".env")

sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import LLMClient
from market_tools import (
    search_industry_reports,
    fetch_competitor_annual_report,
    search_industry_news,
    fetch_government_stats,
    fetch_industry_wikipedia,
    _market_dir,
)

# ─────────────────────────────────────────────
# Phase 1: Industry Classifier
# One structured LLM call — no tools, no loop.
# Returns the research parameters for Phase 2.
# ─────────────────────────────────────────────

CLASSIFIER_TOOL = {
    "name": "set_industry_classification",
    "description": "Define the market and research parameters for this company.",
    "input_schema": {
        "type": "object",
        "properties": {
            "industry_label": {
                "type": "string",
                "description": "Short industry label. E.g. 'UK grocery retail', 'US cloud computing'.",
            },
            "market_scope": {
                "type": "string",
                "description": "Geographic and segment scope. E.g. 'United Kingdom, food and grocery retail'.",
            },
            "sic_code": {
                "type": "string",
                "description": "Primary SIC or NAICS code for this industry.",
            },
            "top_competitors": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Top 4–5 direct competitors by name. Do not include the subject company.",
            },
            "search_keywords": {
                "type": "array",
                "items": {"type": "string"},
                "description": "3–5 search keywords for finding industry reports and news.",
            },
            "government_stat_type": {
                "type": "string",
                "enum": ["retail", "economy", "consumer"],
                "description": "Which government stats category is most relevant.",
            },
            "industry_wikipedia_slug": {
                "type": "string",
                "description": "Wikipedia article title for the industry. E.g. 'Grocery_store', 'Cloud_computing'.",
            },
        },
        "required": [
            "industry_label",
            "market_scope",
            "top_competitors",
            "search_keywords",
            "government_stat_type",
            "industry_wikipedia_slug",
        ],
    },
}


def classify_industry(company_name: str, country: str, ticker: str = None, provider: str = "claude") -> dict:
    """
    Single structured LLM call to derive market research parameters.
    Uses the model's training knowledge — no web access needed.
    """
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
    else:
        api_key = os.getenv("ANTHROPIC_API_KEY")

    client = LLMClient(provider=provider, api_key=api_key)

    context = f"Company: {company_name}\nCountry: {country}"
    if ticker:
        context += f"\nTicker: {ticker}"

    response = client.single_call(
        system="You are a market research analyst. Classify the industry and define research parameters.",
        messages=[{
            "role": "user",
            "content": (
                f"{context}\n\n"
                "Using your knowledge, classify the industry this company operates in "
                "and define the market research parameters needed to understand its market."
            ),
        }],
        tools=[CLASSIFIER_TOOL],
        tool_choice={"type": "any"},
        max_tokens=1024,
    )

    if response.tool_calls:
        return response.tool_calls[0].input

    return {}


# ─────────────────────────────────────────────
# Phase 2: Tool schemas for the agent loop
# ─────────────────────────────────────────────

TOOLS = [
    {
        "name": "search_industry_reports",
        "description": (
            "Search for industry research reports and PDFs about the market sector. "
            "Targets third-party market reports, not company-specific documents. "
            "Returns a short confirmation — you will NOT receive the report content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "industry_label": {
                    "type": "string",
                    "description": "The industry label from the classification step.",
                },
                "search_keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Keywords to focus the search.",
                },
            },
            "required": ["industry_label", "search_keywords"],
        },
    },
    {
        "name": "fetch_competitor_annual_report",
        "description": (
            "Download a direct competitor's annual report. "
            "Competitor reports contain market descriptions, TAM estimates, and competitive commentary — "
            "free, authoritative market intelligence. Fetch the top 3–4 competitors. "
            "Returns a short confirmation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "competitor_name": {
                    "type": "string",
                    "description": "Full name of the competitor company.",
                },
            },
            "required": ["competitor_name"],
        },
    },
    {
        "name": "search_industry_news",
        "description": (
            "Search for recent sector-level news about the industry — market trends, "
            "regulatory changes, M&A activity, competitive dynamics, macro headwinds. "
            "Do NOT use for company-specific news. Returns a list of saved headlines."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "industry_label": {
                    "type": "string",
                    "description": "The industry label.",
                },
                "search_keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Industry keywords for the search.",
                },
                "num_articles": {
                    "type": "integer",
                    "description": "Number of articles to collect (default 10).",
                    "default": 10,
                },
            },
            "required": ["industry_label", "search_keywords"],
        },
    },
    {
        "name": "fetch_government_stats",
        "description": (
            "Fetch official government statistical bulletins for the industry. "
            "ONS for UK, BLS/BEA for US. Provides authoritative macro data. "
            "stat_type must be one of: 'retail', 'economy', 'consumer'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "stat_type": {
                    "type": "string",
                    "enum": ["retail", "economy", "consumer"],
                    "description": "Which type of government stats to fetch.",
                },
            },
            "required": ["stat_type"],
        },
    },
    {
        "name": "fetch_industry_wikipedia",
        "description": (
            "Fetch the Wikipedia page for the industry itself (not the company). "
            "Provides market definition, structure, key players, and history. "
            "Use the Wikipedia slug from the classification step."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "industry_label": {
                    "type": "string",
                    "description": "Industry label or Wikipedia slug.",
                },
            },
            "required": ["industry_label"],
        },
    },
]

# ─────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a market intelligence research agent for commercial due diligence.
Your job is to gather information about the MARKET a company operates in — not about the company itself.

CRITICAL RULES:
1. You NEVER read or process document content — tools save everything to disk automatically.
2. Tool results are SHORT confirmations only. This is by design.
3. Keep reasoning to 1–2 sentences. Focus on what to fetch next.
4. Do NOT fetch the same source twice.
5. Focus on MARKET-LEVEL data: size, growth, competitive dynamics, regulation, macro trends.
   Company-specific financials are NOT your job here.

RESEARCH CHECKLIST — work through in order:
□ Industry Wikipedia page — fetch_industry_wikipedia
□ Government statistics — fetch_government_stats (most relevant stat_type)
□ Top 3–4 competitor annual reports — fetch_competitor_annual_report (each separately)
□ Industry research reports / PDFs — search_industry_reports
□ Industry news — search_industry_news

TARGET: 8–12 tool calls. When checklist is complete, write a one-paragraph summary
of what was collected. Describe source types and file counts only — do not invent data.\
"""


# ─────────────────────────────────────────────
# Tool dispatcher
# ─────────────────────────────────────────────

def dispatch(tool_name: str, tool_input: dict, company_name: str, classification: dict) -> str:
    country = classification.get("country", "us")

    if tool_name == "search_industry_reports":
        return search_industry_reports(
            company_name,
            tool_input["industry_label"],
            tool_input.get("search_keywords", classification.get("search_keywords", [])),
            country,
        )
    elif tool_name == "fetch_competitor_annual_report":
        return fetch_competitor_annual_report(
            company_name,
            tool_input["competitor_name"],
            country,
        )
    elif tool_name == "search_industry_news":
        return search_industry_news(
            company_name,
            tool_input["industry_label"],
            tool_input.get("search_keywords", classification.get("search_keywords", [])),
            tool_input.get("num_articles", 10),
        )
    elif tool_name == "fetch_government_stats":
        return fetch_government_stats(
            company_name,
            tool_input["stat_type"],
            country,
        )
    elif tool_name == "fetch_industry_wikipedia":
        return fetch_industry_wikipedia(
            company_name,
            tool_input["industry_label"],
        )
    else:
        return f"Unknown tool: {tool_name}"


# ─────────────────────────────────────────────
# Main agent loop
# ─────────────────────────────────────────────

def run_agent(company_name: str, country: str = "us", ticker: str = None, provider: str = "claude") -> dict:
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            sys.exit("Error: GEMINI_API_KEY not set in .env")
    else:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            sys.exit("Error: ANTHROPIC_API_KEY not set.")

    client = LLMClient(provider=provider, api_key=api_key)

    # ── Phase 1: Classify industry ───────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  Market Intelligence Agent: {company_name}  [{provider} / {client.model}]")
    print(f"  Phase 1: Classifying industry...")
    print(f"{'=' * 60}\n")

    classification = classify_industry(company_name, country, ticker, provider)
    classification["country"] = country

    print(f"  Industry   : {classification.get('industry_label', 'unknown')}")
    print(f"  Scope      : {classification.get('market_scope', 'unknown')}")
    print(f"  Competitors: {', '.join(classification.get('top_competitors', []))}")
    print(f"  Keywords   : {', '.join(classification.get('search_keywords', []))}\n")

    # Save classification to disk immediately
    market_dir = _market_dir(company_name)
    (market_dir / "industry_classification.json").write_text(
        json.dumps(classification, indent=2), encoding="utf-8"
    )

    # ── Phase 2: Research loop ───────────────────────────────────────────────
    print(f"  Phase 2: Gathering market intelligence...\n")

    initial_message = (
        f"Research the market for: {company_name}\n\n"
        f"Industry classification (use this to guide all research):\n"
        f"{json.dumps(classification, indent=2)}\n\n"
        f"Work through the research checklist now."
    )

    tool_call_count = 0
    session = client.start_loop(SYSTEM_PROMPT, initial_message, TOOLS, max_tokens=1024)

    while True:
        response = session.next_turn()

        if response.text and response.text.strip():
            print(f"[Agent] {response.text.strip()}\n")

        if response.stop_reason == "end_turn" or not response.tool_calls:
            break

        tool_results = []
        for tc in response.tool_calls:
            tool_call_count += 1
            print(f"[Tool {tool_call_count}] {tc.name} ← {json.dumps(tc.input)}")

            result = dispatch(tc.name, tc.input, company_name, classification)

            display = result[:400] + ("..." if len(result) > 400 else "")
            print(f"          → {display}\n")

            tool_results.append({"tool_use_id": tc.id, "content": result})

        session.add_tool_results(tool_results)

    # ── Build manifest ───────────────────────────────────────────────────────
    all_files = [
        f for f in market_dir.rglob("*")
        if f.is_file() and f.name not in ("manifest.json", "industry_classification.json")
    ]

    manifest = {
        "company": company_name,
        "country": country,
        "provider": provider,
        "model": client.model,
        "industry_classification": classification,
        "files_collected": [str(f.relative_to(market_dir)) for f in all_files],
        "file_count": len(all_files),
        "content_level": "market",
        "token_usage": {
            "input_tokens": session.total_input_tokens,
            "output_tokens": session.total_output_tokens,
            "estimated_cost_usd": client.cost_usd(
                session.total_input_tokens, session.total_output_tokens
            ),
        },
    }

    (market_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n{'=' * 60}")
    print(f"  Done! Output → market_agent/output/{market_dir.name}/")
    print(f"  Files saved : {len(all_files)}")
    print(f"  Tokens used : {session.total_input_tokens:,} in / {session.total_output_tokens:,} out")
    print(f"  Est. cost   : ${manifest['token_usage']['estimated_cost_usd']:.4f}")
    print(f"{'=' * 60}\n")

    return manifest


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Market intelligence agent for commercial due diligence."
    )
    parser.add_argument("--company", required=True, help='Company name. E.g. "Tesco PLC"')
    parser.add_argument("--country", default="us", help="Country code: us, gb (default: us)")
    parser.add_argument("--ticker", default=None, help="Stock ticker (optional context)")
    parser.add_argument(
        "--provider",
        default="claude",
        choices=["claude", "gemini"],
        help="LLM provider: 'claude' (default) or 'gemini' (free tier)",
    )
    args = parser.parse_args()

    run_agent(args.company, args.country, args.ticker, args.provider)
