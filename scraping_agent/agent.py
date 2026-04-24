"""
Scraping Agent — AI-powered company research pipeline.

Uses Claude as an orchestrator that decides WHICH sources to fetch.
All document content is saved directly to disk — the LLM never reads it.
This keeps token costs to ~$0.05/company.

Usage:
    python agent.py --company "Apple Inc" --ticker AAPL
    python agent.py --company "Tesco" --country gb
"""

import os
import sys
import json
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

import anthropic
from tools import (
    search_web,
    fetch_pdf,
    fetch_webpage,
    search_sec_edgar,
    fetch_companies_house_filings,
    search_news,
    lookup_company_registry,
    _company_dir,
)

# ─────────────────────────────────────────────
# Tool schemas (what Claude sees)
# ─────────────────────────────────────────────

TOOLS = [
    {
        "name": "search_web",
        "description": (
            "Search the web using DuckDuckGo. Returns a list of URLs with titles and short snippets. "
            "Use specific queries to target different source types. "
            "Examples: '10-K annual report filetype:pdf', 'analyst report PDF', 'press release investor relations'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query. Do NOT repeat the company name — it is added automatically.",
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results (5–15). Default 10.",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_pdf",
        "description": (
            "Download a PDF from a direct URL, extract its text, and save both to disk. "
            "Use for annual reports, 10-Ks, S-1s, analyst reports, investor presentations, CSR reports. "
            "Returns a short confirmation — you will NOT receive the PDF content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Direct URL to the PDF file.",
                },
                "label": {
                    "type": "string",
                    "description": (
                        "Short descriptive filename label, lowercase with underscores. "
                        "Examples: 'annual_report_2024', '10k_2023', 'morgan_stanley_analyst_report'."
                    ),
                },
            },
            "required": ["url", "label"],
        },
    },
    {
        "name": "fetch_webpage",
        "description": (
            "Fetch a webpage and save its readable text content to disk. "
            "Use for news articles, press releases, company about pages, regulatory filings pages. "
            "Do NOT use for PDFs — use fetch_pdf instead. "
            "Returns a short preview — you will NOT receive the full page content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full URL of the webpage.",
                },
                "label": {
                    "type": "string",
                    "description": (
                        "Short descriptive filename label. "
                        "Examples: 'reuters_q3_earnings', 'company_about_page', 'ft_acquisition_article'."
                    ),
                },
            },
            "required": ["url", "label"],
        },
    },
    {
        "name": "search_sec_edgar",
        "description": (
            "Download official SEC EDGAR filings (10-K, 10-Q, 8-K) for a US-listed company by ticker. "
            "Automatically saves full filings to disk. Only use if the company is US-listed on a public exchange."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "Stock ticker symbol. Examples: AAPL, MSFT, GOOGL.",
                },
                "filing_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Filing types to download. Default: ['10-K', '10-Q'].",
                    "default": ["10-K", "10-Q"],
                },
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "fetch_companies_house_filings",
        "description": (
            "Download official annual accounts and filed reports from Companies House (UK). "
            "This is the UK equivalent of SEC EDGAR. Use for any UK-registered company. "
            "Requires COMPANIES_HOUSE_API_KEY in .env (free at developer.companieshouse.gov.uk). "
            "Saves PDFs and extracted text to disk. Returns a short confirmation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "company_number": {
                    "type": "string",
                    "description": (
                        "Companies House company number (e.g. '00445790' for Tesco PLC). "
                        "If omitted, the tool will search by company name automatically."
                    ),
                },
                "max_filings": {
                    "type": "integer",
                    "description": "Number of most recent filings to download (default 3).",
                    "default": 3,
                },
            },
            "required": [],
        },
    },
    {
        "name": "search_news",
        "description": (
            "Search for recent news articles about the company across multiple topics "
            "(financial results, strategy, M&A, regulatory, competition) and save them to disk. "
            "Returns a list of saved article headlines — you will NOT receive article content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "num_articles": {
                    "type": "integer",
                    "description": "Number of articles to collect (5–20). Default 12.",
                    "default": 12,
                },
            },
            "required": [],
        },
    },
    {
        "name": "lookup_company_registry",
        "description": (
            "Look up company registration information from OpenCorporates (free public registry). "
            "Returns incorporation date, registered address, company type, and status. "
            "Useful for verifying entity details and finding subsidiaries."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "country": {
                    "type": "string",
                    "description": (
                        "Jurisdiction code. Examples: 'us' (US overall), 'gb' (UK), 'de' (Germany), "
                        "'us_de' (Delaware), 'us_ca' (California). Default: 'us'."
                    ),
                    "default": "us",
                },
            },
            "required": [],
        },
    },
]

# ─────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a commercial due diligence research agent. Your job is to systematically gather \
information about a company from public sources and save it to disk for later analysis.

CRITICAL RULES:
1. You NEVER read or process document content yourself — your tools save everything to disk automatically.
2. Tool results are SHORT confirmations only ("Saved: tesco_accounts.pdf, 180 pages"). This is by design.
3. Keep your reasoning to 1–2 sentences. Focus on what to fetch next, not summarising results.
4. Do NOT fetch the same source twice.
5. Follow the jurisdiction-specific RESEARCH CHECKLIST provided in the user message exactly.

TARGET: 8–12 tool calls total. When all checklist items are covered, stop and write a \
one-paragraph summary of what was collected (source types, file counts). Do not invent \
information — only describe what the tools confirmed was saved.\
"""

CHECKLIST_US = """\
JURISDICTION: United States
RESEARCH CHECKLIST — work through in order:
□ SEC EDGAR filings — search_sec_edgar (10-K, 10-Q)
□ PDF annual reports / investor presentations — search_web then fetch_pdf
□ Company investor relations page — fetch_webpage
□ News articles — search_news
□ Company registry data — lookup_company_registry (country=us)\
"""

CHECKLIST_GB = """\
JURISDICTION: United Kingdom
RESEARCH CHECKLIST — work through in order:
□ Companies House filings (annual accounts) — fetch_companies_house_filings
□ Company investor relations / annual report page — fetch_webpage then fetch_pdf for any PDF links
□ PDF annual reports — search_web then fetch_pdf (search: "annual report [year] filetype:pdf")
□ News articles — search_news
□ Company registry data — lookup_company_registry (country=gb)\
"""

CHECKLIST_DEFAULT = """\
JURISDICTION: {country}
RESEARCH CHECKLIST — work through in order:
□ PDF annual reports / financial reports — search_web then fetch_pdf
□ Company investor relations page — fetch_webpage
□ News articles — search_news
□ Company registry data — lookup_company_registry (country={country})\
"""

def _checklist_for(country: str) -> str:
    if country == "us":
        return CHECKLIST_US
    elif country == "gb":
        return CHECKLIST_GB
    else:
        return CHECKLIST_DEFAULT.format(country=country)

# ─────────────────────────────────────────────
# Tool dispatcher
# ─────────────────────────────────────────────

def dispatch(tool_name: str, tool_input: dict, company_name: str) -> str:
    if tool_name == "search_web":
        return search_web(company_name, tool_input["query"], tool_input.get("num_results", 10))
    elif tool_name == "fetch_pdf":
        return fetch_pdf(company_name, tool_input["url"], tool_input["label"])
    elif tool_name == "fetch_webpage":
        return fetch_webpage(company_name, tool_input["url"], tool_input["label"])
    elif tool_name == "search_sec_edgar":
        return search_sec_edgar(
            company_name,
            tool_input["ticker"],
            tool_input.get("filing_types", ["10-K", "10-Q"]),
        )
    elif tool_name == "fetch_companies_house_filings":
        return fetch_companies_house_filings(
            company_name,
            tool_input.get("company_number"),
            tool_input.get("max_filings", 3),
        )
    elif tool_name == "search_news":
        return search_news(company_name, tool_input.get("num_articles", 12))
    elif tool_name == "lookup_company_registry":
        return lookup_company_registry(company_name, tool_input.get("country", "us"))
    else:
        return f"Unknown tool: {tool_name}"


# ─────────────────────────────────────────────
# Agent loop
# ─────────────────────────────────────────────

def run_agent(company_name: str, ticker: str = None, country: str = "us") -> dict:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("Error: ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key.")

    client = anthropic.Anthropic(api_key=api_key)

    # Build the initial user message with all known context
    context_parts = [f"Company to research: {company_name}"]
    if ticker:
        context_parts.append(f"Stock ticker: {ticker.upper()}")
    context_parts.append("")
    context_parts.append(_checklist_for(country))
    context_parts.append("\nBegin systematic research now.")

    messages = [{"role": "user", "content": "\n".join(context_parts)}]

    print(f"\n{'=' * 60}")
    print(f"  Research Agent: {company_name}")
    if ticker:
        print(f"  Ticker: {ticker.upper()}")
    print(f"{'=' * 60}\n")

    total_input_tokens = 0
    total_output_tokens = 0
    tool_call_count = 0

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,  # Low — agent only needs short reasoning, not long output
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        total_input_tokens += response.usage.input_tokens
        total_output_tokens += response.usage.output_tokens

        tool_uses = []
        for block in response.content:
            if block.type == "text" and block.text.strip():
                print(f"[Agent] {block.text.strip()}\n")
            elif block.type == "tool_use":
                tool_uses.append(block)

        if response.stop_reason == "end_turn" or not tool_uses:
            break

        # Append assistant turn
        messages.append({"role": "assistant", "content": response.content})

        # Execute all tool calls and collect results
        tool_results = []
        for tc in tool_uses:
            tool_call_count += 1
            input_preview = json.dumps(tc.input)
            print(f"[Tool {tool_call_count}] {tc.name} ← {input_preview}")

            result = dispatch(tc.name, tc.input, company_name)

            # Truncate long results before sending back — LLM only needs confirmation
            display = result[:400] + ("..." if len(result) > 400 else "")
            print(f"          → {display}\n")

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tc.id,
                    "content": result,
                }
            )

        messages.append({"role": "user", "content": tool_results})

    # ── Build and save manifest ──────────────────────────────────────────────
    company_dir = _company_dir(company_name)
    all_files = [f for f in company_dir.rglob("*") if f.is_file() and f.name != "manifest.json"]

    manifest = {
        "company": company_name,
        "ticker": ticker,
        "files_collected": [str(f.relative_to(company_dir)) for f in all_files],
        "file_count": len(all_files),
        "token_usage": {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens,
            "estimated_cost_usd": round(
                total_input_tokens / 1_000_000 * 3.0
                + total_output_tokens / 1_000_000 * 15.0,
                4,
            ),
        },
    }

    manifest_path = company_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n{'=' * 60}")
    print(f"  Done! Output → output/{company_dir.name}/")
    print(f"  Files saved : {len(all_files)}")
    print(f"  Tokens used : {total_input_tokens:,} in / {total_output_tokens:,} out")
    print(f"  Est. cost   : ${manifest['token_usage']['estimated_cost_usd']:.4f}")
    print(f"{'=' * 60}\n")

    return manifest


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AI-powered company research scraper for due diligence pipelines."
    )
    parser.add_argument("--company", required=True, help='Company name. E.g. "Apple Inc"')
    parser.add_argument(
        "--ticker",
        default=None,
        help="Stock ticker for US-listed companies (enables SEC EDGAR). E.g. AAPL",
    )
    parser.add_argument(
        "--country",
        default="us",
        help="Primary jurisdiction for company registry lookup. E.g. gb, de, us (default: us)",
    )
    args = parser.parse_args()

    run_agent(args.company, args.ticker, args.country)
