"""
Metrics Agent — calculates TAM, SAM, SOM from scraped files.

Does NOT require a vector database. Extracts relevant passages from
scraped .txt files using keyword matching, then passes them to Claude
for structured synthesis.

When a RAG pipeline is available, swap _extract_relevant_passages()
for a vector retrieval call — everything else stays the same.

Usage:
    python metrics_agent.py --company "Tesco PLC"
    python metrics_agent.py --company "Apple Inc" --currency USD
"""

import os
import re
import json
import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / "scraping_agent" / ".env")

sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import LLMClient

# ─────────────────────────────────────────────
# Paths to scraped output
# ─────────────────────────────────────────────

SCRAPING_OUTPUT = Path(__file__).parent.parent / "scraping_agent" / "output"
MARKET_OUTPUT   = Path(__file__).parent.parent / "market_agent"   / "output"

# Keywords that signal market-size / financial context
MARKET_KEYWORDS = [
    "market size", "market value", "market worth", "addressable market",
    "total market", "tam ", "market opportunity", "market forecast",
    "market growth", "market share", "£bn", "£ bn", "billion pound",
    "billion dollar", "$bn", "€bn", "cagr", "compound annual",
    "industry size", "sector size", "market is worth", "market was worth",
    "market is estimated", "market is valued",
]

FINANCIAL_KEYWORDS = [
    "revenue", "sales", "turnover", "net sales", "group sales",
    "total sales", "uk revenue", "uk sales", "retail revenue",
    "operating profit", "ebitda", "gross profit", "operating margin",
    "segment", "geography", "breakdown", "contribution",
]

SHARE_KEYWORDS = [
    "market share", "market position", "leading position",
    "number one", "number 1", "#1", "largest", "market leader",
    "kantar", "nielsen", "share of", "% share", "percent share",
]


# ─────────────────────────────────────────────
# Passage extractor
# ─────────────────────────────────────────────

def _extract_relevant_passages(
    text: str,
    keyword_groups: list[list[str]],
    window: int = 400,
    max_passages: int = 30,
) -> list[dict]:
    """
    Extract text windows around any line matching keywords.
    Returns deduplicated list of {passage, matched_keyword}.

    window: number of characters to include before and after the match.
    This is intentionally simple — no embeddings needed.
    """
    passages = []
    seen_offsets: set = set()
    lines = text.split("\n")
    cumulative_offset = 0

    for line in lines:
        line_lower = line.lower()
        for keyword_group in keyword_groups:
            matched = next((kw for kw in keyword_group if kw in line_lower), None)
            if matched:
                # Snap to nearest window boundary to deduplicate overlapping hits
                bucket = cumulative_offset // (window // 2)
                if bucket not in seen_offsets:
                    seen_offsets.add(bucket)
                    start = max(0, cumulative_offset - window)
                    end = min(len(text), cumulative_offset + len(line) + window)
                    passages.append({
                        "passage": text[start:end].strip(),
                        "keyword": matched,
                    })
                break
        cumulative_offset += len(line) + 1
        if len(passages) >= max_passages:
            break

    return passages


def load_context_for_company(company_name: str) -> dict:
    """
    Scan all scraped .txt files for the company.
    Returns categorised passages ready to hand to the metrics agent.
    """
    safe = re.sub(r"[^\w\s-]", "", company_name).strip().replace(" ", "_")

    company_dir  = SCRAPING_OUTPUT / safe
    market_dir   = MARKET_OUTPUT   / safe

    source_files: list[dict] = []

    def _collect(directory: Path, content_level: str):
        if not directory.exists():
            return
        for path in directory.rglob("*.txt"):
            # Skip SGML raw files and manifest/registry
            if "sec_filings/raw" in str(path):
                continue
            if path.name in ("manifest.json", "registry_info.json"):
                continue
            source_files.append({
                "path": path,
                "content_level": content_level,
                "label": path.stem,
            })

    _collect(company_dir, "company")
    _collect(market_dir,  "market")

    # Extract passages from each file
    market_passages:   list[str] = []
    financial_passages: list[str] = []
    share_passages:    list[str] = []

    for sf in source_files:
        try:
            text = sf["path"].read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        label = sf["label"]

        for p in _extract_relevant_passages(text, [MARKET_KEYWORDS], window=500, max_passages=15):
            market_passages.append(f"[{label}]\n{p['passage']}")

        for p in _extract_relevant_passages(text, [FINANCIAL_KEYWORDS], window=400, max_passages=10):
            financial_passages.append(f"[{label}]\n{p['passage']}")

        for p in _extract_relevant_passages(text, [SHARE_KEYWORDS], window=400, max_passages=8):
            share_passages.append(f"[{label}]\n{p['passage']}")

    return {
        "market_passages":    market_passages[:40],
        "financial_passages": financial_passages[:30],
        "share_passages":     share_passages[:25],
        "files_scanned":      len(source_files),
    }


# ─────────────────────────────────────────────
# Structured output tool for Claude
# ─────────────────────────────────────────────

METRICS_TOOL = {
    "name": "set_market_metrics",
    "description": "Output the calculated market metrics in structured form.",
    "input_schema": {
        "type": "object",
        "properties": {
            "currency": {
                "type": "string",
                "description": "Currency used (e.g. GBP, USD).",
            },
            "tam": {
                "type": "object",
                "properties": {
                    "value_bn": {"type": "number", "description": "TAM in billions."},
                    "definition": {"type": "string", "description": "What market this covers."},
                    "year": {"type": "string"},
                    "source": {"type": "string", "description": "Which document/source this came from."},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["value_bn", "definition", "source", "confidence"],
            },
            "sam": {
                "type": "object",
                "properties": {
                    "value_bn": {"type": "number"},
                    "definition": {"type": "string", "description": "The subset of TAM the company can serve."},
                    "exclusions": {"type": "string", "description": "What was excluded from TAM and why."},
                    "source": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["value_bn", "definition", "source", "confidence"],
            },
            "som": {
                "type": "object",
                "properties": {
                    "value_bn": {"type": "number"},
                    "definition": {"type": "string", "description": "The share currently captured."},
                    "market_share_pct": {"type": "number", "description": "SOM as % of SAM."},
                    "source": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["value_bn", "definition", "source", "confidence"],
            },
            "growth_rate_pct": {
                "type": "number",
                "description": "Market CAGR % from the sources.",
            },
            "growth_source": {"type": "string"},
            "key_assumptions": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Assumptions made where data was missing or ambiguous.",
            },
            "data_gaps": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Data that was missing and would improve confidence.",
            },
        },
        "required": ["currency", "tam", "sam", "som", "key_assumptions", "data_gaps"],
    },
}


# ─────────────────────────────────────────────
# Metrics agent
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a commercial due diligence analyst calculating market metrics from scraped source documents.

Your job:
1. Read the provided text passages extracted from annual reports, industry reports, and market data.
2. Calculate TAM, SAM, and SOM with clear definitions and source citations.
3. Be precise about what each metric covers — define inclusions and exclusions explicitly.
4. Flag confidence level and assumptions honestly.

Definitions to use:
- TAM (Total Addressable Market): the total market demand if 100% share were captured.
- SAM (Serviceable Addressable Market): the portion of TAM the company can realistically target
  given its geography, product range, and business model.
- SOM (Serviceable Obtainable Market): the share of SAM the company currently captures
  (i.e. its actual revenue in that segment).

Rules:
- Only use numbers that appear explicitly in the source passages. Do not invent figures.
- If a number is uncertain, say so and mark confidence as 'low' or 'medium'.
- Cite which document each key figure came from.
- If data is missing, note it in data_gaps.\
"""


def calculate_metrics(company_name: str, currency: str = "GBP", provider: str = "claude") -> dict:
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit("GEMINI_API_KEY not set in .env")
    else:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise SystemExit("ANTHROPIC_API_KEY not set.")

    client = LLMClient(provider=provider, api_key=api_key)

    print(f"\n{'=' * 60}")
    print(f"  Metrics Agent: {company_name}  [{provider} / {client.model}]")
    print(f"{'=' * 60}\n")

    # Step 1: Load passages from disk
    print("  Loading and extracting relevant passages from scraped files...")
    ctx = load_context_for_company(company_name)

    print(f"  Files scanned      : {ctx['files_scanned']}")
    print(f"  Market passages    : {len(ctx['market_passages'])}")
    print(f"  Financial passages : {len(ctx['financial_passages'])}")
    print(f"  Share passages     : {len(ctx['share_passages'])}\n")

    if not any([ctx["market_passages"], ctx["financial_passages"]]):
        raise SystemExit("No relevant passages found. Run the scraping and market agents first.")

    # Step 2: Build the prompt from passages
    sections = []

    if ctx["market_passages"]:
        sections.append(
            "## MARKET SIZE PASSAGES\n"
            + "\n\n---\n\n".join(ctx["market_passages"][:30])
        )
    if ctx["financial_passages"]:
        sections.append(
            "## FINANCIAL / REVENUE PASSAGES\n"
            + "\n\n---\n\n".join(ctx["financial_passages"][:25])
        )
    if ctx["share_passages"]:
        sections.append(
            "## MARKET SHARE PASSAGES\n"
            + "\n\n---\n\n".join(ctx["share_passages"][:20])
        )

    context_text = "\n\n".join(sections)
    token_estimate = len(context_text) // 4
    print(f"  Context size: ~{token_estimate:,} tokens\n")

    user_message = (
        f"Company: {company_name}\n"
        f"Currency: {currency}\n\n"
        f"Calculate TAM, SAM, and SOM using only the passages below.\n\n"
        f"{context_text}"
    )

    # Step 3: Single LLM call with structured output
    print(f"  Sending to {provider} for synthesis...\n")
    response = client.single_call(
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
        tools=[METRICS_TOOL],
        tool_choice={"type": "any"},
        max_tokens=2048,
    )

    metrics = response.tool_calls[0].input if response.tool_calls else {}

    input_tokens  = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    cost = client.cost_usd(input_tokens, output_tokens)

    # Step 4: Print results
    _print_results(company_name, metrics, input_tokens, output_tokens, cost)

    # Step 5: Save to disk
    safe = re.sub(r"[^\w\s-]", "", company_name).strip().replace(" ", "_")
    out_dir = Path(__file__).parent / "output"
    out_dir.mkdir(exist_ok=True)

    output = {
        "company": company_name,
        "provider": provider,
        "model": client.model,
        "metrics": metrics,
        "token_usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": cost,
        },
    }
    suffix = f"_{provider}" if provider != "claude" else ""
    out_path = out_dir / f"{safe}_metrics{suffix}.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\n  Saved to metrics_agent/output/{out_path.name}\n")

    return output


def _print_results(company: str, m: dict, input_tok: int, output_tok: int, cost: float):
    currency = m.get("currency", "")
    tam = m.get("tam", {})
    sam = m.get("sam", {})
    som = m.get("som", {})

    def fmt(val):
        return f"{currency}{val:.1f}bn" if val else "N/A"

    print(f"  {'─' * 56}")
    print(f"  MARKET METRICS — {company}")
    print(f"  {'─' * 56}")
    print(f"  TAM  {fmt(tam.get('value_bn'))}  [{tam.get('confidence','?')} confidence]")
    print(f"       {tam.get('definition','')}")
    print(f"       Source: {tam.get('source','')}")
    print()
    print(f"  SAM  {fmt(sam.get('value_bn'))}  [{sam.get('confidence','?')} confidence]")
    print(f"       {sam.get('definition','')}")
    print(f"       Excluded: {sam.get('exclusions','')}")
    print(f"       Source: {sam.get('source','')}")
    print()
    print(f"  SOM  {fmt(som.get('value_bn'))}  [{som.get('confidence','?')} confidence]")
    print(f"       {som.get('definition','')}")
    if som.get("market_share_pct"):
        print(f"       Market share: {som['market_share_pct']:.1f}% of SAM")
    print(f"       Source: {som.get('source','')}")

    if m.get("growth_rate_pct"):
        print(f"\n  Market CAGR  {m['growth_rate_pct']}%  ({m.get('growth_source','')})")

    if m.get("key_assumptions"):
        print(f"\n  Assumptions:")
        for a in m["key_assumptions"]:
            print(f"    • {a}")

    if m.get("data_gaps"):
        print(f"\n  Data gaps (would improve confidence):")
        for g in m["data_gaps"]:
            print(f"    ⚠ {g}")

    print(f"\n  {'─' * 56}")
    print(f"  Tokens: {input_tok:,} in / {output_tok:,} out  |  Cost: ${cost:.4f}")
    print(f"  {'─' * 56}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate TAM/SAM/SOM from scraped company and market files."
    )
    parser.add_argument("--company", required=True, help='Company name. E.g. "Tesco PLC"')
    parser.add_argument("--currency", default="GBP", help="Currency symbol (default: GBP)")
    parser.add_argument(
        "--provider",
        default="claude",
        choices=["claude", "gemini"],
        help="LLM provider: 'claude' (default) or 'gemini' (free tier)",
    )
    args = parser.parse_args()

    calculate_metrics(args.company, args.currency, args.provider)
