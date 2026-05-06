"""
run.py — Single entry point for the full LondonLAB CDD pipeline.

Wires together:
  scraping_agent  →  company research (annual reports, filings, news)
  market_agent    →  market intelligence (competitors, industry reports)
  metrics_agent   →  TAM / SAM / SOM calculation
  rag/ingest      →  chunk + embed + store in ChromaDB
  rag/generate    →  RAG-powered CDD analysis

Usage:
    # Full pipeline — scrape everything then analyse
    python run.py --company "Tesco PLC" --country gb

    # US company with SEC filings
    python run.py --company "Apple Inc" --ticker AAPL --country us --currency USD

    # Skip scraping (files already on disk), just ingest + query
    python run.py --company "Tesco PLC" --skip-scraping

    # Skip scraping and ingestion (already in ChromaDB), just run queries
    python run.py --company "Tesco PLC" --query-only

    # Single workstream
    python run.py --company "Tesco PLC" --query-only --workstream market_size_dynamics

    # Custom question
    python run.py --company "Tesco PLC" --query-only \
        --workstream financial_performance \
        --question "What is Tesco's EBITDA margin trend over the past three years?"
"""

import sys
import os
import json
import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent

# ── sys.path: each agent dir needs to find its own sibling modules ─────────
for d in ["rag", "scraping_agent", "market_agent", "metrics_agent"]:
    p = str(ROOT / d)
    if p not in sys.path:
        sys.path.insert(0, p)

# ── Load .env before any agent module touches it ───────────────────────────
from dotenv import load_dotenv
load_dotenv(ROOT / "scraping_agent" / ".env")

# ── Import agent modules via importlib to avoid name collisions ────────────
def _load_module(alias: str, path: Path):
    """Load a Python file as a named module, regardless of its filename."""
    spec = importlib.util.spec_from_file_location(alias, str(path))
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod

_scraping = _load_module("_scraping", ROOT / "scraping_agent" / "agent.py")
_market   = _load_module("_market",   ROOT / "market_agent"   / "market_agent.py")
_metrics  = _load_module("_metrics",  ROOT / "metrics_agent"  / "metrics_agent.py")

# ── RAG imports (rag/ is already in sys.path) ──────────────────────────────
from ingest   import ingest, scan
from generate import generate, GenerationResult
from config   import SUPPORTED_WORKSTREAMS, safe_name


# ─────────────────────────────────────────────
# Default questions per workstream
# ─────────────────────────────────────────────

DEFAULT_QUESTIONS = {
    "market_size_dynamics": (
        "What is the total addressable market size, growth rate, key segments, "
        "and competitive dynamics of the market this company operates in?"
    ),
    "voice_of_customers": (
        "What is this company's competitive positioning, customer relationships, "
        "key differentiators, and strategic moves versus competitors?"
    ),
    "financial_performance": (
        "What is this company's revenue, profitability, cash flow generation, "
        "debt position, and overall financial health?"
    ),
}


# ─────────────────────────────────────────────
# Pipeline steps
# ─────────────────────────────────────────────

def step_scrape(company: str, country: str, ticker: str | None, provider: str) -> dict:
    print(f"\n{'=' * 60}")
    print(f"  STEP 1 — Company Research: {company}")
    print(f"{'=' * 60}")
    return _scraping.run_agent(company, ticker, country, provider)


def step_market(company: str, country: str, ticker: str | None, provider: str) -> dict:
    print(f"\n{'=' * 60}")
    print(f"  STEP 2 — Market Intelligence: {company}")
    print(f"{'=' * 60}")
    return _market.run_agent(company, country, ticker, provider)


def step_metrics(company: str, currency: str, provider: str) -> dict:
    print(f"\n{'=' * 60}")
    print(f"  STEP 3 — Metrics (TAM/SAM/SOM): {company}")
    print(f"{'=' * 60}")
    return _metrics.calculate_metrics(company, currency, provider)


def step_ingest(company: str, force: bool = False):
    print(f"\n{'=' * 60}")
    print(f"  STEP 4 — RAG Ingestion: {company}")
    print(f"{'=' * 60}")
    return ingest(company, force=force)


def step_generate(
    company:    str,
    workstreams: list[str],
    questions:  dict[str, str],
    scenario:   str | None = None,
) -> list[GenerationResult]:
    print(f"\n{'=' * 60}")
    print(f"  STEP 5 — CDD Analysis: {company}")
    print(f"{'=' * 60}")

    inventory = scan(company)
    results   = []

    for ws in workstreams:
        q = questions.get(ws) or DEFAULT_QUESTIONS[ws]
        print(f"\n  ── {ws} ──")
        print(f"  Q: {q}\n")

        result = generate(
            company=company,
            workstream=ws,
            question=q,
            scenario=scenario,
            inventory=inventory,
        )
        results.append(result)
        _print_result(result)

    return results


def _print_result(r: GenerationResult):
    width = 60
    print(f"  {'─' * width}")
    print(f"  Scenario   : {r.scenario}")
    print(f"  Confidence : {r.confidence}")
    print(f"  Model      : {r.model_used}")
    print(f"  Chunks     : {r.num_chunks_used}")
    print(f"  {'─' * width}")
    preview = r.answer[:1500]
    if len(r.answer) > 1500:
        preview += "\n\n  [...truncated — full answer saved to output JSON...]"
    for line in preview.split("\n"):
        print(f"  {line}")
    print(f"\n  Sources:")
    seen = set()
    for c in r.sources:
        if c["source"] not in seen:
            seen.add(c["source"])
            print(f"    • {c['source']}")


# ─────────────────────────────────────────────
# Save output
# ─────────────────────────────────────────────

def save_results(company: str, results: list[GenerationResult]) -> Path:
    out_dir = ROOT / "rag" / "output"
    out_dir.mkdir(exist_ok=True)

    output = {
        "company":  company,
        "scenario": results[0].scenario if results else "unknown",
        "workstreams": [
            {
                "workstream":       r.workstream,
                "question":         DEFAULT_QUESTIONS.get(r.workstream, ""),
                "answer":           r.answer,
                "confidence":       r.confidence,
                "model_used":       r.model_used,
                "num_chunks_used":  r.num_chunks_used,
                "sources": [
                    {
                        "source":     c["source"],
                        "collection": c["collection"],
                        "section":    c["section_header"],
                        "score":      round(c["rrf_score"], 4),
                    }
                    for c in r.sources
                ],
            }
            for r in results
        ],
    }

    safe     = safe_name(company)
    out_path = out_dir / f"{safe}_cdd_analysis.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n  Full analysis saved → rag/output/{out_path.name}\n")
    return out_path


# ─────────────────────────────────────────────
# Programmatic API (for use as a module)
# ─────────────────────────────────────────────

def run(
    company:       str,
    country:       str  = "us",
    ticker:        str  | None = None,
    currency:      str  = "GBP",
    provider:      str  = "claude",
    workstreams:   list[str] | None = None,
    questions:     dict[str, str] | None = None,
    skip_scraping: bool = False,
    query_only:    bool = False,
    force_ingest:  bool = False,
    scenario:      str  | None = None,
) -> list[GenerationResult]:
    """
    Run the full pipeline programmatically.

    Example:
        from run import run
        results = run("Tesco PLC", country="gb", query_only=True)
    """
    ws = workstreams or SUPPORTED_WORKSTREAMS
    q  = questions  or {}

    if not query_only:
        if not skip_scraping:
            step_scrape(company, country, ticker, provider)
            step_market(company, country, ticker, provider)
            step_metrics(company, currency, provider)
        step_ingest(company, force=force_ingest)

    results = step_generate(company, ws, q, scenario)
    save_results(company, results)
    return results


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Full LondonLAB CDD pipeline — scrape → market → metrics → ingest → analyse.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--company",       required=True,
                        help='Company name. E.g. "Tesco PLC"')
    parser.add_argument("--country",       default="us",
                        help="Jurisdiction: us or gb (default: us)")
    parser.add_argument("--ticker",        default=None,
                        help="Stock ticker for SEC EDGAR (US only)")
    parser.add_argument("--currency",      default="GBP",
                        help="Currency for metrics output (default: GBP)")
    parser.add_argument("--provider",      default="claude",
                        choices=["claude", "gemini"],
                        help="LLM provider for scraping agents (default: claude)")
    parser.add_argument("--workstream",    default=None,
                        choices=SUPPORTED_WORKSTREAMS,
                        help="Run a single workstream only")
    parser.add_argument("--question",      default=None,
                        help="Custom question (use with --workstream)")
    parser.add_argument("--skip-scraping", action="store_true",
                        help="Skip scraping steps — use files already on disk")
    parser.add_argument("--query-only",    action="store_true",
                        help="Skip all scraping and ingestion, only run RAG queries")
    parser.add_argument("--force",         action="store_true",
                        help="Force re-ingestion even if already in ChromaDB")
    parser.add_argument("--scenario",      default=None,
                        choices=["DATA_POOR", "MID_DATA", "DATA_RICH"],
                        help="Override scenario detection")

    args = parser.parse_args()

    workstreams = [args.workstream] if args.workstream else SUPPORTED_WORKSTREAMS
    questions   = {args.workstream: args.question} if args.workstream and args.question else {}

    run(
        company=args.company,
        country=args.country,
        ticker=args.ticker,
        currency=args.currency,
        provider=args.provider,
        workstreams=workstreams,
        questions=questions,
        skip_scraping=args.skip_scraping,
        query_only=args.query_only,
        force_ingest=args.force,
        scenario=args.scenario,
    )
