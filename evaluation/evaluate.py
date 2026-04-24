"""
Pipeline Quality Evaluator

Tests three things:
  1. Coverage   — are the required document types present?
  2. Content    — do the files contain the data points each CDD workstream needs?
  3. Metrics    — are TAM/SAM/SOM present, sourced, and flagging gaps honestly?

Usage:
    python evaluate.py --company "Tesco PLC"
    python evaluate.py --company "Apple Inc" --metrics-file metrics_agent/output/Apple_Inc_metrics.json
"""

import re
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field

SCRAPING_OUTPUT = Path(__file__).parent.parent / "scraping_agent" / "output"
MARKET_OUTPUT   = Path(__file__).parent.parent / "market_agent"   / "output"
METRICS_OUTPUT  = Path(__file__).parent.parent / "metrics_agent"  / "output"


# ─────────────────────────────────────────────
# Layer 1: Coverage definitions
# What document types must be present for a CDD-grade research package?
# ─────────────────────────────────────────────

@dataclass
class DocumentCheck:
    name: str
    description: str
    # Glob patterns to look for in either output folder
    patterns: list[str]
    required: bool = True  # False = nice to have


DOCUMENT_CHECKS = [
    DocumentCheck(
        name="Annual Report (current year)",
        description="Full annual report PDF with text extracted",
        patterns=["*annual_report*.txt", "*ar2*.txt", "*10k*.txt", "*10-k*.txt"],
        required=True,
    ),
    DocumentCheck(
        name="SEC / Official Filings",
        description="SEC 10-K or Companies House filed accounts",
        patterns=["sec_filings/clean/*.txt", "companies_house_filings/*.txt"],
        required=False,
    ),
    DocumentCheck(
        name="Quarterly / Interim Results",
        description="Most recent quarterly or half-year results",
        patterns=["*q[1-4]*.txt", "*interim*.txt", "*half*.txt", "*quarter*.txt"],
        required=False,
    ),
    DocumentCheck(
        name="Earnings / Results Press Release",
        description="Official earnings press release",
        patterns=["*earnings*.txt", "*results*.txt", "*press_release*.txt"],
        required=True,
    ),
    DocumentCheck(
        name="News Coverage",
        description="Recent news articles about the company",
        patterns=["news/*.txt"],
        required=True,
    ),
    DocumentCheck(
        name="Industry / Market Report",
        description="Third-party industry research report",
        patterns=["industry_reports/*.txt"],
        required=True,
    ),
    DocumentCheck(
        name="Competitor Data",
        description="At least one competitor annual report or profile",
        patterns=["competitors/**/*.txt"],
        required=True,
    ),
    DocumentCheck(
        name="Government Statistics",
        description="ONS / BLS or equivalent macro data",
        patterns=["government_stats/*.txt"],
        required=False,
    ),
    DocumentCheck(
        name="Company Registry",
        description="Registration data (Companies House, SEC EDGAR)",
        patterns=["registry_info.json"],
        required=False,
    ),
    DocumentCheck(
        name="Wikipedia Overview",
        description="Company or industry Wikipedia article",
        patterns=["*wikipedia*.txt"],
        required=False,
    ),
]


# ─────────────────────────────────────────────
# Layer 2: Content checks per CDD workstream
# Each check defines signal phrases that MUST appear somewhere in the scraped files.
# ─────────────────────────────────────────────

@dataclass
class ContentCheck:
    workstream: str
    data_point: str
    signal_phrases: list[str]   # any one of these must appear
    required: bool = True


CONTENT_CHECKS = [
    # ── Financial workstream ───────────────────────────────────
    ContentCheck("Financial", "Total revenue / turnover",
        ["total revenue", "group revenue", "total sales", "group sales", "turnover"],
        required=True),
    ContentCheck("Financial", "Revenue growth rate",
        ["revenue grew", "sales grew", "growth of", "increased by", "% increase"],
        required=True),
    ContentCheck("Financial", "Operating profit / EBIT",
        ["operating profit", "ebit ", "profit from operations"],
        required=True),
    ContentCheck("Financial", "EBITDA or margin",
        ["ebitda", "operating margin", "profit margin", "margin of"],
        required=False),
    ContentCheck("Financial", "Geographic revenue breakdown",
        ["uk revenue", "uk sales", "international revenue", "segment", "geography", "by region"],
        required=True),
    ContentCheck("Financial", "Cash flow / debt",
        ["free cash flow", "net debt", "cash generated", "capital expenditure", "capex"],
        required=True),

    # ── Market workstream ──────────────────────────────────────
    ContentCheck("Market", "Total market size (TAM signal)",
        ["market size", "market worth", "market value", "£bn", "$bn", "billion pound",
         "total market", "market is worth", "market was worth"],
        required=True),
    ContentCheck("Market", "Market growth rate",
        ["market growth", "cagr", "compound annual", "market growing", "forecast to grow"],
        required=True),
    ContentCheck("Market", "Company market share",
        ["market share", "% share", "share of", "kantar", "nielsen"],
        required=True),
    ContentCheck("Market", "Online / channel trends",
        ["online", "e-commerce", "ecommerce", "digital", "channel mix"],
        required=False),

    # ── Competitive workstream ─────────────────────────────────
    ContentCheck("Competitive", "Named competitors",
        ["sainsbury", "asda", "morrisons", "aldi", "lidl",       # UK grocery
         "microsoft", "amazon", "google", "meta",                # tech
         "walmart", "target", "costco"],                         # US retail
        required=True),
    ContentCheck("Competitive", "Competitive positioning language",
        ["market leader", "competitive advantage", "differentiat",
         "number one", "leading position", "ahead of"],
        required=False),
    ContentCheck("Competitive", "M&A or strategic moves",
        ["acquisition", "merger", "partnership", "joint venture", "divest"],
        required=False),

    # ── Risk workstream ────────────────────────────────────────
    ContentCheck("Risk", "Risk factors section",
        ["risk factor", "principal risk", "key risk", "material risk"],
        required=True),
    ContentCheck("Risk", "Regulatory risk",
        ["regulat", "compliance", "cma", "antitrust", "competition authority"],
        required=False),
    ContentCheck("Risk", "Macro / economic risk",
        ["inflation", "cost of living", "interest rate", "macroeconomic", "consumer spending"],
        required=False),

    # ── Management / governance ────────────────────────────────
    ContentCheck("Governance", "CEO / leadership named",
        ["chief executive", "ceo ", " ceo,", "managing director"],
        required=False),
    ContentCheck("Governance", "Board / governance",
        ["board of directors", "chairman", "governance", "audit committee"],
        required=False),

    # ── ESG ───────────────────────────────────────────────────
    ContentCheck("ESG", "Sustainability / climate targets",
        ["net zero", "carbon neutral", "carbon emission", "sustainability",
         "greenhouse gas", "scope 1", "scope 2"],
        required=False),
]


# ─────────────────────────────────────────────
# Layer 3: Metrics quality checks
# ─────────────────────────────────────────────

def check_metrics_quality(metrics_file: Path) -> list[dict]:
    results = []

    if not metrics_file.exists():
        return [{"check": "Metrics file exists", "status": "FAIL",
                 "detail": f"Not found: {metrics_file}"}]

    try:
        data   = json.loads(metrics_file.read_text())
        metrics = data.get("metrics", {})
    except Exception as e:
        return [{"check": "Metrics file parseable", "status": "FAIL", "detail": str(e)}]

    def check(name, condition, detail_pass, detail_fail):
        results.append({
            "check": name,
            "status": "PASS" if condition else "FAIL",
            "detail": detail_pass if condition else detail_fail,
        })

    tam = metrics.get("tam", {})
    sam = metrics.get("sam", {})
    som = metrics.get("som", {})

    check("TAM value present",
          bool(tam.get("value_bn")),
          f"£{tam.get('value_bn')}bn",
          "TAM value_bn is missing")

    check("TAM has source citation",
          bool(tam.get("source")),
          tam.get("source", "")[:80],
          "No source cited for TAM")

    check("TAM confidence stated",
          tam.get("confidence") in ("high", "medium", "low"),
          f"confidence={tam.get('confidence')}",
          "TAM confidence not set")

    check("SAM < TAM",
          sam.get("value_bn", 0) < tam.get("value_bn", float("inf")),
          f"SAM £{sam.get('value_bn')}bn < TAM £{tam.get('value_bn')}bn",
          f"SAM ({sam.get('value_bn')}) should be smaller than TAM ({tam.get('value_bn')})")

    check("SOM < SAM",
          som.get("value_bn", 0) < sam.get("value_bn", float("inf")),
          f"SOM £{som.get('value_bn')}bn < SAM £{sam.get('value_bn')}bn",
          f"SOM ({som.get('value_bn')}) should be smaller than SAM ({sam.get('value_bn')})")

    check("SAM has exclusions defined",
          bool(sam.get("exclusions")),
          sam.get("exclusions", "")[:80],
          "SAM exclusions not defined")

    check("Assumptions listed",
          len(metrics.get("key_assumptions", [])) > 0,
          f"{len(metrics.get('key_assumptions', []))} assumptions documented",
          "No assumptions listed — suspicious")

    check("Data gaps flagged",
          len(metrics.get("data_gaps", [])) > 0,
          f"{len(metrics.get('data_gaps', []))} gaps identified",
          "No data gaps flagged — unlikely to be complete")

    check("Growth rate present",
          metrics.get("growth_rate_pct") is not None,
          f"CAGR = {metrics.get('growth_rate_pct')}%",
          "No market growth rate found")

    check("No confidence=high without cross-reference",
          not (tam.get("confidence") == "high" and len(metrics.get("data_gaps", [])) == 0),
          "High confidence backed by data or gaps flagged",
          "HIGH confidence claimed with zero data gaps — review carefully")

    return results


# ─────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────

def _find_files(company_name: str) -> list[Path]:
    safe = re.sub(r"[^\w\s-]", "", company_name).strip().replace(" ", "_")
    all_files = []
    for base in [SCRAPING_OUTPUT / safe, MARKET_OUTPUT / safe]:
        if base.exists():
            all_files.extend(f for f in base.rglob("*") if f.is_file())
    return all_files


def evaluate(company_name: str, metrics_file: Path = None):
    safe = re.sub(r"[^\w\s-]", "", company_name).strip().replace(" ", "_")

    if metrics_file is None:
        metrics_file = METRICS_OUTPUT / f"{safe}_metrics.json"

    all_files = _find_files(company_name)

    print(f"\n{'═' * 64}")
    print(f"  PIPELINE QUALITY EVALUATION — {company_name}")
    print(f"{'═' * 64}\n")
    print(f"  Total files found: {len(all_files)}\n")

    # ── Layer 1: Coverage ──────────────────────────────────────────────────
    print(f"  {'─' * 62}")
    print(f"  LAYER 1 — DOCUMENT COVERAGE")
    print(f"  {'─' * 62}")

    file_strings = [str(f) for f in all_files]
    coverage_pass = coverage_fail_required = coverage_fail_optional = 0

    for check in DOCUMENT_CHECKS:
        matched = any(
            f for f in all_files
            if any(f.match(p) or re.search(p.replace("*", ".*").replace("?", "."), str(f))
                   for p in check.patterns)
        )
        tag = "✓" if matched else ("✗ REQUIRED" if check.required else "○ optional")
        print(f"  {tag:<14}  {check.name}")
        if matched:
            coverage_pass += 1
        elif check.required:
            coverage_fail_required += 1
        else:
            coverage_fail_optional += 1

    total_checks = len(DOCUMENT_CHECKS)
    required_checks = sum(1 for c in DOCUMENT_CHECKS if c.required)
    print(f"\n  Coverage score: {coverage_pass}/{total_checks} "
          f"({coverage_fail_required} required missing, "
          f"{coverage_fail_optional} optional missing)\n")

    # ── Layer 2: Content ───────────────────────────────────────────────────
    print(f"  {'─' * 62}")
    print(f"  LAYER 2 — CDD WORKSTREAM CONTENT")
    print(f"  {'─' * 62}")

    # Load all text content once
    all_text = ""
    for f in all_files:
        if f.suffix == ".txt" and "sec_filings/raw" not in str(f):
            try:
                all_text += f.read_text(encoding="utf-8", errors="replace").lower() + "\n"
            except Exception:
                pass

    content_pass = content_fail_required = content_fail_optional = 0
    current_workstream = ""

    for check in CONTENT_CHECKS:
        if check.workstream != current_workstream:
            current_workstream = check.workstream
            print(f"\n  [{current_workstream}]")

        found = any(phrase in all_text for phrase in check.signal_phrases)
        tag = "✓" if found else ("✗ REQUIRED" if check.required else "○ optional")
        print(f"    {tag:<14}  {check.data_point}")

        if found:
            content_pass += 1
        elif check.required:
            content_fail_required += 1
        else:
            content_fail_optional += 1

    total_content = len(CONTENT_CHECKS)
    required_content = sum(1 for c in CONTENT_CHECKS if c.required)
    print(f"\n  Content score: {content_pass}/{total_content} "
          f"({content_fail_required} required missing, "
          f"{content_fail_optional} optional missing)\n")

    # ── Layer 3: Metrics ───────────────────────────────────────────────────
    print(f"  {'─' * 62}")
    print(f"  LAYER 3 — METRICS QUALITY")
    print(f"  {'─' * 62}")

    metrics_results = check_metrics_quality(metrics_file)
    metrics_pass = metrics_fail = 0

    for r in metrics_results:
        tag = "✓" if r["status"] == "PASS" else "✗"
        print(f"  {tag}  {r['check']}")
        print(f"       {r['detail'][:100]}")
        if r["status"] == "PASS":
            metrics_pass += 1
        else:
            metrics_fail += 1

    print(f"\n  Metrics score: {metrics_pass}/{len(metrics_results)}\n")

    # ── Overall verdict ────────────────────────────────────────────────────
    print(f"  {'═' * 62}")
    print(f"  OVERALL VERDICT")
    print(f"  {'═' * 62}")

    required_coverage_ok = coverage_fail_required == 0
    required_content_ok  = content_fail_required == 0
    metrics_ok           = metrics_fail == 0

    if required_coverage_ok and required_content_ok and metrics_ok:
        verdict = "READY FOR RAG INGESTION"
        symbol  = "✓"
    elif not required_coverage_ok:
        verdict = "NOT READY — missing required document types (re-run scraping agent)"
        symbol  = "✗"
    elif not required_content_ok:
        verdict = "NOT READY — key CDD data points missing from scraped content"
        symbol  = "✗"
    else:
        verdict = "PARTIAL — metrics checks failed, review before ingestion"
        symbol  = "⚠"

    print(f"\n  {symbol}  {verdict}")
    print(f"\n  Coverage  : {'PASS' if required_coverage_ok else 'FAIL'} "
          f"({coverage_pass}/{total_checks} checks)")
    print(f"  Content   : {'PASS' if required_content_ok else 'FAIL'} "
          f"({content_pass}/{total_content} checks)")
    print(f"  Metrics   : {'PASS' if metrics_ok else 'FAIL'} "
          f"({metrics_pass}/{len(metrics_results)} checks)")

    # ── Manual spot-check reminder ─────────────────────────────────────────
    print(f"\n  {'─' * 62}")
    print(f"  MANUAL SPOT-CHECKS RECOMMENDED (cannot be automated)")
    print(f"  {'─' * 62}")
    print(f"  1. Verify TAM figure against a published source")
    print(f"     (e.g. IGD, Kantar, ONS retail sales index)")
    print(f"  2. Confirm market share % matches latest Kantar/Nielsen report")
    print(f"  3. Check revenue figures match company's published press release")
    print(f"  4. Scan 2–3 news articles to confirm they are current and relevant")
    print(f"  5. Open one competitor annual report and confirm it describes")
    print(f"     the same market (not a different segment)\n")
    print(f"{'═' * 64}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate pipeline output quality.")
    parser.add_argument("--company", required=True, help='Company name. E.g. "Tesco PLC"')
    parser.add_argument("--metrics-file", default=None,
                        help="Path to metrics JSON (auto-detected if omitted)")
    args = parser.parse_args()

    mf = Path(args.metrics_file) if args.metrics_file else None
    evaluate(args.company, mf)
