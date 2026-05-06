"""
Provider Comparison — runs the metrics agent with both Claude and Gemini
on the same scraped files, then diffs the structured output.

Usage:
    python evaluation/compare.py --company "Tesco PLC"
    python evaluation/compare.py --company "Apple Inc" --currency USD
"""

import json
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from metrics_agent.metrics_agent import calculate_metrics


def _run_provider(company: str, currency: str, provider: str) -> dict:
    print(f"\n{'─' * 60}")
    print(f"  Running metrics agent: {provider.upper()}")
    print(f"{'─' * 60}")
    try:
        return calculate_metrics(company, currency, provider)
    except SystemExit as e:
        print(f"  SKIPPED: {e}")
        return {}


def _fmt(val, currency=""):
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{currency}{val:.1f}bn"
    return str(val)


def compare(company: str, currency: str = "GBP"):
    claude_out  = _run_provider(company, currency, "claude")
    gemini_out  = _run_provider(company, currency, "gemini")

    if not claude_out or not gemini_out:
        print("\nCould not compare — one provider failed. Check API keys.")
        return

    cm = claude_out.get("metrics", {})
    gm = gemini_out.get("metrics", {})

    print(f"\n\n{'═' * 64}")
    print(f"  PROVIDER COMPARISON — {company}")
    print(f"{'═' * 64}\n")

    print(f"  {'Metric':<30}  {'Claude':>14}  {'Gemini':>14}")
    print(f"  {'─' * 30}  {'─' * 14}  {'─' * 14}")

    def row(label, c_val, g_val):
        match = "✓" if str(c_val) == str(g_val) else "≠"
        print(f"  {label:<30}  {str(c_val):>14}  {str(g_val):>14}  {match}")

    row("TAM (value_bn)",
        _fmt(cm.get("tam", {}).get("value_bn"), currency),
        _fmt(gm.get("tam", {}).get("value_bn"), currency))

    row("TAM confidence",
        cm.get("tam", {}).get("confidence", "N/A"),
        gm.get("tam", {}).get("confidence", "N/A"))

    row("SAM (value_bn)",
        _fmt(cm.get("sam", {}).get("value_bn"), currency),
        _fmt(gm.get("sam", {}).get("value_bn"), currency))

    row("SOM (value_bn)",
        _fmt(cm.get("som", {}).get("value_bn"), currency),
        _fmt(gm.get("som", {}).get("value_bn"), currency))

    row("Market CAGR %",
        cm.get("growth_rate_pct", "N/A"),
        gm.get("growth_rate_pct", "N/A"))

    row("Assumptions count",
        len(cm.get("key_assumptions", [])),
        len(gm.get("key_assumptions", [])))

    row("Data gaps count",
        len(cm.get("data_gaps", [])),
        len(gm.get("data_gaps", [])))

    # Cost comparison
    cu = claude_out.get("token_usage", {})
    gu = gemini_out.get("token_usage", {})

    print(f"\n  {'─' * 62}")
    print(f"  COST")
    print(f"  {'─' * 62}")
    print(f"  {'':30}  {'Claude':>14}  {'Gemini':>14}")
    print(f"  {'─' * 30}  {'─' * 14}  {'─' * 14}")
    print(f"  {'Input tokens':<30}  {cu.get('input_tokens', 0):>14,}  {gu.get('input_tokens', 0):>14,}")
    print(f"  {'Output tokens':<30}  {cu.get('output_tokens', 0):>14,}  {gu.get('output_tokens', 0):>14,}")
    print(f"  {'Est. cost (USD)':<30}  ${cu.get('estimated_cost_usd', 0):>13.4f}  ${gu.get('estimated_cost_usd', 0):>13.4f}")
    print(f"  {'(Gemini free tier = $0)'}")

    # Source quality check — do both cite actual documents?
    print(f"\n  {'─' * 62}")
    print(f"  SOURCE CITATIONS")
    print(f"  {'─' * 62}")
    for tier in ["tam", "sam", "som"]:
        c_src = cm.get(tier, {}).get("source", "")[:60]
        g_src = gm.get(tier, {}).get("source", "")[:60]
        print(f"  {tier.upper()} Claude : {c_src}")
        print(f"  {tier.upper()} Gemini : {g_src}")
        print()

    # Layer 3 eval on both outputs
    print(f"  {'─' * 62}")
    print(f"  LAYER 3 METRICS QUALITY (both providers)")
    print(f"  {'─' * 62}")

    safe = re.sub(r"[^\w\s-]", "", company).strip().replace(" ", "_")
    eval_path = Path(__file__).parent.parent / "evaluation" / "evaluate.py"

    from evaluation.evaluate import check_metrics_quality

    metrics_dir = Path(__file__).parent.parent / "metrics_agent" / "output"
    c_file = metrics_dir / f"{safe}_metrics.json"
    g_file = metrics_dir / f"{safe}_metrics_gemini.json"

    def _score(results):
        return sum(1 for r in results if r["status"] == "PASS"), len(results)

    c_results = check_metrics_quality(c_file)
    g_results = check_metrics_quality(g_file)
    c_pass, c_total = _score(c_results)
    g_pass, g_total = _score(g_results)

    print(f"  Claude : {c_pass}/{c_total} checks passed")
    print(f"  Gemini : {g_pass}/{g_total} checks passed")

    if c_pass == g_pass:
        print(f"\n  ✓  Both providers pass the same number of quality checks.")
    elif c_pass > g_pass:
        print(f"\n  ≠  Claude passes {c_pass - g_pass} more check(s). Review Gemini output carefully.")
    else:
        print(f"\n  ≠  Gemini passes {g_pass - c_pass} more check(s).")

    print(f"\n{'═' * 64}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Claude vs Gemini metrics output.")
    parser.add_argument("--company", required=True)
    parser.add_argument("--currency", default="GBP")
    args = parser.parse_args()

    compare(args.company, args.currency)
