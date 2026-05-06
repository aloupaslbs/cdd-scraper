"""
Generation layer: retrieve → build prompt → LLM → return answer with confidence.

Uses litellm for provider-agnostic model routing.
Fallback chain: MODEL_MAIN → MODEL_FAST (on rate limit / quota error).
"""

from __future__ import annotations

import re
import json
import time
from dataclasses import dataclass
from pathlib import Path

import litellm

from config import (
    MODEL_MAIN, MODEL_FAST,
    WORKSTREAM_FINANCIAL, DATA_POOR,
    CONFIDENCE_HIGH, CONFIDENCE_MEDIUM, CONFIDENCE_LOW, CONFIDENCE_NA,
    SCRAPING_OUTPUT, MARKET_OUTPUT, METRICS_OUTPUT,
    safe_name, SUPPORTED_WORKSTREAMS,
)
from ingest import scan, DataInventory
from retrieval import retrieve, format_context, source_list
from prompts import get_prompt, CONFIDENCE_RULES

litellm.drop_params = True  # silently ignore unsupported params


@dataclass
class GenerationResult:
    answer:         str
    sources:        list[dict]
    scenario:       str
    workstream:     str
    confidence:     str
    num_chunks_used: int
    model_used:     str = ""


# ─────────────────────────────────────────────
# Company context loader
# ─────────────────────────────────────────────

def _load_company_context(company: str) -> dict:
    """
    Load industry classification and metrics for a company.
    Injected into prompts as additional grounding context.
    """
    safe = safe_name(company)
    ctx: dict = {"industry": "the target industry", "market_scope": ""}

    # Industry classification from market_agent
    cls_path = MARKET_OUTPUT / safe / "industry_classification.json"
    if cls_path.exists():
        try:
            cls = json.loads(cls_path.read_text())
            ctx["industry"]     = cls.get("industry_label", ctx["industry"])
            ctx["market_scope"] = cls.get("market_scope", "")
        except Exception:
            pass

    # Metrics summary
    metrics_path = METRICS_OUTPUT / f"{safe}_metrics.json"
    if metrics_path.exists():
        try:
            data = json.loads(metrics_path.read_text())
            m    = data.get("metrics", {})
            tam  = m.get("tam", {})
            ctx["metrics_summary"] = (
                f"Pre-calculated metrics: TAM {data.get('metrics',{}).get('currency','')}"
                f"{tam.get('value_bn','N/A')}bn, "
                f"CAGR {m.get('growth_rate_pct','N/A')}%, "
                f"SAM {m.get('sam',{}).get('value_bn','N/A')}bn, "
                f"SOM {m.get('som',{}).get('value_bn','N/A')}bn"
            )
        except Exception:
            ctx["metrics_summary"] = ""

    return ctx


# ─────────────────────────────────────────────
# LLM call with retry + fallback
# ─────────────────────────────────────────────

_RATE_LIMIT_SIGNALS = ("429", "rate_limit", "quota", "resource_exhausted", "too many")
_SIZE_SIGNALS       = ("413", "too_large", "context_length", "max_tokens")


def _is_rate_error(e: Exception) -> bool:
    return any(s in str(e).lower() for s in _RATE_LIMIT_SIGNALS)


def _is_size_error(e: Exception) -> bool:
    return any(s in str(e).lower() for s in _SIZE_SIGNALS)


def _llm_call(model: str, system: str, user: str, max_tokens: int = 2000) -> str:
    """Single LLM call with exponential backoff on rate limits."""
    for attempt in range(5):
        try:
            resp = litellm.completion(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            if _is_rate_error(e):
                wait = 2 ** attempt * 3
                # Try to parse retry-after from error message
                m = re.search(r"retry.*?(\d+)", str(e).lower())
                if m:
                    wait = int(m.group(1)) + 2
                print(f"    Rate limit on {model}, waiting {wait}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Model {model} failed after 5 retries")


def _extract_confidence(text: str) -> str:
    tags = re.findall(r"\[(HIGH|MEDIUM|LOW|NOT_AVAILABLE)\]", text)
    if not tags:
        return CONFIDENCE_NA
    counts = {CONFIDENCE_HIGH: 0, CONFIDENCE_MEDIUM: 0, CONFIDENCE_LOW: 0, CONFIDENCE_NA: 0}
    for t in tags:
        counts[t] = counts.get(t, 0) + 1
    return max(counts, key=lambda k: counts[k])


# ─────────────────────────────────────────────
# Main generate function
# ─────────────────────────────────────────────

def generate(
    company:    str,
    workstream: str,
    question:   str,
    scenario:   str | None = None,
    inventory:  DataInventory | None = None,
) -> GenerationResult:
    """
    Full RAG pipeline for one workstream question.

    Parameters
    ----------
    company    : Company name (must match a scraped output directory)
    workstream : One of SUPPORTED_WORKSTREAMS
    question   : Free-text question to answer
    scenario   : Override scenario (auto-detected if None)
    inventory  : Pass pre-loaded inventory to avoid re-scanning
    """
    if workstream not in SUPPORTED_WORKSTREAMS:
        raise ValueError(f"workstream must be one of {SUPPORTED_WORKSTREAMS}")

    # ── Auto-detect scenario ───────────────────────────────────────────────
    if inventory is None:
        inventory = scan(company)
    if scenario is None:
        scenario = inventory.scenario

    # ── Load company context ───────────────────────────────────────────────
    ctx = _load_company_context(company)

    # ── Retrieve chunks ────────────────────────────────────────────────────
    # For DATA_POOR financial: exclude company financial files (no data available)
    exclude = None
    if workstream == WORKSTREAM_FINANCIAL and scenario == DATA_POOR:
        exclude = ["sec_filings", "companies_house", "annual_report"]

    chunks = retrieve(query=question, company=company, workstream=workstream, exclude_sources=exclude)

    # ── Build prompt ───────────────────────────────────────────────────────
    template = get_prompt(workstream, scenario)
    compact  = False

    context_str = format_context(chunks, compact=compact)
    src_list    = source_list(chunks)

    # Add pre-calculated metrics as a header note for market workstream
    metrics_note = ""
    if ctx.get("metrics_summary"):
        metrics_note = f"\n\nNote: {ctx['metrics_summary']}\n"

    user_msg = template.format(
        company=company,
        industry=ctx["industry"],
        confidence_rules=CONFIDENCE_RULES,
        context=metrics_note + context_str,
        question=question,
        source_list=src_list,
    )

    system_msg = (
        f"You are a senior CDD analyst. You are analysing {company} "
        f"({ctx['industry']}). Use ONLY the provided sources. "
        "Never invent figures. Tag every claim with confidence level."
    )

    # ── LLM call with fallback ─────────────────────────────────────────────
    model_used = MODEL_MAIN
    try:
        answer = _llm_call(MODEL_MAIN, system_msg, user_msg)
    except Exception as e:
        if _is_rate_error(e) or _is_size_error(e):
            print(f"    Falling back to {MODEL_FAST}...")
            model_used = MODEL_FAST
            answer = _llm_call(MODEL_FAST, system_msg, user_msg, max_tokens=1500)
        else:
            raise

    confidence = _extract_confidence(answer)

    return GenerationResult(
        answer=answer,
        sources=chunks,
        scenario=scenario,
        workstream=workstream,
        confidence=confidence,
        num_chunks_used=len(chunks),
        model_used=model_used,
    )
