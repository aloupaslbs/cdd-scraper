"""
RAG pipeline configuration.
Reads API keys from scraping_agent/.env automatically.
"""

import os
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / "scraping_agent" / ".env")

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
CHROMA_DIR      = BASE_DIR / "chroma_db"
SCRAPING_OUTPUT = BASE_DIR.parent / "scraping_agent" / "output"
MARKET_OUTPUT   = BASE_DIR.parent / "market_agent"   / "output"
METRICS_OUTPUT  = BASE_DIR.parent / "metrics_agent"  / "output"

# ── API keys ───────────────────────────────────────────────────────────────
GEMINI_API_KEY    = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY      = os.getenv("GROQ_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# ── Model routing (litellm strings) ───────────────────────────────────────
# Primary: best available model
if GEMINI_API_KEY:
    MODEL_MAIN = "gemini/gemini-2.0-flash"
    MODEL_FAST = "gemini/gemini-2.0-flash"
elif ANTHROPIC_API_KEY:
    MODEL_MAIN = "anthropic/claude-sonnet-4-6"
    MODEL_FAST = "anthropic/claude-haiku-4-5-20251001"
elif GROQ_API_KEY:
    MODEL_MAIN = "groq/llama-3.3-70b-versatile"
    MODEL_FAST = "groq/llama-3.1-8b-instant"
else:
    raise SystemExit(
        "No LLM API key found. Set GEMINI_API_KEY, ANTHROPIC_API_KEY, "
        "or GROQ_API_KEY in scraping_agent/.env"
    )

# Groq fast fallback (if available alongside primary)
if GROQ_API_KEY and MODEL_MAIN != "groq/llama-3.1-8b-instant":
    MODEL_FAST = "groq/llama-3.1-8b-instant"

# ── Chunking ───────────────────────────────────────────────────────────────
CHILD_CHUNK_SIZE  = 500
PARENT_CHUNK_SIZE = 3000
CHUNK_OVERLAP     = 50

# ── Retrieval ──────────────────────────────────────────────────────────────
EMBED_MODEL         = "all-MiniLM-L6-v2"
TOP_K               = 20
FINAL_K             = 10
RELEVANCE_THRESHOLD = 0.25
RRF_K               = 60
MAX_PER_SOURCE      = 2

# ── Workstreams ────────────────────────────────────────────────────────────
WORKSTREAM_MARKET    = "market_size_dynamics"
WORKSTREAM_VOC       = "voice_of_customers"
WORKSTREAM_FINANCIAL = "financial_performance"
SUPPORTED_WORKSTREAMS = [WORKSTREAM_MARKET, WORKSTREAM_VOC, WORKSTREAM_FINANCIAL]

# ── Scenarios ──────────────────────────────────────────────────────────────
DATA_POOR = "DATA_POOR"
MID_DATA  = "MID_DATA"
DATA_RICH = "DATA_RICH"

# ── Confidence levels ──────────────────────────────────────────────────────
CONFIDENCE_HIGH   = "HIGH"
CONFIDENCE_MEDIUM = "MEDIUM"
CONFIDENCE_LOW    = "LOW"
CONFIDENCE_NA     = "NOT_AVAILABLE"


def safe_name(company: str) -> str:
    """Convert company name to a filesystem/ChromaDB safe string."""
    return re.sub(r"[^\w\s-]", "", company).strip().replace(" ", "_")


def collection_names(company: str) -> dict:
    """Return the three ChromaDB collection names for a company."""
    s = safe_name(company).lower()
    return {
        "target": f"{s}_target",
        "peers":  f"{s}_peers",
        "market": f"{s}_market",
    }
