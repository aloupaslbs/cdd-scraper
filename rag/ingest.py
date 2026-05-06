"""
Ingestion pipeline for LondonLAB scraped output.

Reads .txt files produced by the scraping and market agents,
chunks them hierarchically, embeds with MiniLM, and stores in ChromaDB.

Collection routing (path-based, not filename-based):
  scraping_agent/output/<co>/   → <co>_target
  market_agent/output/<co>/
    competitors/                → <co>_peers
    industry_reports/
    industry_news/              → <co>_market
    government_stats/
    wikipedia_*.txt

Usage:
    python rag/ingest.py --company "Tesco PLC"
    python rag/ingest.py --company "Tesco PLC" --force
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from dataclasses import dataclass, field

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    CHROMA_DIR, SCRAPING_OUTPUT, MARKET_OUTPUT, METRICS_OUTPUT,
    CHILD_CHUNK_SIZE, PARENT_CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL,
    safe_name, collection_names, DATA_POOR, MID_DATA, DATA_RICH,
)


# ─────────────────────────────────────────────
# Data inventory / scenario detection
# ─────────────────────────────────────────────

@dataclass
class DataInventory:
    scenario: str
    target_files: list[Path] = field(default_factory=list)
    peer_files:   list[Path] = field(default_factory=list)
    market_files: list[Path] = field(default_factory=list)
    has_annual_report:    bool = False
    has_official_filings: bool = False
    has_competitors:      bool = False
    has_industry_reports: bool = False
    has_metrics:          bool = False

    def summary(self) -> str:
        lines = [
            f"Scenario        : {self.scenario}",
            f"Target files    : {len(self.target_files)}",
            f"Peer files      : {len(self.peer_files)}",
            f"Market files    : {len(self.market_files)}",
            f"Annual report   : {'yes' if self.has_annual_report else 'no'}",
            f"Official filings: {'yes' if self.has_official_filings else 'no'}",
            f"Competitor data : {'yes' if self.has_competitors else 'no'}",
            f"Industry reports: {'yes' if self.has_industry_reports else 'no'}",
            f"Metrics JSON    : {'yes' if self.has_metrics else 'no'}",
        ]
        return "\n".join(lines)


def scan(company: str) -> DataInventory:
    """Scan LondonLAB output dirs and classify files for a company."""
    safe = safe_name(company)
    scraping_dir = SCRAPING_OUTPUT / safe
    market_dir   = MARKET_OUTPUT   / safe
    metrics_file = METRICS_OUTPUT  / f"{safe}_metrics.json"

    target_files: list[Path] = []
    peer_files:   list[Path] = []
    market_files: list[Path] = []

    # ── Target: all scraping_agent .txt files ─────────────────────────────
    if scraping_dir.exists():
        for f in scraping_dir.rglob("*.txt"):
            if "sec_filings/raw" not in str(f):
                target_files.append(f)

    # ── Peers: competitor .txt files from market_agent ───────────────────
    comp_dir = market_dir / "competitors" if market_dir.exists() else None
    if comp_dir and comp_dir.exists():
        peer_files = list(comp_dir.rglob("*.txt"))

    # ── Market: everything else in market_agent ───────────────────────────
    if market_dir.exists():
        for f in market_dir.rglob("*.txt"):
            if "competitors" not in str(f):
                market_files.append(f)

    # ── Scenario detection ────────────────────────────────────────────────
    has_annual_report = any(
        "annual_report" in f.name.lower() or "annual report" in f.name.lower()
        for f in target_files
    )
    has_sec = any("sec_filings" in str(f) for f in target_files)
    has_ch  = any("companies_house" in str(f) for f in target_files)
    has_official_filings = has_sec or has_ch
    has_competitors      = len(peer_files) > 0
    has_industry_reports = any(
        "industry_report" in str(f) for f in market_files
    )
    has_metrics = metrics_file.exists()

    if has_annual_report and has_official_filings:
        scenario = DATA_RICH
    elif has_annual_report:
        scenario = MID_DATA
    else:
        scenario = DATA_POOR

    return DataInventory(
        scenario=scenario,
        target_files=target_files,
        peer_files=peer_files,
        market_files=market_files,
        has_annual_report=has_annual_report,
        has_official_filings=has_official_filings,
        has_competitors=has_competitors,
        has_industry_reports=has_industry_reports,
        has_metrics=has_metrics,
    )


# ─────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────

def _split(text: str, size: int, overlap: int) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return chunks


def _section_header(text: str, pos: int, window: int = 300) -> str:
    """Find nearest markdown heading or ALL-CAPS line before pos."""
    snippet = text[max(0, pos - window) : pos]
    for line in reversed(snippet.split("\n")):
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip()
        if line.isupper() and len(line) > 4:
            return line
    return ""


def _read_txt(path: Path) -> str:
    """Read a .txt file, strip the 'Source URL: ...' header line."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    # Strip first line if it's a URL header
    lines = raw.split("\n", 2)
    if lines and lines[0].startswith("Source URL:"):
        return lines[-1].strip() if len(lines) > 1 else ""
    return raw


def chunk_file(path: Path, source_label: str) -> list[dict]:
    """Chunk a single .txt file into parent+child pairs."""
    text = _read_txt(path)
    if not text or len(text.split()) < 30:
        return []

    parents = _split(text, PARENT_CHUNK_SIZE, CHUNK_OVERLAP)
    chunks  = []

    for pi, parent in enumerate(parents):
        children = _split(parent, CHILD_CHUNK_SIZE, CHUNK_OVERLAP)
        parent_pos = text.find(parent[:50])

        for ci, child in enumerate(children):
            child_pos = text.find(child[:50], max(0, parent_pos - 10))
            header = _section_header(text, child_pos)
            prefix = f"[{header}] " if header else ""

            uid = hashlib.md5(f"{source_label}_{pi}_{ci}".encode()).hexdigest()[:16]
            chunks.append({
                "id":             uid,
                "text":           prefix + child,
                "parent_0":       parent[:1000],
                "parent_1":       parent[1000:2000],
                "parent_2":       parent[2000:3000],
                "source":         source_label,
                "section_header": header,
                "chunk_index":    len(chunks),
            })

    return chunks


def metrics_as_chunks(company: str) -> list[dict]:
    """Convert metrics_agent JSON output to text chunks for the target collection."""
    safe = safe_name(company)
    path = METRICS_OUTPUT / f"{safe}_metrics.json"
    if not path.exists():
        return []

    try:
        data = json.loads(path.read_text())
    except Exception:
        return []

    m = data.get("metrics", {})
    currency = m.get("currency", "")
    tam = m.get("tam", {})
    sam = m.get("sam", {})
    som = m.get("som", {})

    lines = [
        f"# Market Metrics — {company}",
        "",
        f"## TAM (Total Addressable Market)",
        f"Value: {currency}{tam.get('value_bn', 'N/A')}bn",
        f"Definition: {tam.get('definition', '')}",
        f"Source: {tam.get('source', '')}",
        f"Confidence: {tam.get('confidence', '')}",
        "",
        f"## SAM (Serviceable Addressable Market)",
        f"Value: {currency}{sam.get('value_bn', 'N/A')}bn",
        f"Definition: {sam.get('definition', '')}",
        f"Excluded: {sam.get('exclusions', '')}",
        f"Source: {sam.get('source', '')}",
        "",
        f"## SOM (Serviceable Obtainable Market)",
        f"Value: {currency}{som.get('value_bn', 'N/A')}bn",
        f"Definition: {som.get('definition', '')}",
        f"Market share: {som.get('market_share_pct', 'N/A')}% of SAM",
        f"Source: {som.get('source', '')}",
        "",
        f"## Market Growth",
        f"CAGR: {m.get('growth_rate_pct', 'N/A')}%  Source: {m.get('growth_source', '')}",
        "",
        f"## Key Assumptions",
    ] + [f"- {a}" for a in m.get("key_assumptions", [])] + [
        "",
        f"## Data Gaps",
    ] + [f"- {g}" for g in m.get("data_gaps", [])]

    text = "\n".join(lines)
    uid  = hashlib.md5(f"{safe}_metrics".encode()).hexdigest()[:16]
    return [{
        "id":             uid,
        "text":           text[:CHILD_CHUNK_SIZE],
        "parent_0":       text[:1000],
        "parent_1":       text[1000:2000],
        "parent_2":       text[2000:3000],
        "source":         f"{safe}_metrics_summary",
        "section_header": "Market Metrics",
        "chunk_index":    0,
    }]


# ─────────────────────────────────────────────
# ChromaDB helpers
# ─────────────────────────────────────────────

def _get_or_create(client: chromadb.PersistentClient, name: str):
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def upsert(collection, chunks: list[dict], model: SentenceTransformer):
    if not chunks:
        return
    batch_size = 32
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        embeddings = model.encode([c["text"] for c in batch], show_progress_bar=False).tolist()
        collection.upsert(
            ids        = [c["id"] for c in batch],
            embeddings = embeddings,
            documents  = [c["text"] for c in batch],
            metadatas  = [{
                "source":         c["source"],
                "section_header": c["section_header"],
                "chunk_index":    c["chunk_index"],
                "parent_0":       c.get("parent_0", ""),
                "parent_1":       c.get("parent_1", ""),
                "parent_2":       c.get("parent_2", ""),
            } for c in batch],
        )


# ─────────────────────────────────────────────
# Main ingestion
# ─────────────────────────────────────────────

def ingest(company: str, force: bool = False) -> DataInventory:
    """
    Full ingestion pipeline for a company.
    Reads LondonLAB output, chunks, embeds, stores in ChromaDB.
    Returns the DataInventory (includes scenario).
    """
    inventory = scan(company)
    cols      = collection_names(company)

    print(f"\n  Data inventory:\n{inventory.summary()}\n")

    # Check if already ingested (unless force)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if not force:
        existing = [c.name for c in client.list_collections()]
        if cols["target"] in existing:
            target_col = client.get_collection(cols["target"])
            if target_col.count() > 0:
                print(f"  Already ingested ({target_col.count()} chunks in target). Use --force to re-ingest.\n")
                return inventory

    print(f"  Loading embedding model ({EMBED_MODEL})...")
    model = SentenceTransformer(EMBED_MODEL)

    target_col = _get_or_create(client, cols["target"])
    peers_col  = _get_or_create(client, cols["peers"])
    market_col = _get_or_create(client, cols["market"])

    # Clear if force
    if force:
        for col in [target_col, peers_col, market_col]:
            existing_ids = col.get()["ids"]
            if existing_ids:
                col.delete(ids=existing_ids)

    # ── Ingest target files ────────────────────────────────────────────────
    print(f"  Ingesting target files ({len(inventory.target_files)} files)...")
    all_chunks = []
    for f in tqdm(inventory.target_files, desc="  target", leave=False):
        label = str(f.relative_to(SCRAPING_OUTPUT / safe_name(company)))
        all_chunks.extend(chunk_file(f, label))

    # Add metrics as text chunks
    all_chunks.extend(metrics_as_chunks(company))
    upsert(target_col, all_chunks, model)
    print(f"    → {len(all_chunks)} chunks in {cols['target']}")

    # ── Ingest peer files ──────────────────────────────────────────────────
    print(f"  Ingesting peer files ({len(inventory.peer_files)} files)...")
    peer_chunks = []
    for f in tqdm(inventory.peer_files, desc="  peers", leave=False):
        label = str(f.relative_to(MARKET_OUTPUT / safe_name(company)))
        peer_chunks.extend(chunk_file(f, label))
    upsert(peers_col, peer_chunks, model)
    print(f"    → {len(peer_chunks)} chunks in {cols['peers']}")

    # ── Ingest market files ────────────────────────────────────────────────
    print(f"  Ingesting market files ({len(inventory.market_files)} files)...")
    market_chunks = []
    for f in tqdm(inventory.market_files, desc="  market", leave=False):
        label = str(f.relative_to(MARKET_OUTPUT / safe_name(company)))
        market_chunks.extend(chunk_file(f, label))
    upsert(market_col, market_chunks, model)
    print(f"    → {len(market_chunks)} chunks in {cols['market']}")

    total = len(all_chunks) + len(peer_chunks) + len(market_chunks)
    print(f"\n  Done. Total chunks: {total}\n")
    return inventory


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    parser = argparse.ArgumentParser(description="Ingest scraped files into ChromaDB.")
    parser.add_argument("--company", required=True)
    parser.add_argument("--force",   action="store_true", help="Re-ingest even if already present")
    args = parser.parse_args()

    ingest(args.company, force=args.force)
