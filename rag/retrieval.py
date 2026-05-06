"""
Hybrid retrieval: vector search + BM25 + Reciprocal Rank Fusion + source diversity.
Identical architecture to CDD_Project but with dynamic per-company collections.
"""

from __future__ import annotations

import re
from pathlib import Path
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from config import (
    CHROMA_DIR, EMBED_MODEL,
    TOP_K, FINAL_K, RELEVANCE_THRESHOLD, RRF_K, MAX_PER_SOURCE,
    WORKSTREAM_MARKET, WORKSTREAM_VOC, WORKSTREAM_FINANCIAL,
    collection_names,
)

# ─────────────────────────────────────────────
# Module-level singletons (lazy-loaded once)
# ─────────────────────────────────────────────

_embed_model:   SentenceTransformer | None = None
_chroma_client: chromadb.PersistentClient | None = None
_bm25:          dict[str, BM25Okapi] = {}
_all_docs:      dict[str, list[str]] = {}
_all_meta:      dict[str, list[dict]] = {}
_all_ids:       dict[str, list[str]] = {}


def _init():
    global _embed_model, _chroma_client
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL)
    if _chroma_client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def _load_bm25(col_name: str):
    """Build BM25 index for a collection (cached in module state)."""
    _init()
    if col_name in _bm25:
        return
    try:
        col = _chroma_client.get_collection(col_name)
    except Exception:
        _bm25[col_name]     = None
        _all_docs[col_name] = []
        _all_meta[col_name] = []
        _all_ids[col_name]  = []
        return

    result = col.get(include=["documents", "metadatas"])
    docs   = result.get("documents") or []
    meta   = result.get("metadatas") or []
    ids    = result.get("ids") or []

    _all_docs[col_name] = docs
    _all_meta[col_name] = meta
    _all_ids[col_name]  = ids

    tokenized = [re.sub(r"[^\w\s]", "", d.lower()).split() for d in docs]
    _bm25[col_name] = BM25Okapi(tokenized) if tokenized else None


def reload(company: str):
    """Clear cached indexes for a company (call after re-ingest)."""
    cols = collection_names(company)
    for name in cols.values():
        _bm25.pop(name, None)
        _all_docs.pop(name, None)
        _all_meta.pop(name, None)
        _all_ids.pop(name, None)


def _reconstruct_parent(meta: dict) -> str:
    return (meta.get("parent_0") or "") + (meta.get("parent_1") or "") + (meta.get("parent_2") or "")


def _rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def _ensure_diversity(chunks: list[dict], max_per_source: int = MAX_PER_SOURCE, final_k: int = FINAL_K) -> list[dict]:
    """Cap chunks per source, guarantee all unique sources appear, return top final_k."""
    source_counts: dict[str, int] = {}
    primary, overflow = [], []
    for c in chunks:
        src = c["source"]
        if source_counts.get(src, 0) < max_per_source:
            primary.append(c)
            source_counts[src] = source_counts.get(src, 0) + 1
        else:
            overflow.append(c)

    result = primary[:final_k]
    seen   = {c["source"] for c in result}
    for c in overflow:
        if c["source"] not in seen:
            result.append(c)
            seen.add(c["source"])
        if len(result) >= final_k:
            break

    return sorted(result[:final_k], key=lambda x: x["rrf_score"], reverse=True)


def _search_collection(
    query: str,
    col_name: str,
    top_k: int = TOP_K,
    final_k: int = FINAL_K,
    exclude_sources: list[str] | None = None,
) -> list[dict]:
    _init()
    _load_bm25(col_name)

    if not _all_docs.get(col_name):
        return []

    try:
        col = _chroma_client.get_collection(col_name)
    except Exception:
        return []

    # ── Vector search ──────────────────────────────────────────────────────
    qvec = _embed_model.encode([query]).tolist()
    vres = col.query(
        query_embeddings=qvec,
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"],
    )

    vec_ids, vec_docs, vec_meta, vec_dist = (
        vres["ids"][0], vres["documents"][0],
        vres["metadatas"][0], vres["distances"][0],
    )

    # Filter by relevance threshold (cosine similarity = 1 - distance)
    vec_ranked = [
        vid for vid, dist in zip(vec_ids, vec_dist)
        if (1 - dist) >= RELEVANCE_THRESHOLD
    ]

    # ── BM25 keyword search ────────────────────────────────────────────────
    tokens = re.sub(r"[^\w\s]", "", query.lower()).split()
    bm25   = _bm25[col_name]
    bm25_scores  = bm25.get_scores(tokens)
    bm25_ranked  = [
        _all_ids[col_name][i]
        for i in sorted(range(len(bm25_scores)), key=lambda x: -bm25_scores[x])[:top_k]
    ]

    # ── RRF fusion ─────────────────────────────────────────────────────────
    fused = _rrf([vec_ranked, bm25_ranked])

    # Build result dicts
    id_to_meta = dict(zip(_all_ids[col_name], _all_meta[col_name]))
    id_to_doc  = dict(zip(_all_ids[col_name], _all_docs[col_name]))

    candidates = []
    for doc_id, score in sorted(fused.items(), key=lambda x: -x[1])[:top_k * 2]:
        meta = id_to_meta.get(doc_id, {})
        src  = meta.get("source", "")
        if exclude_sources and any(ex.lower() in src.lower() for ex in exclude_sources):
            continue
        candidates.append({
            "id":             doc_id,
            "text":           id_to_doc.get(doc_id, ""),
            "parent_text":    _reconstruct_parent(meta),
            "source":         src,
            "section_header": meta.get("section_header", ""),
            "rrf_score":      score,
            "collection":     col_name,
        })

    return _ensure_diversity(candidates, MAX_PER_SOURCE, final_k)


def retrieve(
    query: str,
    company: str,
    workstream: str,
    exclude_sources: list[str] | None = None,
    final_k: int = FINAL_K,
) -> list[dict]:
    """
    Retrieve relevant chunks for a query.
    Routes to the right collections based on workstream.
    """
    cols = collection_names(company)

    # Collection routing: mirrors CDD_Project logic
    if workstream == WORKSTREAM_MARKET:
        col_list = [cols["market"], cols["peers"]]
    elif workstream == WORKSTREAM_VOC:
        col_list = [cols["target"]]
    elif workstream == WORKSTREAM_FINANCIAL:
        col_list = [cols["target"], cols["market"]]
    else:
        col_list = list(cols.values())

    all_chunks: dict[str, dict] = {}
    for col in col_list:
        for chunk in _search_collection(query, col, TOP_K, final_k, exclude_sources):
            if chunk["id"] not in all_chunks:
                all_chunks[chunk["id"]] = chunk

    combined = list(all_chunks.values())
    combined.sort(key=lambda x: x["rrf_score"], reverse=True)
    return _ensure_diversity(combined, MAX_PER_SOURCE, final_k)


def format_context(chunks: list[dict], compact: bool = False) -> str:
    """Format chunks for the LLM prompt."""
    parts = []
    for i, c in enumerate(chunks):
        text = c["parent_text"] or c["text"]
        limit = (600 if compact else 1400) if i < 3 else (300 if compact else 500)
        parts.append(f"[Source {i+1}] {c['source']}\n{text[:limit]}")
    return "\n\n---\n\n".join(parts)


def source_list(chunks: list[dict]) -> str:
    seen, lines = set(), []
    for i, c in enumerate(chunks):
        if c["source"] not in seen:
            seen.add(c["source"])
            lines.append(f"{i+1}. {c['source']} ({c['collection']})")
    return "\n".join(lines)
