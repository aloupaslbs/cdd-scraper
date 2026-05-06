"""
FastAPI backend for the LondonLAB RAG pipeline.
Drop-in compatible with the CDD_Project frontend (same endpoint shapes).

Usage:
    cd LondonLAB
    uvicorn rag.api:app --reload --port 8000

Endpoints:
    GET  /health
    GET  /status?company=Tesco+PLC
    POST /ingest        { company, country, force }
    POST /query         { company, workstream, question, scenario }
    POST /report        { company, target_name, workstreams, scenario }
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import SUPPORTED_WORKSTREAMS, safe_name
from ingest import ingest, scan
from retrieval import reload
from generate import generate

app = FastAPI(title="LondonLAB CDD RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Request / response models
# ─────────────────────────────────────────────

class IngestRequest(BaseModel):
    company: str
    country: str = "us"
    force:   bool = False

class QueryRequest(BaseModel):
    company:    str
    workstream: str
    question:   str
    scenario:   Optional[str] = None

class QueryResponse(BaseModel):
    company:          str
    workstream:       str
    scenario:         str
    confidence:       str
    answer:           str
    num_chunks_used:  int
    model_used:       str
    sources:          list[dict]

class ReportRequest(BaseModel):
    company:      str
    target_name:  Optional[str] = None
    workstreams:  Optional[list[str]] = None
    scenario:     Optional[str] = None

class StatusResponse(BaseModel):
    company:              str
    scenario:             str
    has_annual_report:    bool
    has_official_filings: bool
    has_competitors:      bool
    has_industry_reports: bool
    has_metrics:          bool
    target_file_count:    int
    peer_file_count:      int
    market_file_count:    int


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "LondonLAB CDD RAG API"}


@app.get("/status", response_model=StatusResponse)
def status(company: str):
    inv = scan(company)
    return StatusResponse(
        company=company,
        scenario=inv.scenario,
        has_annual_report=inv.has_annual_report,
        has_official_filings=inv.has_official_filings,
        has_competitors=inv.has_competitors,
        has_industry_reports=inv.has_industry_reports,
        has_metrics=inv.has_metrics,
        target_file_count=len(inv.target_files),
        peer_file_count=len(inv.peer_files),
        market_file_count=len(inv.market_files),
    )


@app.post("/ingest")
def ingest_endpoint(req: IngestRequest, background_tasks: BackgroundTasks):
    """Trigger ingestion. Runs in background so the request returns immediately."""
    def _run():
        ingest(req.company, force=req.force)
        reload(req.company)

    background_tasks.add_task(_run)
    return {"status": "ingestion started", "company": req.company}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if req.workstream not in SUPPORTED_WORKSTREAMS:
        raise HTTPException(
            status_code=400,
            detail=f"workstream must be one of {SUPPORTED_WORKSTREAMS}",
        )

    result = generate(
        company=req.company,
        workstream=req.workstream,
        question=req.question,
        scenario=req.scenario,
    )

    return QueryResponse(
        company=req.company,
        workstream=result.workstream,
        scenario=result.scenario,
        confidence=result.confidence,
        answer=result.answer,
        num_chunks_used=result.num_chunks_used,
        model_used=result.model_used,
        sources=[
            {
                "source":     c["source"],
                "collection": c["collection"],
                "section":    c["section_header"],
                "score":      round(c["rrf_score"], 4),
            }
            for c in result.sources
        ],
    )


@app.post("/report")
def report(req: ReportRequest):
    """
    Generate answers for all workstreams and return as JSON.
    (PDF generation can be added later by wiring in CDD_Project's pdf_report.py)
    """
    workstreams = req.workstreams or SUPPORTED_WORKSTREAMS
    inventory   = scan(req.company)
    results     = []

    for ws in workstreams:
        from pipeline import DEFAULT_QUESTIONS
        result = generate(
            company=req.company,
            workstream=ws,
            question=DEFAULT_QUESTIONS.get(ws, ""),
            scenario=req.scenario,
            inventory=inventory,
        )
        results.append({
            "workstream": result.workstream,
            "scenario":   result.scenario,
            "confidence": result.confidence,
            "answer":     result.answer,
            "model_used": result.model_used,
        })

    return {
        "company":    req.company,
        "target_name": req.target_name or req.company,
        "scenario":   results[0]["scenario"] if results else "unknown",
        "workstreams": results,
    }
