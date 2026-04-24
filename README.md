# AI-Enabled Commercial Due Diligence Pipeline

An agentic research pipeline that automates external company and market research for commercial due diligence (CDD). Given a company name, it scrapes, structures, and validates a full research package ready for RAG ingestion.

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Scraping Agent │    │  Market Agent   │    │  Metrics Agent  │
│                 │    │                 │    │                 │
│ Annual reports  │    │ Competitor ARs  │    │ TAM / SAM / SOM │
│ SEC / CH filings│    │ Industry reports│    │ CAGR            │
│ News articles   │    │ Gov. statistics │    │ Source citations│
│ Registry data   │    │ Industry news   │    │ Data gaps       │
└────────┬────────┘    └────────┬────────┘    └────────┬────────┘
         │                      │                      │
         └──────────────────────┴──────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   Evaluation Layer    │
                    │  Coverage / Content   │
                    │  Metrics quality      │
                    └───────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │     RAG Ingestion     │  ← next phase
                    │  Chunk → Embed → DB  │
                    └───────────────────────┘
```

**Key design principle:** Claude never reads document content. It only orchestrates what to fetch. All content is saved to disk and returned as short confirmation strings. This keeps API costs to ~$0.10–0.30 per company.

## Agents

### 1. Scraping Agent (`scraping_agent/`)
Researches the **company itself**.

- Annual reports (PDF → text extraction)
- SEC EDGAR filings (10-K, 10-Q) — US companies
- Companies House filings — UK companies
- News articles (relevance-filtered)
- Company registry data

Supports both US and UK companies via jurisdiction-specific research checklists.

```bash
python scraping_agent/agent.py --company "Tesco PLC" --country gb
python scraping_agent/agent.py --company "Apple Inc" --ticker AAPL --country us
```

Output: `scraping_agent/output/<company>/`

---

### 2. Market Agent (`market_agent/`)
Researches the **market** the company operates in — entirely separate from company-level research.

- Industry classification (single structured LLM call)
- Competitor annual reports (free market intelligence)
- Third-party industry research reports (PDF)
- Government statistics (ONS for UK, BLS for US)
- Industry Wikipedia page
- Sector news

```bash
python market_agent/market_agent.py --company "Tesco PLC" --country gb
python market_agent/market_agent.py --company "Apple Inc" --ticker AAPL --country us
```

Output: `market_agent/output/<company>/`

---

### 3. Metrics Agent (`metrics_agent/`)
Calculates TAM, SAM, and SOM **without a RAG pipeline** — uses keyword extraction over scraped files, then a single structured Claude call for synthesis.

- Extracts relevant passages using keyword matching (no embeddings needed)
- Produces structured JSON: value, definition, source, confidence, exclusions
- Flags assumptions and data gaps honestly

```bash
python metrics_agent/metrics_agent.py --company "Tesco PLC"
python metrics_agent/metrics_agent.py --company "Apple Inc" --currency USD
```

Output: `metrics_agent/output/<company>_metrics.json`

---

### 4. Evaluation (`evaluation/`)
Three-layer quality gate before RAG ingestion.

| Layer | What it checks | Checks |
|-------|---------------|--------|
| Coverage | Required document types present | 10 |
| Content | CDD data points across all workstreams | 19 |
| Metrics | TAM/SAM/SOM structure and sourcing | 10 |

Workstreams covered: Financial, Market, Competitive, Risk, Governance, ESG.

```bash
python evaluation/evaluate.py --company "Tesco PLC"
```

Verdict: `READY FOR RAG INGESTION` / `NOT READY` / `PARTIAL`

## Setup

### Prerequisites
- Python 3.11+
- conda (recommended)

### Install

```bash
conda create -n due_diligence python=3.11
conda activate due_diligence
pip install -r scraping_agent/requirements.txt
```

### API Keys

Copy the example env file and fill in your keys:

```bash
cp scraping_agent/.env.example scraping_agent/.env
```

```
ANTHROPIC_API_KEY=your_key_here
COMPANIES_HOUSE_API_KEY=your_key_here   # UK companies only
```

- **Anthropic API key**: [console.anthropic.com](https://console.anthropic.com)
- **Companies House API key**: [developer.company-information.service.gov.uk](https://developer.company-information.service.gov.uk) (free)

## Running the Full Pipeline

```bash
# 1. Company research
python scraping_agent/agent.py --company "Tesco PLC" --country gb

# 2. Market intelligence
python market_agent/market_agent.py --company "Tesco PLC" --country gb

# 3. Metrics
python metrics_agent/metrics_agent.py --company "Tesco PLC"

# 4. Evaluate
python evaluation/evaluate.py --company "Tesco PLC"
```

## Estimated Costs (Claude API)

| Agent | Input tokens | Output tokens | Cost |
|-------|-------------|---------------|------|
| Scraping agent | ~8,000 | ~1,200 | ~$0.04 |
| Market agent | ~10,000 | ~1,400 | ~$0.05 |
| Metrics agent | ~21,000 | ~1,900 | ~$0.09 |
| **Total** | | | **~$0.18** |

Costs use Claude Sonnet 4 pricing ($3/M input, $15/M output).

## Output Structure

```
scraping_agent/output/<Company>/
├── <company>_annual_report_<year>.txt
├── sec_filings/clean/          # US: parsed 10-K/10-Q text
├── companies_house_filings/    # UK: filed accounts
├── news/                       # recent news articles
└── registry_info.json

market_agent/output/<Company>/
├── industry_classification.json
├── wikipedia_<industry>.txt
├── government_stats/
├── industry_reports/
├── industry_news/
├── competitors/<name>/
└── manifest.json

metrics_agent/output/
└── <Company>_metrics.json
```

## What's Next

- RAG ingestion layer — chunk, embed, and load files into a vector database
- CDD workstream agents — financial, market, competitive, risk agents that query the RAG
