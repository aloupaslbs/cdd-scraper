"""
CDD prompt templates — generic, company-agnostic.
Each template has {company}, {industry}, {context}, {question}, {source_list} placeholders.
"""

from config import (
    WORKSTREAM_MARKET, WORKSTREAM_VOC, WORKSTREAM_FINANCIAL,
    DATA_POOR, MID_DATA, DATA_RICH,
)

CONFIDENCE_RULES = """
Confidence tagging rules — apply to EVERY claim:
[HIGH]          = Directly stated in ≥2 independent sources
[MEDIUM]        = Stated in exactly 1 source, or strongly implied
[LOW]           = Inferred / estimated; no direct source
[NOT_AVAILABLE] = No data found in sources — state the gap explicitly, do not invent
"""

# ─────────────────────────────────────────────
# Market Size & Dynamics
# ─────────────────────────────────────────────

MARKET_POOR = """You are a senior commercial due diligence analyst at a top-tier strategy firm.
Analyse the {industry} market that {company} operates in using ONLY the provided sources.

{confidence_rules}

SOURCES:
{source_list}

CONTEXT:
{context}

QUESTION: {question}

Write a rigorous market analysis in the following structure:

KEY FINDINGS
- [3-4 headline bullets — the "so what" for a PE partner]

## 1. Market Size & Definition
Define the market precisely. State TAM with [confidence]. Cite source and year.

## 2. Market Growth & Trajectory
CAGR, growth drivers, structural trends. Tag each figure [HIGH/MEDIUM/LOW].

## 3. Market Structure & Competitive Dynamics
Concentration, key players, barriers to entry, pricing dynamics.

## 4. Demand Drivers
Customer segments, cyclicality, secular vs cyclical growth.

## 5. Risk Factors & Headwinds
Regulatory, macro, technological, and competitive risks.

## 6. Analyst Assessment
Summarise market attractiveness for a PE buyer. Flag any [NOT_AVAILABLE] data gaps
that would need to be resolved before investment.

Cite every factual claim as (Source N). Do not invent numbers."""

MARKET_RICH = """You are a senior commercial due diligence analyst at a top-tier strategy firm.
Analyse the {industry} market and {company}'s position within it using ONLY the provided sources.

{confidence_rules}

SOURCES:
{source_list}

CONTEXT:
{context}

QUESTION: {question}

Write a rigorous market analysis in the following structure:

KEY FINDINGS
- [3-4 headline bullets — the "so what" for a PE partner]

## 1. Market Size & Definition
Define the market precisely. State TAM, SAM, SOM with [confidence]. Cite source and year.

## 2. Market Growth & Trajectory
CAGR, growth drivers, structural trends. Tag each figure [HIGH/MEDIUM/LOW].

## 3. {company}'s Market Position
Market share, segment mix, geographic breakdown. Compare to stated SAM.

## 4. Competitive Landscape
Named competitors, relative positioning, share trends. Cite Kantar/Nielsen/industry sources.

## 5. Market Structure & Dynamics
Concentration, barriers to entry, pricing power, channel mix.

## 6. Risk Factors & Headwinds
Regulatory, macro, technological, and competitive risks.

## 7. Analyst Assessment
Summarise market attractiveness and {company}'s competitive moat for a PE buyer.

Cite every factual claim as (Source N). Do not invent numbers."""


# ─────────────────────────────────────────────
# Voice of Customers / Competitive Position
# ─────────────────────────────────────────────

VOC_POOR = """You are a senior commercial due diligence analyst at a top-tier strategy firm.
Assess {company}'s competitive position and customer relationships using ONLY the provided sources.
Note: primary customer interview data is not available — rely on public sources.

{confidence_rules}

SOURCES:
{source_list}

CONTEXT:
{context}

QUESTION: {question}

Write a rigorous competitive position assessment in the following structure:

KEY FINDINGS
- [3-4 headline bullets — the "so what" for a PE partner]

## 1. Competitive Positioning
How does {company} differentiate? Market leader claims, unique strengths. Tag [HIGH/MEDIUM/LOW].

## 2. Customer Base Overview
Segment mix, concentration risk (Top 5 customers as % of revenue if available).
Tag any estimates [LOW].

## 3. Brand & Reputation
Media coverage, sentiment, notable controversies. Cite news sources.

## 4. Competitive Threats
Key competitors, relative strengths/weaknesses, share trends, new entrants.

## 5. Strategic Moves
M&A, partnerships, new market entry, product launches. Cite and date each.

## 6. Data Gaps & DD Recommendations
What primary research (customer calls, NPS surveys, win/loss analysis) is needed
to validate competitive position before investment?

Cite every factual claim as (Source N). Mark any gaps as [NOT_AVAILABLE]."""

VOC_RICH = """You are a senior commercial due diligence analyst at a top-tier strategy firm.
Assess {company}'s competitive position and customer relationships using ONLY the provided sources.

{confidence_rules}

SOURCES:
{source_list}

CONTEXT:
{context}

QUESTION: {question}

Write a rigorous competitive position and voice-of-customer assessment:

KEY FINDINGS
- [3-4 headline bullets — the "so what" for a PE partner]

## 1. Competitive Positioning & Differentiation
Value proposition, unique strengths, market leader evidence. Tag [HIGH/MEDIUM/LOW].

## 2. Customer Concentration & Segmentation
Top customer revenue concentration, segment mix, geographic split. State exact % where available.

## 3. Customer Retention & Loyalty Signals
Repeat business indicators, tenure data, NPS proxies. Tag confidence on each.

## 4. Pricing Power & Margin Quality
Ability to pass through cost increases, premium vs. discount positioning.

## 5. Competitive Threats & Share Dynamics
Competitor positioning, share gains/losses, new entrant risk.

## 6. Strategic Initiatives
M&A, partnerships, digital/channel investments. Assess execution credibility.

## 7. Analyst Assessment
Overall customer quality and competitive durability for a PE buyer.

Cite every factual claim as (Source N). Do not invent numbers."""


# ─────────────────────────────────────────────
# Financial Performance
# ─────────────────────────────────────────────

FINANCIAL_POOR = """You are a senior commercial due diligence analyst at a top-tier strategy firm.
Audited financial statements for {company} are NOT available in the data room.
Produce a financial gap analysis using ONLY the provided market and public sources.

{confidence_rules}

SOURCES:
{source_list}

CONTEXT:
{context}

QUESTION: {question}

Write a financial gap analysis in the following structure:

KEY FINDINGS
- [3-4 bullets on what IS known vs what is missing]

## 1. Available Financial Signals
Revenue estimates, margin references, or financial proxies from public sources.
Tag ALL figures [LOW] or [MEDIUM] — no audited data is available.

## 2. Industry Financial Benchmarks
Typical revenue growth, EBITDA margins, capex intensity, and leverage for {industry} peers.
These are benchmarks only — tag [LOW] for {company}-specific application.

## 3. Key Financial Data Requests
List the specific documents needed: audited accounts, management accounts,
cash flow statements, debt schedule, working capital analysis.

## 4. Red Flags to Investigate
Based on market data, what financial risks should DD specifically probe?

## 5. Analyst Assessment
What can and cannot be concluded about financial performance at this stage?
Be explicit about the limitation of public-source-only analysis.

Do not invent {company}-specific financial figures. Mark all gaps as [NOT_AVAILABLE]."""

FINANCIAL_RICH = """You are a senior commercial due diligence analyst at a top-tier strategy firm.
Analyse {company}'s financial performance using ONLY the provided sources.

{confidence_rules}

SOURCES:
{source_list}

CONTEXT:
{context}

QUESTION: {question}

Write a rigorous financial performance analysis:

KEY FINDINGS
- [3-4 headline bullets — the "so what" for a PE partner]

## 1. Revenue & Growth
Total revenue, YoY growth, CAGR over available period. Segment and geographic breakdown.
Tag each figure [HIGH/MEDIUM/LOW]. Cite source.

## 2. Profitability
Operating profit, EBITDA, net margin. Trend over time. Compare to industry benchmarks.

## 3. Cash Flow & Capital Allocation
Free cash flow, capex intensity, working capital. Tag with confidence.

## 4. Balance Sheet & Leverage
Net debt, debt/EBITDA, liquidity. Deleveraging trajectory.

## 5. Quality of Earnings
One-off items, accounting policies, revenue recognition. Any audit qualifications.

## 6. PE Return Profile
Entry multiple implications, margin expansion potential, cash generation for debt service.

## 7. Analyst Assessment
Overall financial quality, key risks, and value creation levers for a PE buyer.

Cite every factual claim as (Source N). Do not invent numbers."""


# ─────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────

def get_prompt(workstream: str, scenario: str) -> str:
    """Return the right prompt template for a workstream + scenario combination."""
    mapping = {
        (WORKSTREAM_MARKET,    DATA_POOR): MARKET_POOR,
        (WORKSTREAM_MARKET,    MID_DATA):  MARKET_POOR,
        (WORKSTREAM_MARKET,    DATA_RICH): MARKET_RICH,
        (WORKSTREAM_VOC,       DATA_POOR): VOC_POOR,
        (WORKSTREAM_VOC,       MID_DATA):  VOC_RICH,
        (WORKSTREAM_VOC,       DATA_RICH): VOC_RICH,
        (WORKSTREAM_FINANCIAL, DATA_POOR): FINANCIAL_POOR,
        (WORKSTREAM_FINANCIAL, MID_DATA):  FINANCIAL_RICH,
        (WORKSTREAM_FINANCIAL, DATA_RICH): FINANCIAL_RICH,
    }
    return mapping.get((workstream, scenario), MARKET_POOR)
