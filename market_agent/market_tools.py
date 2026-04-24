"""
Market Intelligence tool implementations.

Each function saves content to disk and returns a SHORT summary string.
The LLM orchestrator never sees document content — only confirmations.

Output goes to market_agent/output/<company>/
"""

import os
import re
import json
import time
import requests
import pdfplumber
from pathlib import Path
from bs4 import BeautifulSoup

BASE_OUTPUT_DIR = Path(__file__).parent / "output"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

GOVERNMENT_STATS = {
    "gb": {
        "name": "ONS",
        "retail":     "https://www.ons.gov.uk/businessindustryandtrade/retailindustry/bulletins/retailsales/latest",
        "economy":    "https://www.ons.gov.uk/economy/grossdomesticproductgdp/bulletins/gdpmonthlyestimateuk/latest",
        "consumer":   "https://www.ons.gov.uk/economy/inflationandpriceindices/bulletins/consumerpriceinflation/latest",
    },
    "us": {
        "name": "BLS",
        "retail":     "https://www.bls.gov/iag/tgs/iag44-45.htm",
        "economy":    "https://www.bea.gov/news/glance",
        "consumer":   "https://www.bls.gov/cpi/",
    },
}


# ─────────────────────────────────────────────
# Directory helpers
# ─────────────────────────────────────────────

def _market_dir(company_name: str) -> Path:
    safe = re.sub(r"[^\w\s-]", "", company_name).strip().replace(" ", "_")
    d = BASE_OUTPUT_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_label(label: str) -> str:
    return re.sub(r"[^\w-]", "_", label)[:80]


# ─────────────────────────────────────────────
# Shared fetch helpers (market-dir aware)
# ─────────────────────────────────────────────

def _fetch_pdf(company_name: str, url: str, label: str, subdir: str = "") -> str:
    """Download a PDF, extract text, save to market output dir."""
    market_dir = _market_dir(company_name)
    out_dir = market_dir / subdir if subdir else market_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    safe = _safe_label(label)
    pdf_path = out_dir / f"{safe}.pdf"
    txt_path = out_dir / f"{safe}.txt"

    try:
        resp = requests.get(url, headers=HEADERS, timeout=45, stream=True)
        resp.raise_for_status()

        is_pdf = "pdf" in resp.headers.get("Content-Type", "").lower() or resp.content[:4] == b"%PDF"
        if not is_pdf:
            return f"URL does not appear to be a PDF: {url}"

        with open(pdf_path, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)

        text_pages = []
        with pdfplumber.open(pdf_path) as pdf:
            num_pages = len(pdf.pages)
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text_pages.append(t)

        full_text = "\n\n".join(text_pages)
        txt_path.write_text(f"Source URL: {url}\n\n{full_text}", encoding="utf-8")
        return f"Saved: {safe}.pdf ({num_pages} pages, {len(full_text):,} chars)"
    except Exception as e:
        if pdf_path.exists():
            pdf_path.unlink()
        return f"Failed: {e}"


def _fetch_webpage(company_name: str, url: str, label: str, subdir: str = "") -> str:
    """Fetch a webpage, extract text, save to market output dir."""
    market_dir = _market_dir(company_name)
    out_dir = market_dir / subdir if subdir else market_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    safe = _safe_label(label)
    txt_path = out_dir / f"{safe}.txt"

    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "")
        if "pdf" in content_type.lower() or resp.content[:4] == b"%PDF":
            return _fetch_pdf(company_name, url, label, subdir)

        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()

        main = (
            soup.find("article")
            or soup.find("main")
            or soup.find(attrs={"class": re.compile(r"content|article|body|story", re.I)})
            or soup.body
        )
        text = (main or soup).get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)

        if len(text.split()) < 50:
            return f"Page appears JS-rendered or empty ({len(text.split())} words)."

        txt_path.write_text(f"Source URL: {url}\n\n{text}", encoding="utf-8")
        word_count = len(text.split())
        preview = text[:200].replace("\n", " ")
        return f"Saved: {safe}.txt ({word_count:,} words). Preview: {preview}..."
    except Exception as e:
        return f"Failed: {e}"


def _search(query: str, num_results: int = 10, timelimit: str = None) -> list:
    """Run a DuckDuckGo search. Returns list of {url, title, body}."""
    try:
        from ddgs import DDGS
        kwargs = {"max_results": num_results}
        if timelimit:
            kwargs["timelimit"] = timelimit
        return DDGS().text(query, **kwargs) or []
    except Exception:
        return []


# ─────────────────────────────────────────────
# Tool 1: Industry report search
# ─────────────────────────────────────────────

def search_industry_reports(
    company_name: str,
    industry_label: str,
    search_keywords: list,
    country: str = "us",
) -> str:
    """
    Search for industry research reports and PDFs.
    Targets sector-level documents, not company-specific ones.
    Saves PDFs and extracted text to industry_reports/.
    """
    market_dir = _market_dir(company_name)
    reports_dir = market_dir / "industry_reports"
    reports_dir.mkdir(exist_ok=True)

    kw = " ".join(search_keywords[:2])
    queries = [
        f"{industry_label} market size report {country} filetype:pdf",
        f"{kw} industry analysis report 2024 2025",
        f"{industry_label} market outlook forecast PDF",
    ]

    seen_urls: set = set()
    saved: list = []

    for query in queries:
        results = _search(query, num_results=8, timelimit="y")
        for r in results:
            url = r.get("href", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)

            if url.lower().endswith(".pdf"):
                label = f"industry_report_{_safe_label(r['title'][:50])}"
                result = _fetch_pdf(company_name, url, label, subdir="industry_reports")
                if "Saved:" in result:
                    saved.append(r["title"])
                    if len(saved) >= 3:
                        break
        if len(saved) >= 3:
            break

    if not saved:
        return f"No industry report PDFs found for '{industry_label}'."
    return f"Saved {len(saved)} industry report(s) to industry_reports/: {'; '.join(saved)}"


# ─────────────────────────────────────────────
# Tool 2: Competitor annual report fetcher
# ─────────────────────────────────────────────

def fetch_competitor_annual_report(
    company_name: str,
    competitor_name: str,
    country: str = "us",
) -> str:
    """
    Download a competitor's annual report.
    Competitor annual reports describe the shared market — free market intelligence.
    Saves to competitors/<competitor>/ within the market output dir.
    """
    subdir = f"competitors/{_safe_label(competitor_name)}"

    # Try annualreports.com first (reliable, born-digital PDFs)
    slug = competitor_name.lower().strip().replace(" ", "-").replace("'", "").replace(".", "")
    annualreports_url = f"https://www.annualreports.com/Company/{slug}"

    page_result = _fetch_webpage(company_name, annualreports_url, f"{slug}_profile", subdir)
    if "words" in page_result:
        # Got the profile page — now search for the direct PDF link
        pass

    # Search DuckDuckGo for the PDF directly
    queries = [
        f"{competitor_name} annual report 2024 2025 filetype:pdf",
        f"{competitor_name} annual report financial statements PDF investor relations",
    ]

    for query in queries:
        results = _search(query, num_results=8, timelimit="y")
        for r in results:
            url = r.get("href", "")
            if not url or not url.lower().endswith(".pdf"):
                continue
            # Verify it's actually about the competitor
            combined = (r.get("title", "") + r.get("body", "")).lower()
            if competitor_name.split()[0].lower() not in combined:
                continue

            label = f"{_safe_label(competitor_name[:30])}_annual_report"
            result = _fetch_pdf(company_name, url, label, subdir=subdir)
            if "Saved:" in result:
                return f"Competitor '{competitor_name}': {result}"

    # Fallback: try annualreports.com with exchange prefix patterns
    for exchange in ["lse", "nyse", "nasdaq"]:
        ticker_guess = competitor_name.split()[0].upper()[:5]
        url = f"https://www.annualreports.com/HostedData/AnnualReports/PDF/{exchange}_{ticker_guess}_2024.pdf"
        result = _fetch_pdf(company_name, url, f"{_safe_label(competitor_name)}_ar_2024", subdir=subdir)
        if "Saved:" in result:
            return f"Competitor '{competitor_name}': {result}"

    return f"Could not retrieve annual report for '{competitor_name}'."


# ─────────────────────────────────────────────
# Tool 3: Industry news
# ─────────────────────────────────────────────

def search_industry_news(
    company_name: str,
    industry_label: str,
    search_keywords: list,
    num_articles: int = 10,
) -> str:
    """
    Search for sector-level news — market trends, regulatory changes,
    M&A activity in the industry, macro headwinds.
    Filters to recent articles (past year) and relevant content only.
    Saves to industry_news/.
    """
    market_dir = _market_dir(company_name)
    news_dir = market_dir / "industry_news"
    news_dir.mkdir(exist_ok=True)

    kw = search_keywords[:2]
    queries = [
        f"{industry_label} market trends outlook 2025",
        f"{' '.join(kw)} industry news regulation competitive landscape",
        f"{industry_label} growth challenges disruption 2024 2025",
    ]

    # Keywords that must appear somewhere in title/snippet/url for relevance
    stopwords = {"plc", "inc", "ltd", "the", "and", "of"}
    relevance_terms = [
        w.lower() for w in (industry_label + " " + " ".join(kw)).split()
        if w.lower() not in stopwords and len(w) > 3
    ]

    seen_urls: set = set()
    saved: list = []
    skipped = 0

    for query in queries:
        results = _search(query, num_results=num_articles, timelimit="y")
        for r in results:
            url = r.get("href", "")
            if not url or url in seen_urls or url.lower().endswith(".pdf"):
                continue
            seen_urls.add(url)

            combined = (r.get("title", "") + " " + r.get("body", "") + " " + url).lower()
            if not any(term in combined for term in relevance_terms):
                skipped += 1
                continue

            try:
                resp = requests.get(url, headers=HEADERS, timeout=15)
                if resp.status_code != 200:
                    continue

                soup = BeautifulSoup(resp.text, "lxml")
                for tag in soup(["script", "style", "nav", "footer", "aside"]):
                    tag.decompose()
                main = soup.find("article") or soup.find("main") or soup.body
                text = (main or soup).get_text(separator="\n", strip=True)
                text = re.sub(r"\n{3,}", "\n\n", text)

                if len(text.split()) < 150:
                    continue

                safe_title = _safe_label(r["title"])
                fpath = news_dir / f"{safe_title}.txt"
                fpath.write_text(
                    f"Title: {r['title']}\nURL: {url}\n\n{text}", encoding="utf-8"
                )
                saved.append(r["title"])
                time.sleep(0.3)
                if len(saved) >= num_articles:
                    break
            except Exception:
                continue

        if len(saved) >= num_articles:
            break

    if not saved:
        return f"No industry news found for '{industry_label}' (skipped {skipped} irrelevant)."
    headlines = "\n".join(f"  • {t}" for t in saved)
    return f"Saved {len(saved)} industry news articles (skipped {skipped} irrelevant):\n{headlines}"


# ─────────────────────────────────────────────
# Tool 4: Government statistics
# ─────────────────────────────────────────────

def fetch_government_stats(
    company_name: str,
    stat_type: str,
    country: str = "gb",
) -> str:
    """
    Fetch government statistical bulletins relevant to the industry.
    stat_type: 'retail', 'economy', or 'consumer'
    country: 'gb' (ONS) or 'us' (BLS/BEA)
    Saves to government_stats/.
    """
    stats_map = GOVERNMENT_STATS.get(country, GOVERNMENT_STATS["gb"])
    url = stats_map.get(stat_type)

    if not url:
        return f"No government stats URL configured for {country}/{stat_type}."

    label = f"{stats_map['name']}_{stat_type}_{country}"
    result = _fetch_webpage(company_name, url, label, subdir="government_stats")
    return f"Government stats ({stats_map['name']} / {stat_type}): {result}"


# ─────────────────────────────────────────────
# Tool 5: Industry Wikipedia
# ─────────────────────────────────────────────

def fetch_industry_wikipedia(
    company_name: str,
    industry_label: str,
) -> str:
    """
    Fetch the Wikipedia page for the industry (not the company).
    Provides market definition, history, key players, and structure.
    """
    slug = industry_label.strip().replace(" ", "_")
    url = f"https://en.wikipedia.org/wiki/{slug}"

    result = _fetch_webpage(company_name, url, f"wikipedia_{_safe_label(industry_label)}", subdir="")
    if "words" in result:
        return f"Industry Wikipedia ({industry_label}): {result}"

    # Try alternative slug formats
    for alt in [industry_label.title().replace(" ", "_"), industry_label.split()[0] + "_industry"]:
        url_alt = f"https://en.wikipedia.org/wiki/{alt}"
        result = _fetch_webpage(company_name, url_alt, f"wikipedia_{_safe_label(alt)}", subdir="")
        if "words" in result:
            return f"Industry Wikipedia (alt: {alt}): {result}"

    return f"Could not find Wikipedia page for '{industry_label}'."
