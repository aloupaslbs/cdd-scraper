"""
Scraping tool implementations.

Each function saves content directly to disk and returns a SHORT summary string.
The LLM orchestrator never sees full document content — only these short confirmations.
This keeps token usage minimal (~$0.05/company instead of $1.50+).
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


def _company_dir(company_name: str) -> Path:
    safe = re.sub(r"[^\w\s-]", "", company_name).strip().replace(" ", "_")
    d = BASE_OUTPUT_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_label(label: str) -> str:
    return re.sub(r"[^\w-]", "_", label)[:80]


# ─────────────────────────────────────────────
# Tool 1: Web search (DuckDuckGo, no API key)
# ─────────────────────────────────────────────

def search_web(company_name: str, query: str, num_results: int = 10) -> str:
    """
    Search the web. Returns a JSON list of {url, title, snippet}.
    The LLM uses this to decide which URLs to fetch — it never sees the page content here.
    """
    try:
        from ddgs import DDGS
        full_query = f"{company_name} {query}"
        results = DDGS().text(full_query, max_results=num_results)
        out = [
            {
                "url": r["href"],
                "title": r["title"],
                "snippet": r["body"][:250],
            }
            for r in results
        ]
        if not out:
            return "Search returned no results."
        return json.dumps(out, indent=2)
    except Exception as e:
        return f"Search failed: {e}"


# ─────────────────────────────────────────────
# Tool 2: PDF fetcher
# ─────────────────────────────────────────────

def fetch_pdf(company_name: str, url: str, label: str) -> str:
    """
    Download a PDF, extract its text, save both to disk.
    Returns a short confirmation — never the content itself.
    """
    company_dir = _company_dir(company_name)
    safe = _safe_label(label)
    pdf_path = company_dir / f"{safe}.pdf"
    txt_path = company_dir / f"{safe}.txt"

    try:
        resp = requests.get(url, headers=HEADERS, timeout=45, stream=True)
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "")
        if "pdf" not in content_type.lower() and not url.lower().endswith(".pdf"):
            # Still try — some servers lie about content-type
            pass

        with open(pdf_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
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

        return (
            f"Saved: {safe}.pdf ({num_pages} pages, {len(full_text):,} chars). "
            f"Text extracted to {safe}.txt"
        )
    except Exception as e:
        # Clean up partial download
        if pdf_path.exists():
            pdf_path.unlink()
        return f"Failed to fetch PDF from {url}: {e}"


# ─────────────────────────────────────────────
# Tool 3: Webpage fetcher
# ─────────────────────────────────────────────

def fetch_webpage(company_name: str, url: str, label: str) -> str:
    """
    Fetch a webpage, extract readable text, save to disk.
    Auto-detects PDFs by content-type and routes to fetch_pdf instead.
    Returns a short preview — never the full content.
    """
    company_dir = _company_dir(company_name)
    safe = _safe_label(label)
    txt_path = company_dir / f"{safe}.txt"

    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()

        # Detect PDF by content-type or magic bytes — route to proper extractor
        content_type = resp.headers.get("Content-Type", "")
        is_pdf = "pdf" in content_type.lower() or resp.content[:4] == b"%PDF"
        if is_pdf:
            return fetch_pdf(company_name, url, label)

        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()

        # Prefer semantic content containers
        main = (
            soup.find("article")
            or soup.find("main")
            or soup.find(attrs={"class": re.compile(r"content|article|post|body|story", re.I)})
            or soup.body
        )
        text = (main or soup).get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)

        if len(text.split()) < 50:
            return f"Page at {url} appears JS-rendered or empty ({len(text.split())} words). Try a different URL."

        txt_path.write_text(f"Source URL: {url}\n\n{text}", encoding="utf-8")

        word_count = len(text.split())
        preview = text[:300].replace("\n", " ")
        return f"Saved: {safe}.txt ({word_count:,} words). Preview: {preview}..."
    except Exception as e:
        return f"Failed to fetch {url}: {e}"


# ─────────────────────────────────────────────
# Tool 4: SEC EDGAR (US-listed companies)
# ─────────────────────────────────────────────

def _parse_sgml_submission(sgml_path: Path, target_types: set) -> list[dict]:
    """
    Parse a SEC full-submission.txt SGML bundle.
    Extracts only the documents whose <TYPE> is in target_types (e.g. {'10-K', '10-Q'}).
    Returns a list of dicts: {type, filename, text}.
    """
    raw = sgml_path.read_text(encoding="utf-8", errors="replace")

    # Split on SGML document boundaries
    doc_chunks = re.split(r"<DOCUMENT>", raw, flags=re.IGNORECASE)[1:]

    extracted = []
    for chunk in doc_chunks:
        type_match = re.search(r"<TYPE>\s*(.+)", chunk, re.IGNORECASE)
        if not type_match:
            continue
        doc_type = type_match.group(1).strip()
        if doc_type not in target_types:
            continue

        filename_match = re.search(r"<FILENAME>\s*(.+)", chunk, re.IGNORECASE)
        filename = filename_match.group(1).strip() if filename_match else doc_type

        text_match = re.search(r"<TEXT>(.*?)(?:</TEXT>|</DOCUMENT>)", chunk, re.IGNORECASE | re.DOTALL)
        if not text_match:
            continue
        raw_text = text_match.group(1).strip()

        # Strip HTML tags if present
        if re.search(r"<html|<HTML|<!DOCTYPE", raw_text[:500]):
            soup = BeautifulSoup(raw_text, "lxml")
            for tag in soup(["script", "style", "ix:header", "ix:nonnumeric"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
        else:
            text = raw_text

        # Collapse excessive whitespace
        text = re.sub(r"\n{4,}", "\n\n\n", text)
        text = re.sub(r" {4,}", "   ", text)

        extracted.append({"type": doc_type, "filename": filename, "text": text})

    return extracted


def search_sec_edgar(company_name: str, ticker: str, filing_types: list = None) -> str:
    """
    Download official SEC filings, then parse the SGML bundles into clean text files.
    Each filing becomes a single readable .txt file — no SGML, no XBRL, no exhibits.
    """
    if filing_types is None:
        filing_types = ["10-K", "10-Q"]

    company_dir = _company_dir(company_name)
    sec_dir = company_dir / "sec_filings"
    sec_raw_dir = sec_dir / "raw"
    sec_clean_dir = sec_dir / "clean"
    sec_raw_dir.mkdir(parents=True, exist_ok=True)
    sec_clean_dir.mkdir(parents=True, exist_ok=True)

    target_types = set(filing_types)

    try:
        from sec_edgar_downloader import Downloader

        dl = Downloader(company_name, "research@duediligence.com", str(sec_raw_dir))
        downloaded = []
        failed = []

        for filing_type in filing_types:
            try:
                dl.get(filing_type, ticker.upper(), limit=2)
                downloaded.append(filing_type)
            except Exception as e:
                failed.append(f"{filing_type}({e})")

        # Parse every downloaded SGML bundle into clean text
        sgml_files = list(sec_raw_dir.rglob("full-submission.txt"))
        clean_files = []

        for sgml_path in sgml_files:
            # Derive a label from the accession number folder
            accession = sgml_path.parent.name  # e.g. 0000320193-24-000123
            docs = _parse_sgml_submission(sgml_path, target_types)

            for doc in docs:
                safe_type = doc["type"].replace("/", "_").replace(" ", "_")
                out_path = sec_clean_dir / f"{ticker.upper()}_{safe_type}_{accession}.txt"
                out_path.write_text(
                    f"Filing type: {doc['type']}\n"
                    f"Accession: {accession}\n"
                    f"Ticker: {ticker.upper()}\n\n"
                    f"{doc['text']}",
                    encoding="utf-8",
                )
                clean_files.append(out_path.name)

        status = f"Downloaded: {', '.join(downloaded)}" if downloaded else "None downloaded"
        if failed:
            status += f". Failed: {', '.join(failed)}"

        if clean_files:
            sizes = [f"{Path(sec_clean_dir / f).stat().st_size / 1024:.0f}KB" for f in clean_files]
            files_summary = ", ".join(f"{n} ({s})" for n, s in zip(clean_files, sizes))
            return (
                f"SEC EDGAR for {ticker.upper()}: {status}. "
                f"Parsed {len(clean_files)} clean filing(s) to sec_filings/clean/: {files_summary}"
            )
        else:
            return f"SEC EDGAR for {ticker.upper()}: {status}. No matching documents found in SGML bundles."

    except Exception as e:
        return f"SEC EDGAR failed for {ticker}: {e}"


# ─────────────────────────────────────────────
# Tool 5: News scraper
# ─────────────────────────────────────────────

def _is_relevant(company_name: str, title: str, url: str, snippet: str) -> bool:
    """
    Check that a search result is actually about the company,
    not a false positive (e.g. gaming forums, unrelated Wikipedia pages).
    Requires at least one word from the company name to appear in title or snippet.
    """
    # Build keywords from company name, ignoring generic words
    stopwords = {"plc", "inc", "ltd", "llc", "corp", "the", "and", "of", "group"}
    keywords = [w.lower() for w in company_name.split() if w.lower() not in stopwords]
    if not keywords:
        return True  # Nothing to filter on — let it through

    combined = (title + " " + snippet + " " + url).lower()
    return any(kw in combined for kw in keywords)


def search_news(company_name: str, num_articles: int = 12) -> str:
    """
    Search multiple news queries, fetch article text, save to disk.
    Filters results to ensure they are actually about the company.
    Returns a list of saved article headlines — never the article content.
    """
    company_dir = _company_dir(company_name)
    news_dir = company_dir / "news"
    news_dir.mkdir(exist_ok=True)

    queries = [
        f"{company_name} financial results earnings revenue",
        f"{company_name} strategy market competition",
        f"{company_name} news 2024 2025",
    ]

    try:
        from ddgs import DDGS

        seen_urls = set()
        saved_articles = []
        skipped_irrelevant = 0
        per_query = max(2, num_articles // len(queries))

        for query in queries:
            try:
                results = DDGS().text(query, max_results=per_query + 5)
            except Exception:
                continue

            for r in results:
                url = r["href"]
                if url in seen_urls or url.lower().endswith(".pdf"):
                    continue
                seen_urls.add(url)

                # Relevance gate — skip results that don't mention the company
                if not _is_relevant(company_name, r["title"], url, r.get("body", "")):
                    skipped_irrelevant += 1
                    continue

                try:
                    resp = requests.get(url, headers=HEADERS, timeout=15)
                    if resp.status_code != 200:
                        continue

                    soup = BeautifulSoup(resp.text, "lxml")
                    for tag in soup(["script", "style", "nav", "footer", "aside"]):
                        tag.decompose()

                    main = (
                        soup.find("article")
                        or soup.find("main")
                        or soup.body
                    )
                    text = (main or soup).get_text(separator="\n", strip=True)
                    text = re.sub(r"\n{3,}", "\n\n", text)

                    if len(text.split()) < 100:
                        continue

                    safe_title = _safe_label(r["title"])
                    fpath = news_dir / f"{safe_title}.txt"
                    fpath.write_text(
                        f"Title: {r['title']}\nURL: {url}\n\n{text}",
                        encoding="utf-8",
                    )
                    saved_articles.append(r["title"])
                    time.sleep(0.3)

                    if len(saved_articles) >= num_articles:
                        break
                except Exception:
                    continue

            if len(saved_articles) >= num_articles:
                break

        if not saved_articles:
            return f"No relevant news articles found for '{company_name}' (skipped {skipped_irrelevant} irrelevant results)."

        headlines = "\n".join(f"  • {t}" for t in saved_articles)
        return (
            f"Saved {len(saved_articles)} news articles to news/ "
            f"(skipped {skipped_irrelevant} irrelevant):\n{headlines}"
        )
    except Exception as e:
        return f"News scraping failed: {e}"


# ─────────────────────────────────────────────
# Tool 6: Company registry (OpenCorporates)
# ─────────────────────────────────────────────

def lookup_company_registry(company_name: str, country: str = "us") -> str:
    """
    Look up company registration data.
    - US: SEC EDGAR company search (free, no key needed)
    - GB: Companies House API (free, no key needed for basic search)
    - Others: falls back to SEC EDGAR full-text search
    Saves JSON to disk and returns a short summary.
    """
    company_dir = _company_dir(company_name)
    out_path = company_dir / "registry_info.json"

    try:
        if country == "gb":
            return _lookup_companies_house(company_name, out_path)
        else:
            return _lookup_sec_edgar_company(company_name, out_path)
    except Exception as e:
        return f"Registry lookup failed: {e}"


def _lookup_sec_edgar_company(company_name: str, out_path: Path) -> str:
    """SEC EDGAR company search — free, no authentication required."""
    params = {"q": f'"{company_name}"', "dateRange": "custom", "startdt": "2020-01-01"}
    resp = requests.get(
        "https://efts.sec.gov/LATEST/search-index?q=%22"
        + requests.utils.quote(company_name)
        + "%22&dateRange=custom&startdt=2020-01-01&forms=10-K",
        headers={**HEADERS, "Accept": "application/json"},
        timeout=15,
    )

    # Also hit the company search endpoint
    search_resp = requests.get(
        "https://www.sec.gov/cgi-bin/browse-edgar"
        f"?company={requests.utils.quote(company_name)}&CIK=&type=10-K&dateb=&owner=include&count=5&search_text=&action=getcompany",
        headers=HEADERS,
        timeout=15,
    )

    soup = BeautifulSoup(search_resp.text, "lxml")
    rows = soup.select("table.tableFile2 tr")[1:6]

    results = []
    for row in rows:
        cols = row.find_all("td")
        if len(cols) >= 4:
            results.append({
                "name": cols[1].get_text(strip=True),
                "cik": cols[0].get_text(strip=True),
                "state": cols[2].get_text(strip=True),
                "sic": cols[3].get_text(strip=True),
                "source": "SEC EDGAR",
            })

    if not results:
        return f"No SEC EDGAR results found for '{company_name}'."

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    top = results[0]
    return (
        f"SEC EDGAR registry saved ({len(results)} matches). "
        f"Top match: {top['name']} | CIK: {top['cik']} | State: {top['state']}"
    )


def _lookup_companies_house(company_name: str, out_path: Path) -> str:
    """Companies House (UK) company search — requires API key."""
    api_key = os.getenv("COMPANIES_HOUSE_API_KEY", "").strip()
    if not api_key:
        return "COMPANIES_HOUSE_API_KEY not set — cannot query Companies House registry."

    resp = requests.get(
        "https://api.company-information.service.gov.uk/search/companies",
        params={"q": company_name, "items_per_page": 5},
        auth=(api_key, ""),
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()

    items = data.get("items", [])[:5]
    if not items:
        return f"No Companies House results for '{company_name}'."

    results = [
        {
            "name": c.get("title"),
            "company_number": c.get("company_number"),
            "company_type": c.get("company_type"),
            "date_of_creation": c.get("date_of_creation"),
            "company_status": c.get("company_status"),
            "registered_office": c.get("registered_office_address", {}),
            "source": "Companies House (UK)",
        }
        for c in items
    ]

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    top = results[0]
    return (
        f"Companies House registry saved ({len(results)} matches). "
        f"Top match: {top['name']} | #{top['company_number']} | "
        f"Incorporated: {top['date_of_creation']} | Status: {top['company_status']}"
    )


# ─────────────────────────────────────────────
# Tool 7: Companies House filings (UK)
# ─────────────────────────────────────────────

def fetch_companies_house_filings(company_name: str, company_number: str = None, max_filings: int = 3) -> str:
    """
    Download filed annual accounts from Companies House (UK equivalent of SEC EDGAR).
    Requires COMPANIES_HOUSE_API_KEY in .env — free registration at developer.companieshouse.gov.uk.
    Saves PDFs and extracted text to disk. Returns a short confirmation.
    """
    api_key = os.getenv("COMPANIES_HOUSE_API_KEY", "").strip()
    if not api_key:
        return (
            "COMPANIES_HOUSE_API_KEY not set. "
            "Register free at developer.companieshouse.gov.uk, then add the key to .env."
        )

    auth = (api_key, "")  # Basic auth: API key as username, empty password
    company_dir = _company_dir(company_name)
    ch_dir = company_dir / "companies_house_filings"
    ch_dir.mkdir(exist_ok=True)

    try:
        # Step 1: Resolve company number if not supplied
        if not company_number:
            resp = requests.get(
                "https://api.company-information.service.gov.uk/search/companies",
                params={"q": company_name, "items_per_page": 5},
                auth=auth,
                timeout=15,
            )
            resp.raise_for_status()
            items = resp.json().get("items", [])
            if not items:
                return f"No Companies House match found for '{company_name}'."
            company_number = items[0]["company_number"]
            display_name = items[0]["title"]
        else:
            display_name = company_name

        # Step 2: Get filing history, filtered to accounts
        resp = requests.get(
            f"https://api.company-information.service.gov.uk/company/{company_number}/filing-history",
            params={"category": "accounts", "items_per_page": max_filings + 2},
            auth=auth,
            timeout=15,
        )
        resp.raise_for_status()
        filings = resp.json().get("items", [])

        if not filings:
            return f"No account filings found for {display_name} ({company_number})."

        saved = []
        for filing in filings[:max_filings]:
            filing_type = filing.get("type", "accounts")
            filing_date = filing.get("date", "unknown")
            doc_metadata_url = filing.get("links", {}).get("document_metadata")

            if not doc_metadata_url:
                continue

            # Step 3: Get document metadata to find download URL
            meta_resp = requests.get(doc_metadata_url, auth=auth, timeout=15)
            if meta_resp.status_code != 200:
                continue

            doc_url = meta_resp.json().get("links", {}).get("document")
            if not doc_url:
                continue

            # Step 4: Download the PDF
            safe = _safe_label(f"ch_{filing_type}_{filing_date}")
            pdf_path = ch_dir / f"{safe}.pdf"
            txt_path = ch_dir / f"{safe}.txt"

            # doc_url from the API already includes /content — do not append it again
            pdf_resp = requests.get(
                doc_url,
                auth=auth,
                headers={**HEADERS, "Accept": "application/pdf"},
                timeout=60,
                stream=True,
            )
            if pdf_resp.status_code != 200:
                continue

            with open(pdf_path, "wb") as f:
                for chunk in pdf_resp.iter_content(8192):
                    f.write(chunk)

            # Step 5: Extract text with pdfplumber
            try:
                text_pages = []
                with pdfplumber.open(pdf_path) as pdf:
                    num_pages = len(pdf.pages)
                    for page in pdf.pages:
                        t = page.extract_text()
                        if t:
                            text_pages.append(t)

                full_text = "\n\n".join(text_pages)
                txt_path.write_text(
                    f"Source: Companies House\nType: {filing_type}\n"
                    f"Date: {filing_date}\nCompany: {display_name} ({company_number})\n\n"
                    f"{full_text}",
                    encoding="utf-8",
                )
                saved.append(f"{filing_type} ({filing_date}, {num_pages}pp, {len(full_text):,} chars)")
            except Exception:
                # Keep the raw PDF even if text extraction fails (e.g. scanned/image PDF)
                saved.append(f"{filing_type} ({filing_date}, PDF saved — text extraction failed)")

        if not saved:
            return f"Companies House: found {len(filings)} filings but downloads failed for {display_name}."

        return (
            f"Companies House filings saved for {display_name} ({company_number}) "
            f"to companies_house_filings/: {'; '.join(saved)}"
        )

    except Exception as e:
        return f"Companies House filings failed: {e}"
