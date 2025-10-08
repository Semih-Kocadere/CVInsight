from langchain.tools import tool
from serpapi import GoogleSearch
from config import SERPAPI_KEY as api_key

_JOB_SITES = [
    # Global job boards
    "site:linkedin.com/jobs",
    "site:boards.greenhouse.io",
    "site:jobs.lever.co",
    "site:lever.co",
    "site:wellfound.com",
    "site:stackoverflow.com/jobs",
    "site:indeed.com",
    "site:angel.co",

    # Türkiye odaklı siteler
    "site:kariyer.net",
    "site:yenibiris.com",
    "site:isbul.net",
    "site:iskur.gov.tr",
    "site:secretcv.com",
    "site:eleman.net",
    "site:jooble.org",
    "site:jobnak.com",
    "site:prokariyer.com",
    "site:ik.yenibiris.com",
    "site:isbul.com.tr"
]

def _build_query(q: str) -> str:
    base = (q or "").strip()
    if not base:
        return ""
    sites = " OR ".join(_JOB_SITES)
    return f"({base}) ({sites})"

@tool("search_jobs", return_direct=True)
def search_jobs(query: str) -> str:
    """Search tech job postings. Input: job title + optional location + optional count (e.g., 'Data Scientist 3')."""
    q = _build_query(query)
    if not q:
        return "⚠️ Please provide a valid job title or interest."

    # Kullanıcıdan istenen adet
    import re
    max_results = 8
    m_count = re.search(r"\b(\d{1,3})\b", query)
    if m_count:
        max_results = int(m_count.group(1))
        if max_results < 1:
            max_results = 1
        elif max_results > 50:
            max_results = 50

    search = GoogleSearch({
        "q": q,
        "num": max_results,
        "api_key": api_key
    })
    results = search.get_dict()
    out = []

    for r in results.get("organic_results", []):
        title = r.get("title", "").strip()
        link = (r.get("link") or r.get("cached_page_link") or "").strip()
        if not title or not link:
            continue
        if any(s.replace("site:", "").split("/")[0] in link for s in _JOB_SITES):
            out.append(f"{title} - {link}")

    return "\n".join(out[:max_results]) if out else "No jobs found."

