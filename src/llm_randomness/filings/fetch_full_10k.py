"""Fetch the FULL TEXT of every S&P 500 firm's fiscal-year-2025 10-K.

Design goals (this replaces the earlier, buggy Item-1A-section extractor):
  * Filing identification uses EDGAR's STRUCTURED metadata (form type +
    reportDate from the submissions API), never text-pattern matching on
    the filing body. This is what caused the earlier bug: matching the
    string "Item 1A. Risk Factors" inside the document picked up
    cross-references ("Refer to Item 1A...") instead of the real section.
    Structured metadata has no such ambiguity.
  * "Fiscal year 2025" = the 10-K whose reportDate (period of report,
    i.e. fiscal year-end date) falls in calendar 2025 — NOT filing date.
    For a calendar-fiscal-year firm this is filed in early 2026; for an
    offset fiscal year (e.g. NVDA, year-end late January) this is the
    filing covering Feb 2024-Jan 2025, filed around Feb-Mar 2025.
    Exception: a 52/53-week year ending in the first week of January
    counts for the previous calendar year (Snap-on and Textron end
    fiscal 2025 on 2026-01-03; see fiscal_year_of).
  * Form type filter: exactly "10-K" (excludes 10-K/A amendments,
    10-K405, 10-KSB, NT 10-K, etc.) — documented, not silent.
  * FULL document text is kept — no section-boundary heuristic of any
    kind, which eliminates the entire bug class from the prior pipeline.
  * Every firm gets an auditable manifest row: which filing was selected
    and why, raw HTML + extracted text saved to disk with SHA-256 hashes,
    edge cases (no match / multiple match / HTTP failure) flagged
    explicitly rather than silently skipped or guessed.
  * Resumable: firms already fetched successfully are skipped on rerun.
  * Rate-limited and retried, per SEC's fair-access request.

Output (data/sec_filings/):
  raw_html/<CIK>_<accession>.html
  text/<CIK>_<accession>.txt
  full_10k_filings_manifest.csv   (one row per TICKER)
"""

import hashlib
import json
import os
import re
import time
import warnings
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

REPO = Path(__file__).resolve().parents[3]
CONSTITUENTS = (
    REPO / "data" / "sp500_constituents.csv"
)  # input: the firm list (shipped)
SEC_DIR = REPO / "data" / "sec_filings"  # filings + everything built from them
RAW_DIR = SEC_DIR / "raw_html"
TEXT_DIR = SEC_DIR / "text"
MANIFEST_PATH = SEC_DIR / "full_10k_filings_manifest.csv"

FISCAL_YEAR = 2025
FORM_TYPE = "10-K"  # exact match only — excludes 10-K/A, 10-K405, 10-KSB, NT 10-K
REQUEST_DELAY = (
    0.25  # seconds between SEC requests (well under the 10 req/s fair-access limit)
)
MAX_RETRIES = 4


def sec_headers() -> dict:
    """EDGAR's fair-access policy requires a User-Agent naming who is asking, e.g.
    "Jane Doe jane.doe@example.edu". Read from SEC_USER_AGENT (set it in .env)
    only when a request is made, so rebuilding from shipped filings needs none."""
    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise RuntimeError(
            "SEC_USER_AGENT is not set. EDGAR requires a descriptive User-Agent with "
            'your name and email, e.g. SEC_USER_AGENT="Jane Doe jane.doe@example.edu". '
            "Set it in .env (see .env.example)."
        )
    return {"User-Agent": user_agent}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def get_with_retry(url: str, **kwargs) -> requests.Response:
    headers = sec_headers()
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, headers=headers, timeout=60, **kwargs)
            if r.status_code == 200:
                return r
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2**attempt)  # backoff
                continue
            r.raise_for_status()
        except requests.RequestException as e:
            last_exc = e
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed after {MAX_RETRIES} retries: {url} ({last_exc})")


def all_10k_filings(cik: int) -> list[dict]:
    """All 10-K filings for a CIK, merging the 'recent' window with any
    older paginated files (filings.files[]) so long filing histories
    can't push a FY2025 10-K out of view."""
    url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    r = get_with_retry(url)
    time.sleep(REQUEST_DELAY)
    data = r.json()

    def extract(block: dict) -> list[dict]:
        out = []
        n = len(block.get("form", []))
        for i in range(n):
            if block["form"][i] != FORM_TYPE:
                continue
            out.append(
                {
                    "accessionNumber": block["accessionNumber"][i],
                    "filingDate": block["filingDate"][i],
                    "reportDate": block.get("reportDate", [None] * n)[i],
                    "primaryDocument": block["primaryDocument"][i],
                    "size": block.get("size", [None] * n)[i],
                }
            )
        return out

    filings = extract(data["filings"]["recent"])

    # Older filings live in separate paginated JSON files, referenced by name.
    for extra in data["filings"].get("files", []):
        eurl = f"https://data.sec.gov/submissions/{extra['name']}"
        er = get_with_retry(eurl)
        time.sleep(REQUEST_DELAY)
        filings.extend(extract(er.json()))

    return filings


def fiscal_year_of(report_date: str) -> int:
    """Fiscal year a period-of-report date belongs to. A 52/53-week fiscal year can end
    in the first days of January (Snap-on and Textron: 2026-01-03 for fiscal 2025);
    such a year is labelled by the calendar year it mostly covers."""
    year, month, day = (int(x) for x in report_date[:10].split("-"))
    return year - 1 if (month == 1 and day <= 7) else year


def select_fy2025_10k(filings: list[dict]) -> dict:
    """Pick the 10-K whose reportDate falls in FISCAL_YEAR. Returns a dict
    with 'status' (ok / no_match / multiple_match) and 'filing' (the
    selected filing, or None) and 'candidates' (all matches, for audit)."""
    matches = [
        f for f in filings
        if f["reportDate"] and fiscal_year_of(f["reportDate"]) == FISCAL_YEAR
    ]
    if not matches:
        return {"status": "no_match", "filing": None, "candidates": []}
    if len(matches) == 1:
        return {"status": "ok", "filing": matches[0], "candidates": matches}
    # Multiple matches (e.g. a fiscal-year transition): take the latest
    # reportDate, but flag for manual review.
    matches.sort(key=lambda f: f["reportDate"])
    return {"status": "multiple_match", "filing": matches[-1], "candidates": matches}


def fetch_and_extract(cik: int, filing: dict) -> dict:
    accession = filing["accessionNumber"]
    acc_nodash = accession.replace("-", "")
    doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{filing['primaryDocument']}"

    r = get_with_retry(doc_url)
    time.sleep(REQUEST_DELAY)
    raw_html = r.content

    raw_path = RAW_DIR / f"{cik}_{accession}.html"
    raw_path.write_bytes(raw_html)

    soup = BeautifulSoup(raw_html, "lxml")

    # Modern EDGAR filings are Inline XBRL: structured-data facts are
    # embedded as hidden markup inside the visible document. BeautifulSoup
    # has no renderer, so it would otherwise emit that hidden metadata as
    # if it were filing prose. Strip it before extracting text:
    #   - <ix:header> is the Inline XBRL 1.1 spec's REQUIRED, standardized
    #     container for all hidden facts/contexts/units — always present,
    #     always non-visual, safe to remove unconditionally.
    #   - any remaining display:none-styled element, as defense-in-depth
    #     against filing-agent-specific hidden content beyond the header.
    #   - <script>/<style> tags, standard HTML-to-text hygiene.
    n_stripped = 0
    for header in soup.find_all(re.compile(r"^ix:header$", re.IGNORECASE)):
        if header.parent is not None:
            header.decompose()
            n_stripped += 1
    for el in soup.select("[style]"):
        # select() snapshots the tree up front; decomposing a parent
        # detaches its descendants (still in this list) from the tree,
        # so skip anything already removed by an earlier iteration.
        if el.parent is None:
            continue
        style = el.get("style") or ""
        if re.search(r"display\s*:\s*none", style, re.IGNORECASE):
            el.decompose()
            n_stripped += 1
    for el in soup(["script", "style"]):
        if el.parent is not None:
            el.decompose()

    text = soup.get_text("\n")
    text_path = TEXT_DIR / f"{cik}_{accession}.txt"
    text_path.write_text(text, encoding="utf-8")

    return {
        "doc_url": doc_url,
        "raw_html_path": str(raw_path.relative_to(SEC_DIR)),
        "raw_html_sha256": sha256_bytes(raw_html),
        "raw_html_bytes": len(raw_html),
        "extracted_text_path": str(text_path.relative_to(SEC_DIR)),
        "extracted_text_sha256": sha256_bytes(text.encode("utf-8")),
        "extracted_text_chars": len(text),
        "extracted_text_words": len(text.split()),
        "n_hidden_elements_stripped": n_stripped,
        "has_item1a_marker": bool(
            __import__("re").search(
                r"item\s*1a[.\s]*risk\s*factors", text, __import__("re").IGNORECASE
            )
        ),
        "has_item7_marker": bool(
            __import__("re").search(
                r"item\s*7[.\s]*management", text, __import__("re").IGNORECASE
            )
        ),
    }


def text_file(extracted_text_path: str) -> Path:
    """The text file a manifest row points to. Resolved by file name inside TEXT_DIR,
    so manifests written with an older layout (e.g. data/full_filings/text/...) work."""
    return TEXT_DIR / Path(extracted_text_path).name


def load_manifest() -> pd.DataFrame:
    if MANIFEST_PATH.exists():
        return pd.read_csv(MANIFEST_PATH)
    return pd.DataFrame()


def save_manifest_row(row: dict):
    """Append-or-update a single ticker's row, writing the manifest
    incrementally so a crash mid-run doesn't lose completed work."""
    df = load_manifest()
    if len(df) and (df["ticker"] == row["ticker"]).any():
        df = df[df["ticker"] != row["ticker"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(MANIFEST_PATH, index=False)


def main(tickers: list[str] | None = None):
    """Fetch every constituent not yet in the manifest. With `tickers`, fetch only those
    tickers, retrying them even if the manifest already has a row for them."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    constituents = pd.read_csv(CONSTITUENTS)
    constituents["CIK"] = constituents["CIK"].astype(int)
    if tickers:
        constituents = constituents[constituents["Symbol"].isin(tickers)].reset_index(drop=True)
        unknown = sorted(set(tickers) - set(constituents["Symbol"]))
        if unknown:
            raise ValueError(f"not in {CONSTITUENTS.name}: {unknown}")

    done = load_manifest()
    # "ok"/"multiple_match"/"no_match" all completed a full attempt already;
    # only fetch_error (transient) is worth retrying automatically on resume.
    done_tickers = (
        set(
            done.loc[
                done["status"].isin(["ok", "multiple_match", "no_match"]), "ticker"
            ]
        )
        if len(done)
        else set()
    )

    if tickers:
        done_tickers -= set(tickers)

    # Fetch once per unique CIK (some tickers share a filer: GOOG/GOOGL, etc.)
    cik_result_cache: dict[int, dict] = {}

    n = len(constituents)
    for i, row in constituents.iterrows():
        ticker, cik = row["Symbol"], int(row["CIK"])
        if ticker in done_tickers:
            print(f"[{i + 1}/{n}] {ticker}: already done, skipping")
            continue

        print(f"[{i + 1}/{n}] {ticker} (CIK {cik})...")
        try:
            if cik in cik_result_cache:
                result = cik_result_cache[cik]
                print(f"  (shares filer with an already-fetched ticker)")
            else:
                filings = all_10k_filings(cik)
                sel = select_fy2025_10k(filings)

                if sel["status"] == "no_match":
                    result = {
                        "status": "no_match",
                        "n_10k_filings_total": len(filings),
                        "notes": f"No 10-K for fiscal year {FISCAL_YEAR} found for this CIK.",
                    }
                else:
                    fetched = fetch_and_extract(cik, sel["filing"])
                    result = {
                        "status": sel["status"],
                        "accession_number": sel["filing"]["accessionNumber"],
                        "filing_date": sel["filing"]["filingDate"],
                        "report_date": sel["filing"]["reportDate"],
                        "primary_document": sel["filing"]["primaryDocument"],
                        "n_10k_filings_total": len(filings),
                        "n_fy2025_candidates": len(sel["candidates"]),
                        "notes": (
                            "Multiple FY2025 10-Ks found; took latest reportDate — REVIEW."
                            if sel["status"] == "multiple_match"
                            else ""
                        ),
                        **fetched,
                    }
                cik_result_cache[cik] = result

            save_manifest_row(
                {
                    "ticker": ticker,
                    "company": row["Security"],
                    "cik": cik,
                    "sector": row["GICS Sector"],
                    **result,
                }
            )
            status = result["status"]
            extra = (
                f", {result.get('extracted_text_chars', 0):,} chars"
                if status != "no_match"
                else ""
            )
            print(f"  -> {status}{extra}")

        except Exception as e:
            print(f"  -> ERROR: {type(e).__name__}: {e}")
            save_manifest_row(
                {
                    "ticker": ticker,
                    "company": row["Security"],
                    "cik": cik,
                    "sector": row["GICS Sector"],
                    "status": "fetch_error",
                    "notes": f"{type(e).__name__}: {e}",
                }
            )

    final = load_manifest()
    print(f"\n{'=' * 70}\nDone. {n} tickers processed; {len(final)} in the manifest.")
    print(final["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
