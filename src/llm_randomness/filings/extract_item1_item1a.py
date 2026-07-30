"""Extract Item 1 (Business) + Item 1A (Risk Factors) combined, for every
firm with an already-validated Item 1A start/end (data/item1a_extraction_log.csv).

Reuses the cross-reference filtering validated for Item 1A (extract_item1a.py) —
including all 7 boilerplate phrasings discovered while building that
extractor (see, refer to, discussed in, described in, incorporated by
reference, "attention is directed to", "should review", etc.). Item 1's
search space is bounded by the already-known Item 1A start, so unlike the
original Item 1A search there is no risk of a runaway match extending past
where it should.

Same iterate-candidates-with-a-length-floor strategy as Item 1A: a captioned
cross-reference to "Item 1" that slips past the phrase filters would produce
an implausibly short Item-1-to-Item-1A span, so any candidate below
MIN_ITEM1_CHARS is skipped in favor of the next surviving one.

Output: data/item1_and_item1a_excerpts/<ticker>.txt,
        data/item1_item1a_extraction_log.csv
"""

import re
from pathlib import Path

import pandas as pd

from .extract_item1a import CROSSREF_PHRASE, QUOTE_IMMEDIATELY_BEFORE, is_cross_reference

ROOT = Path(__file__).resolve().parents[3] / "data" / "replication_10k_corpus"
OUT_DIR = ROOT / "data" / "item1_and_item1a_excerpts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ITEM1_PAT = re.compile(r"item\s*1\b(?!\s*[abc]|\s*\d)", re.IGNORECASE)
# The extra `\s*\d` exclusion matters: multi-digit Part III/IV item numbers
# (Item 10 through Item 16 — Directors, Exec Comp, Related Transactions,
# Accountant Fees, Exhibits, Form 10-K Summary) sometimes have their digits
# split across a newline by the HTML-to-text conversion, e.g. "Item 13"
# rendering as "Item 1\n3\n". A bare \b after "1" doesn't catch this,
# because \b only fails to match between two digits with NO whitespace
# between them ("13" as one token) — once whitespace is injected, "1"
# becomes its own token with a boundary right after it, matching this
# pattern despite being a fragment of an unrelated later item.
ITEM1A_PAT = re.compile(r"item\s*1a\b", re.IGNORECASE)
# Loose variant for the TOC-detection check ONLY: tolerates the same
# digit/letter-splitting the HTML-to-text conversion sometimes introduces
# ("Item 1A" rendered as "Item 1\nA\n."), which the strict ITEM1A_PAT (used
# elsewhere, correctly, to find genuine Item 1A headings) doesn't match —
# causing a real TOC row to go undetected simply because the pattern
# checking for a nearby "Item 1A" missed its split form.
ITEM1A_LOOSE_PAT = re.compile(r"item\s*1\s*a\b", re.IGNORECASE)
MIN_ITEM1_CHARS = 500  # Item 1 Business can legitimately be short for a
# simple firm — much lower floor than Item 1A's 6,000, just enough to
# filter out near-zero-length false starts (a captioned cross-reference
# landing right next to the real Item 1A heading).
# A genuine section heading is followed by flowing prose — a bare 1-3
# digit number sitting alone right after "Item 1[.:] Business" is a running
# page header repeating the heading on a later page, not the section start.
RUNNING_HEADER_PAT = re.compile(
    r"^\s*item\s*1[.:]?\s*business[.:]?\s*\n\s*\d{1,3}\s*\n", re.IGNORECASE)


def is_toc_like_item1(text: str, match_end: int) -> bool:
    """Same logic as Item 1A's own TOC check: a table-of-contents row lists
    Item 1 immediately followed by Item 1A (just a page number apart)."""
    next_1a = ITEM1A_LOOSE_PAT.search(text, pos=match_end)
    if not next_1a:
        return False
    return (next_1a.start() - match_end) < 500


def is_running_header(text: str, match_start: int) -> bool:
    return bool(RUNNING_HEADER_PAT.match(text[match_start:match_start + 60]))


def find_item1_start(text: str, item1a_start: int) -> dict:
    matches = list(ITEM1_PAT.finditer(text, endpos=item1a_start))
    if not matches:
        return {"status": "no_item1_match", "n_raw_matches": 0}

    candidates = []
    prev_end = 0
    for m in matches:
        crossref = is_cross_reference(text, m.start(), window_floor=prev_end)
        toc = is_toc_like_item1(text, m.end())
        header = is_running_header(text, m.start())
        prev_end = m.end()
        candidates.append({"pos": m.start(), "crossref": crossref, "toc": toc, "header": header})

    good = [c for c in candidates if not c["crossref"] and not c["toc"] and not c["header"]]
    if not good:
        return {"status": "no_clean_candidate", "n_raw_matches": len(matches)}

    for c in good:
        if item1a_start - c["pos"] >= MIN_ITEM1_CHARS:
            return {"status": "ok", "start": c["pos"], "n_raw_matches": len(matches),
                    "n_candidates_after_filter": len(good)}

    return {"status": "all_candidates_too_short", "n_raw_matches": len(matches),
            "n_candidates_after_filter": len(good)}


TARGET_SUCCESSES = 250


def main():
    from tqdm import tqdm

    item1a_log = pd.read_csv(ROOT / "data" / "item1a_extraction_log.csv")
    item1a_ok = item1a_log[item1a_log["status"] == "ok"].set_index("ticker")
    manifest = pd.read_csv(ROOT / "data" / "full_filings_manifest.csv").set_index("ticker")

    # Try ALL firms with a validated Item 1A, in ascending Item 1A size
    # order, and stop once TARGET_SUCCESSES combined excerpts have been
    # produced. This naturally reuses the 227 that already succeeded (they
    # sort first) and pulls in just enough of the next-smallest firms to
    # replace the ones that don't extract cleanly — rather than continuing
    # to chase individual cross-reference phrasings on the original 23.
    item1a_tok = pd.read_csv(ROOT / "data" / "item1a_token_counts.csv").set_index("ticker")
    item1a_ok = item1a_ok.join(item1a_tok["qwen_tokens"]).sort_values("qwen_tokens")

    print(f"{len(item1a_ok)} candidate firms available; targeting {TARGET_SUCCESSES} successes")

    log_rows = []
    n_success = 0
    pbar = tqdm(total=TARGET_SUCCESSES, unit="firm")
    for ticker, row in item1a_ok.iterrows():
        if n_success >= TARGET_SUCCESSES:
            break
        text = Path(manifest.loc[ticker, "extracted_text_path"]).read_text(encoding="utf-8")
        item1a_start, item1a_end = int(row["start"]), int(row["end"])

        result = find_item1_start(text, item1a_start)
        if result["status"] == "ok":
            combined = text[result["start"]:item1a_end].strip()
            (OUT_DIR / f"{ticker}.txt").write_text(combined, encoding="utf-8")
            result["combined_chars"] = len(combined)
            n_success += 1
            pbar.update(1)

        log_rows.append({"ticker": ticker, "item1a_start": item1a_start,
                         "item1a_end": item1a_end, **result})
    pbar.close()

    log = pd.DataFrame(log_rows)
    log.to_csv(ROOT / "data" / "item1_item1a_extraction_log.csv", index=False)
    print(f"\nTried {len(log)} candidates to reach {n_success} successes")
    print(f"{'='*70}")
    print(log["status"].value_counts().to_string())
    print(f"\nSaved {sum(log['status']=='ok')} combined excerpts to {OUT_DIR}")


if __name__ == "__main__":
    main()
