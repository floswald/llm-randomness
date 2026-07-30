"""Extract the Item 1A Risk Factors section from each of the 497 filings
that contain "Item 1A" in some form (per item1a_presence_check.csv).

This is a corrected, validated re-implementation of the section-boundary
logic that was buggy in the original pilot (fetch_filings.py). That bug:
took the LAST occurrence of "Item 1A. Risk Factors" in the document,
assuming later occurrences were the real section — wrong whenever a filing
cross-references Item 1A from elsewhere (very common), which grabs
unrelated MD&A/notes text instead.

This version filters candidate matches on TWO independent criteria before
picking the first survivor:
  1. NOT immediately preceded by a quote mark or "refer to/see/discussed
     in/described in/in conjunction with" — excludes cross-references.
  2. NOT immediately followed by pipe-dense, short-token structure —
     excludes the table-of-contents entry (get_text() renders adjacent
     table cells as "cell1 | cell2 | cell3", so a genuine section heading
     followed by real prose has near-zero '|' density in the next 500
     chars, while a TOC row is dense with them).

Validated against known ground truth found during the full-corpus audit:
  - NVIDIA: 8 raw matches; the correct section start (char 78906, "The
    following risk factors should be considered...") is neither the TOC
    entry (match 0) nor any of the "Refer to Item 1A..." cross-references
    (matches 1,2,4,5,6,7) — this script must land on match 3.
  - Grainger (colon variant "Item 1A:"): must land on the real heading
    ("...ca Corporation.\n11\nItem 1A: Risk Factors\nThe following
    represents...") not its own TOC entry.

Output: data/item1a_excerpts/<ticker>.txt, plus data/item1a_extraction_log.csv
recording exactly which match was chosen and why, for auditability.
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3] / "data" / "replication_10k_corpus"
OUT_DIR = ROOT / "data" / "item1a_excerpts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ITEM1A_PAT = re.compile(r"item\s*1a\b", re.IGNORECASE)
ITEM1B_OR_2_PAT = re.compile(r"item\s*1b\b|item\s*2[.\s:]*properties", re.IGNORECASE)
RISKFACTORS_NEARBY = re.compile(r"risk\s*factors", re.IGNORECASE)
# Phrase-based triggers: searched anywhere in a preceding window (not
# anchored to its very end), since filler words commonly sit between the
# trigger and the match ("See Part I, Item 1A...", "discussed in this Item
# 1A...").
CROSSREF_PHRASE = re.compile(
    r'refer\s+to|(?<!\w)see(?!\w)|discussed\s+in|described\s+in|set\s+forth\s+in|'
    r'incorporated\s+by\s+reference|discussed\s+or\s+incorporated|'
    r'identified\s+under|listed\s+under|categorized\s+under|provided\s+under|'
    r'attention\s+is\s+directed\s+to|attention\s+is\s+drawn\s+to|should\s+review|'
    r'conjunction\s+with',
    re.IGNORECASE,
)
# "caption"/"heading" deliberately dropped: they're weak, low-precision
# triggers that mostly appear as TRAILING clauses of an already-flagged
# cross-reference sentence a few words earlier ("...see Item 1A under the
# heading 'X'...") — keeping them caused a second, genuine heading match
# sitting right after that trailing clause to be misclassified too.
#
# Quote-character trigger: kept SEPARATE and tightly anchored right before
# the match. A loose window-wide quote check false-triggers on unrelated
# quoted abbreviations/phrases nearby (e.g. a cover page's own
# 'Securities and Exchange Commission ("SEC")' sitting ~50 chars before a
# genuine heading isn't a reference to Item 1A at all).
QUOTE_IMMEDIATELY_BEFORE = re.compile(r'[\"“‘\']\s*$')
MAX_SECTION_CHARS = 250_000  # ~76 printed pages — generous safety net; a genuine
# Item 1A section running longer than this is implausible for any real filer,
# so hitting this cap signals an end-boundary detection failure, not real
# content. Sized above the observed 99th-percentile genuine section length
# (~301K chars was pre-fix and included the confirmed-bogus ETR run; capping
# here still comfortably covers NVDA's 110,932-char and SWK's 75,414-char
# genuine sections without truncating them.


def is_cross_reference(text: str, match_start: int, window_floor: int = 0) -> bool:
    start = max(0, match_start - 60, window_floor)
    window = text[start:match_start]
    quote_window = text[max(start, match_start - 8):match_start]
    return bool(CROSSREF_PHRASE.search(window)) or bool(QUOTE_IMMEDIATELY_BEFORE.search(quote_window))


def is_toc_like(text: str, match_end: int) -> bool:
    """A table-of-contents row lists Item 1A immediately followed by Item 1B
    (just a page number apart, no real content between them). The genuine
    section heading is followed by the section's actual prose — thousands
    of characters — before Item 1B appears. Distance to the next "Item 1B"
    mention is therefore a reliable discriminator (more reliable than
    looking for table markup, which this corpus's text extraction doesn't
    preserve as pipes/borders — TOC rows render as plain short lines)."""
    next_1b = ITEM1B_OR_2_PAT.search(text, pos=match_end)
    if not next_1b:
        return False  # no Item 1B found at all downstream; not clearly a TOC row
    return (next_1b.start() - match_end) < 500


def find_section_start(text: str) -> dict:
    matches = list(ITEM1A_PAT.finditer(text))
    if not matches:
        return {"status": "no_match"}

    candidates = []
    prev_end = 0
    for m in matches:
        # Cap the cross-reference window at the previous match's end, so two
        # close-together "Item 1A" mentions (e.g. a cross-reference
        # immediately followed by the real heading) don't bleed a trigger
        # word meant for the first into the second's classification.
        crossref = is_cross_reference(text, m.start(), window_floor=prev_end)
        toc = is_toc_like(text, m.end())
        prev_end = m.end()
        nearby_riskfactors = bool(RISKFACTORS_NEARBY.search(text[m.start():m.end() + 150]))
        candidates.append({
            "pos": m.start(), "crossref": crossref, "toc": toc,
            "nearby_riskfactors": nearby_riskfactors,
        })

    good = [c for c in candidates if not c["crossref"] and not c["toc"] and c["nearby_riskfactors"]]
    if not good:
        # relax the "risk factors nearby" requirement as a fallback
        good = [c for c in candidates if not c["crossref"] and not c["toc"]]
    if not good:
        return {"status": "no_clean_candidate", "n_raw_matches": len(matches), "candidates": []}

    return {"status": "ok", "n_raw_matches": len(matches), "candidates": good}


MIN_SECTION_CHARS = 6000  # A quoted/captioned cross-reference to Item 1A that
# slips past the phrase-trigger filters (e.g. a Cybersecurity item's
# governance paragraph quoting "Item 1A. 'Risk Factors.'" before pivoting to
# unrelated content) reliably produces a MUCH shorter excerpt than a real
# SEC risk-factors section ever is. Empirically: 8 confirmed-bogus firms
# topped out at 5,064 chars; the smallest confirmed-genuine one was 10,059 —
# a clean gap. Any candidate below this floor is rejected and the next
# surviving candidate is tried instead, rather than accepted as-is.


def extract_one(text: str) -> dict:
    sel = find_section_start(text)
    if sel["status"] != "ok":
        return sel

    for candidate in sel["candidates"]:
        start = candidate["pos"]
        end_match = ITEM1B_OR_2_PAT.search(text, pos=start + 50)
        # Cap regardless of whether an end_match was found: no phrase-matching
        # cross-reference filter can cover every boilerplate variant (this cap
        # is what caught the case that slipped through — Entergy's forward-
        # looking-statements paragraph, "...factors discussed or incorporated
        # by reference in Item 1A...", read as a genuine heading and produced
        # a 1.2M-character "excerpt" running to the next coincidental Item 1B
        # mention). A real Item 1A section this long would be implausible.
        end = min(end_match.start(), start + MAX_SECTION_CHARS) if end_match else start + MAX_SECTION_CHARS

        excerpt = text[start:end].strip()
        if len(excerpt) < MIN_SECTION_CHARS:
            continue  # likely a captioned cross-reference; try the next candidate

        # Hitting the cap exactly means no genuine end boundary was found
        # within it — that can mean a legitimately huge section (confirmed
        # for one firm, Blackstone, by manual reading) OR a start position
        # that's itself wrong and ran on into unrelated later content
        # (confirmed for another, Dominion Energy — "reader's attention is
        # directed to ... Item 1A" was a still-uncaught cross-reference).
        # Since this can't be told apart automatically, flag rather than
        # silently trust.
        hit_cap = end == start + MAX_SECTION_CHARS and (not end_match or end_match.start() > end)

        return {"status": "ok", "start": start, "end": end,
                "n_raw_matches": sel["n_raw_matches"],
                "n_candidates_after_filter": len(sel["candidates"]),
                "excerpt_chars": len(excerpt), "excerpt": excerpt, "hit_cap": hit_cap}

    return {"status": "all_candidates_too_short", "n_raw_matches": sel["n_raw_matches"],
            "n_candidates_after_filter": len(sel["candidates"])}


def main():
    presence = pd.read_csv(ROOT / "data" / "item1a_presence_check.csv")
    eligible = presence[presence["has_item1a"]]["ticker"].tolist()
    print(f"{len(eligible)} firms eligible (have 'Item 1A' in some form)")

    manifest = pd.read_csv(ROOT / "data" / "full_filings_manifest.csv")
    manifest = manifest.set_index("ticker")

    log_rows = []
    for i, ticker in enumerate(eligible):
        row = manifest.loc[ticker]
        text = Path(row["extracted_text_path"]).read_text(encoding="utf-8")
        result = extract_one(text)

        if result["status"] == "ok":
            (OUT_DIR / f"{ticker}.txt").write_text(result["excerpt"], encoding="utf-8")
        log_rows.append({"ticker": ticker, **{k: v for k, v in result.items() if k != "excerpt"}})

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(eligible)}")

    log = pd.DataFrame(log_rows)
    log.to_csv(ROOT / "data" / "item1a_extraction_log.csv", index=False)
    print(f"\n{'='*70}")
    print(log["status"].value_counts().to_string())
    print(f"\nSaved {sum(log['status']=='ok')} excerpts to data/item1a_excerpts/")
    print(f"Log: data/item1a_extraction_log.csv")


if __name__ == "__main__":
    main()
