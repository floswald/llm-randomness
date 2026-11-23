#!/usr/bin/env python3
"""Build the 10-K Item 1 + Item 1A corpus from SEC EDGAR, and apply the token-size
filter. Ported from the original notebook (no longer shipped).

The heavy, validated extraction logic lives in three sibling modules
(fetch_full_10k.py, extract_item1a.py, extract_item1_item1a.py) that this script
calls unchanged; the simple mechanical steps (presence flag, token count, subset)
are defined here, same as in the original notebook.

This makes ~500 live requests to SEC EDGAR and writes ~2.3 GB of raw filings under
data/sec_filings/ (gitignored). Budget disk space and time (up to a
few hours). EDGAR is public (no API key), but its policy requires a descriptive
User-Agent -- set yours at the top of
src/llm_randomness/filings/fetch_full_10k.py (HEADERS).

Determinism: EDGAR serves each firm's LATEST 10-K, so the exact filing set depends
on when this runs -- a later run can pick up newer filings.

Usage:
    python scripts/build_10k_corpus.py
    python scripts/build_10k_corpus.py --subset-n 50 --skip-fetch   # rerun extraction+filter only
    python scripts/build_10k_corpus.py --fetch-only                 # download the filings only
    python scripts/build_10k_corpus.py --tickers SNA TXT            # (re)fetch only these firms
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from llm_randomness.filings import extract_item1a, extract_item1_item1a, fetch_full_10k
from llm_randomness.models import tokenizer_path

DATA = fetch_full_10k.SEC_DIR  # data/sec_filings -- shared anchor with the 3 filing modules
CORPUS_DIR = DATA / "item1_and_item1a_excerpts"
TOKEN_COUNTS_CSV = DATA / "item1_item1a_token_counts.csv"

# Tokenizers, pinned so counts are identical for every replicator (small download).
QWEN_REPO = "mlx-community/Qwen3-0.6B-4bit"
GEMMA_REPO = "unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit"   # revisions: llm_randomness.models.MODELS

_TOKENIZERS = {}


def _tokenizers():
    if not _TOKENIZERS:
        from transformers import AutoTokenizer
        _TOKENIZERS["qwen"] = AutoTokenizer.from_pretrained(tokenizer_path(QWEN_REPO))   # data/models/ if present
        _TOKENIZERS["gemma"] = AutoTokenizer.from_pretrained(tokenizer_path(GEMMA_REPO))
    return _TOKENIZERS["qwen"], _TOKENIZERS["gemma"]


def count_tokens(excerpt_dir: Path, out_csv: Path) -> pd.DataFrame:
    """chars (Unicode code points) + Qwen/Gemma token counts for every .txt."""
    qt, gt = _tokenizers()
    rows = []
    for f in sorted(excerpt_dir.glob("*.txt")):
        text = f.read_text(encoding="utf-8")
        rows.append({"ticker": f.stem, "chars": len(text),
                     "qwen_tokens": len(qt.encode(text)),
                     "gemma_tokens": len(gt.encode(text))})
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def flag_item1a_presence(out_csv: Path) -> None:
    """Eligibility gate for extract_item1a.main(): which filings contain 'Item 1A'.
    Tolerant regex (matches split 'Item 1\\nA'); a false positive is harmlessly
    rejected downstream, so this only needs to avoid false negatives."""
    import re
    pat = re.compile(r"item\s*1\s*a\b", re.IGNORECASE)
    manifest = pd.read_csv(fetch_full_10k.MANIFEST_PATH)
    ok = manifest[manifest["status"] == "ok"]
    rows = []
    for _, r in ok.iterrows():
        text = fetch_full_10k.text_file(r["extracted_text_path"]).read_text(encoding="utf-8")
        rows.append({"ticker": r["ticker"], "has_item1a": bool(pat.search(text))})
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def make_token_subset(counts_csv: Path, src_dir: Path, dst_dir: Path,
                       n: int, start: int = 0, make_zip: bool = True) -> list:
    """Select the n smallest-by-gemma_tokens firms (ranks start..start+n-1) into dst_dir."""
    counts = pd.read_csv(counts_csv).sort_values("gemma_tokens")
    available = {p.stem for p in src_dir.glob("*.txt")}
    ordered = [t for t in counts["ticker"] if t in available]
    selected = ordered[start:start + n]
    dst_dir.mkdir(parents=True, exist_ok=True)
    for t in selected:
        shutil.copy2(src_dir / f"{t}.txt", dst_dir / f"{t}.txt")
    if make_zip:
        shutil.make_archive(str(dst_dir), "zip", dst_dir)
    return selected


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset-n", type=int, default=50, help="smallest-by-token-count firms to select")
    p.add_argument("--subset-start", type=int, default=0, help="rank to start the subset at (for a later slice)")
    p.add_argument("--skip-fetch", action="store_true",
                    help="skip step 1 (EDGAR fetch) -- reuse an existing manifest")
    p.add_argument("--fetch-only", action="store_true",
                   help="run only step 1 (EDGAR fetch) and stop before the extraction")
    p.add_argument("--tickers", nargs="+", metavar="TICKER",
                   help="fetch only these tickers (re-fetching them even if already in the manifest)")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.skip_fetch:
        print("Step 1: fetching full 10-Ks from EDGAR...")
        fetch_full_10k.main(args.tickers)
    else:
        print("Skipping step 1 (--skip-fetch)")
    if args.fetch_only:
        print("Stopping after step 1 (--fetch-only)")
        return

    print("\nSteps 2-3: flagging Item 1A presence, extracting Item 1A...")
    flag_item1a_presence(DATA / "item1a_presence_check.csv")
    extract_item1a.main()
    count_tokens(DATA / "item1a_excerpts", DATA / "item1a_token_counts.csv")

    print("\nStep 4: extracting Item 1 + Item 1A -> the corpus...")
    extract_item1_item1a.main()
    print(f"{len(list(CORPUS_DIR.glob('*.txt')))} excerpts in {CORPUS_DIR.name}/")

    print("\nStep 5: token-counting the corpus...")
    counts = count_tokens(CORPUS_DIR, TOKEN_COUNTS_CSV)
    print(f"{len(counts)} firms -> {TOKEN_COUNTS_CSV.name}")
    print(counts["gemma_tokens"].describe()[["min", "50%", "max"]].to_string())

    print(f"\nStep 6: token-size filter (smallest {args.subset_n})...")
    subset_dir = DATA / f"item1_and_item1a_excerpts_smallest{args.subset_n}"
    selected = make_token_subset(TOKEN_COUNTS_CSV, CORPUS_DIR, subset_dir, args.subset_n, start=args.subset_start)
    tok = counts.set_index("ticker")["gemma_tokens"]
    print(f"Selected {len(selected)} smallest by gemma_tokens "
          f"({tok[selected].min()}-{tok[selected].max()} tokens) -> {subset_dir.name}/ (+ .zip)")


if __name__ == "__main__":
    main()
