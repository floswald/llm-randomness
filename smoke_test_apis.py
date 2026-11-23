#!/usr/bin/env python3
"""Quick smoke test: 2 cheap calls against each configured paid provider (DeepSeek,
OpenAI GPT). Calls call_one() directly -- no results saved,
no threading, no resumability. Just confirms each key + client actually works.

Usage:
    python smoke_test_apis.py
    python smoke_test_apis.py --providers deepseek
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import llm_randomness  # noqa: E402,F401  -- loads .env

FIRMS = ["CPT", "CSX"]  # 2 smallest excerpts by file size
FILINGS_DIR = Path(__file__).resolve().parent / "data" / "sec_filings" / "item1_and_item1a_excerpts"


def _excerpts():
    return {f: (FILINGS_DIR / f"{f}.txt").read_text(encoding="utf-8") for f in FIRMS}


def test_deepseek():
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        print("[deepseek] SKIP -- DEEPSEEK_API_KEY not set")
        return
    from llm_randomness.providers import deepseek as ds
    client = ds.build_client(key)
    for firm, excerpt in _excerpts().items():
        prompt = ds.build_prompt(excerpt, "sentiment")
        output, _usage = ds.call_one(client, [{"role": "user", "content": prompt}], temperature=None)
        print(f"[deepseek] {firm}: {output!r}")


def test_openai():
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        print("[openai] SKIP -- OPENAI_API_KEY not set")
        return
    from llm_randomness.providers import openai_gpt as oa
    client = oa.build_client(key)
    for firm, excerpt in _excerpts().items():
        prompt = oa.build_prompt(excerpt, "sentiment")
        output = oa.call_one(client, prompt, cache_key=firm)
        print(f"[openai] {firm}: {output!r}")


ALL = {"deepseek": test_deepseek, "openai": test_openai}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--providers", nargs="+", choices=list(ALL), default=list(ALL))
    args = p.parse_args()

    print(f"2 firms per provider: {FIRMS}\n")
    for name in args.providers:
        try:
            ALL[name]()
        except Exception as e:
            print(f"[{name}] ERROR: {type(e).__name__}: {e}")
        print()


if __name__ == "__main__":
    main()
