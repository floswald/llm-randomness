#!/usr/bin/env python3
"""Quick smoke test: 2 cheap calls against each configured paid provider (DeepSeek,
OpenAI GPT, Anthropic Claude Opus). Calls call_one() directly -- no results saved,
no threading, no resumability. Just confirms each key + client actually works.

Usage:
    python smoke_test_apis.py
    python smoke_test_apis.py --providers deepseek anthropic
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

FIRMS = ["CPT", "CSX"]  # 2 smallest excerpts by file size
FILINGS_DIR = Path(__file__).resolve().parent / "item1_and_item1a_excerpts"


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


def test_anthropic():
    # ANTHTROPIC_API_KEY_JPE: your second-account var, spelled as you set it --
    # fix the typo (ANTHROPIC, not ANTHTROPIC) if that wasn't intentional.
    key = (os.environ.get("ANTHROPIC_API_KEY")
           or os.environ.get("ANTHTROPIC_API_KEY_JPE", ""))
    if not key:
        print("[anthropic] SKIP -- set ANTHROPIC_API_KEY or ANTHTROPIC_API_KEY_JPE")
        return
    from llm_randomness.providers import anthropic as claude
    client = claude.build_client(key)
    for firm, excerpt in _excerpts().items():
        prompt = claude.build_prompt(excerpt, "sentiment")
        output = claude.call_one(client, prompt)
        print(f"[anthropic] {firm}: {output!r}")


ALL = {"deepseek": test_deepseek, "openai": test_openai, "anthropic": test_anthropic}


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
