"""Prompt-engineering experiment -- Gemma-4-26B-A4B, local via MLX.

A companion to gemma.py, NOT a replacement. gemma.py answers "how much does
repeated identical sampling move a downstream t-statistic" for ONE prompt.
This module adds a second axis -- the prompt itself -- and asks what a
better-engineered prompt does to that variation.

Four prompts, held to the same task, differing only in how tightly they
specify it:

  P0  the paper's exact prompt (baseline -- verbatim gemma.py.build_prompt)
  P1  P0 + a rigid output contract (one lowercase word, nothing else)
  P2  P1 + an explicit positive/negative/neutral rubric
  P3  P2 + three synthetic few-shot examples

Crossed with two temperature conditions {0.0, 1.5}. temperature=0.0 is
deterministic on local pinned weights (verified -- see gemma_cache.py), so it
gets RUNS_PER_TEMP[0.0]=5 runs (enough to assert determinism) rather than 200;
the 200-run spread lives entirely at T=1.5.

Mechanism this is built to expose (paper Section 3): sampling only flips a
label when the top candidate tokens are near-tied in logit space. A sharper
prompt widens that margin -> fewer firms flip -> tighter t-stat distribution.
So we also record, once per (firm, prompt), the model's log-probabilities for
positive / negative / neutral at the answer position -- temperature-independent,
a direct read on that margin. This is only possible because the model runs
locally; the API providers never expose it.

Differences from gemma.py that are deliberate, not drift:
  - RESULT_COLUMNS gains a 'prompt_id' column, and it is part of the
    resumability key -- otherwise a resume collides P0 rows with P3 rows.
  - Run counts are per-temperature (RUNS_PER_TEMP), so the completion
    arithmetic is len(PROMPTS) * len(QUESTIONS) * sum(RUNS_PER_TEMP.values()),
    and load_matching_rows bounds 'run' per temperature, not against one scalar.
  - classify_parse() reports WHICH branch resolved an output (exact / alias /
    substring / fuzzy / default), not just the integer. The P0->P1 headline is
    "P1 cuts parsing-induced churn", which is unmeasurable without this.
  - The RNG is seeded per (firm, prompt_id, temperature, run) so the run is
    bit-reproducible regardless of firm order or where a resume picked up.
"""
import difflib
import os
import time
import traceback
import zlib
from pathlib import Path

import pandas as pd

from ..paths import EXCERPTS_DIR
from .gemma import RETURN_PERIOD, fetch_returns  # identical across providers

ROOT = Path.cwd()
CORPUS_DIR = EXCERPTS_DIR
RESULTS_DIR = ROOT / "results_gemma_prompteng"
LOGIT_CSV = RESULTS_DIR / "logit_margins.csv"

MODEL_LABEL = "gemma"
GEMMA_REPO = "unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit"
GEMMA_REVISION = "6b06e97d84a334c3ec934d61d4f5c80fb2b889d6"   # pinned -- same weights as gemma.py

TEMPERATURES = [0.0, 1.5]
RUNS_PER_TEMP = {0.0: 5, 1.5: 200}

QUESTIONS = {"sentiment": {"max_tokens": 10}}

RESULT_COLUMNS = ["firm", "prompt_id", "question", "model", "temperature", "run", "output"]

SENTIMENT_MAP = {"positive": 1, "neutral": 0, "negative": -1}
SENTIMENT_ALIASES = {"neither": "neutral"}

SIGNIFICANCE_LEVEL = 0.10

# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

_P0_INSTRUCTION = (
    "Classify the overall tone of this passage from a company's 10-K filing "
    "as positive, negative, or neutral for the company. Answer with exactly "
    "one word: positive, negative, or neutral."
)

_RIGID_CONTRACT = (
    "Respond with exactly one word, lowercase, no punctuation or extra text: "
    "positive, negative, or neutral."
)

_RUBRIC = (
    "Classify the overall tone of this passage for the company using these "
    "definitions:\n"
    "- positive: emphasizes growth, strong performance, favorable conditions, "
    "or competitive advantages.\n"
    "- negative: emphasizes deteriorating conditions, losses, material adverse "
    "risks, litigation, or going-concern doubt.\n"
    "- neutral: balanced or primarily factual, with no clear positive or "
    "negative lean.\n"
    "Judge the passage as a whole, not only the risk factors."
)

# Synthetic -- written for this experiment, not drawn from any filing, so no firm
# in the sample can appear as its own example and no real label is asserted.
_FEWSHOT = """Here are three brief examples.

Example 1:
"Our net revenue grew 24% year over year, driven by record subscriber additions and expansion into two new markets. Operating margin improved to 18% as our platform scaled. We believe our brand strength and technology lead position us well for continued growth. Risks include competition and general economic conditions, none of which have had a material adverse effect on our results."
Answer: positive

Example 2:
"The company operates a regional chain of retail hardware stores. We sell tools, building materials, and garden supplies to contractors and homeowners. We employ approximately 1,400 people across 62 locations. Our fiscal year ends on the last Saturday of January. We are subject to customary regulations governing retail operations, product safety, and employment."
Answer: neutral

Example 3:
"We have incurred net losses in each of the last four years and had negative operating cash flow of $310 million in the most recent period. Our independent auditors have expressed substantial doubt about our ability to continue as a going concern. A key customer representing 31% of revenue has given notice of non-renewal, and we are defendant in ongoing securities litigation. If we cannot raise additional capital on acceptable terms, we may be required to curtail operations."
Answer: negative"""

_EXCERPT_HEADER = (
    "Below is an excerpt from a company's 10-K filing (Item 1 Business and "
    "Item 1A Risk Factors)."
)


def _p0(excerpt: str) -> str:
    return f"{_EXCERPT_HEADER}\n\n{excerpt}\n\n{_P0_INSTRUCTION}"


def _p1(excerpt: str) -> str:
    return (
        f"{_EXCERPT_HEADER}\n\n{excerpt}\n\n"
        "Classify the overall tone of this passage as positive, negative, or "
        f"neutral for the company.\n{_RIGID_CONTRACT}"
    )


def _p2(excerpt: str) -> str:
    return (
        f"{_EXCERPT_HEADER}\n\n{excerpt}\n\n{_RUBRIC}\n{_RIGID_CONTRACT}"
    )


def _p2b(excerpt: str) -> str:
    # P2's rubric, but BEFORE the excerpt instead of after -- isolates the
    # effect of instruction position from the effect of adding examples, so
    # the P2 -> P3 gap can be split cleanly (P2->P2b = reposition rubric,
    # P2b->P3 = add few-shot).
    return (
        f"{_RUBRIC}\n\n{_EXCERPT_HEADER}\n\n{excerpt}\n\n{_RIGID_CONTRACT}"
    )


def _p3(excerpt: str) -> str:
    return (
        f"{_RUBRIC}\n\n{_FEWSHOT}\n\n"
        f"Now classify this passage.\n{_EXCERPT_HEADER}\n\n{excerpt}\n\n"
        f"{_RIGID_CONTRACT}"
    )


PROMPTS = {"P0": _p0, "P1": _p1, "P2": _p2, "P2b": _p2b, "P3": _p3}

TOTAL_PER_FIRM = len(PROMPTS) * len(QUESTIONS) * sum(RUNS_PER_TEMP.values())


def build_prompt(excerpt: str, prompt_id: str) -> str:
    return PROMPTS[prompt_id](excerpt)


def load_firms() -> list:
    """Smallest excerpt first -- cheapest firms complete first (matches gemma.py)."""
    return sorted((p.stem for p in CORPUS_DIR.glob("*.txt")),
                  key=lambda t: (CORPUS_DIR / f"{t}.txt").stat().st_size)


def _run_in_scope(temperature, run) -> bool:
    try:
        return int(run) < RUNS_PER_TEMP[float(temperature)]
    except (KeyError, ValueError, TypeError):
        return False


def load_matching_rows(path: Path) -> pd.DataFrame:
    """Rows within the current scope: prompt_id in PROMPTS, question in QUESTIONS,
    temperature in RUNS_PER_TEMP, run < RUNS_PER_TEMP[temperature]. Out-of-scope
    rows are preserved on disk, just not counted."""
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    df = pd.read_csv(path)
    if "prompt_id" not in df.columns:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    mask = (
        df["prompt_id"].isin(PROMPTS.keys())
        & df["question"].isin(QUESTIONS.keys())
        & df["temperature"].isin(RUNS_PER_TEMP.keys())
        & df.apply(lambda r: _run_in_scope(r["temperature"], r["run"]), axis=1)
    )
    return df[mask].reset_index(drop=True)


# --------------------------------------------------------------------------
# Parsing -- reports the resolution route, not just the value
# --------------------------------------------------------------------------

def classify_parse(output) -> tuple:
    """(value, route). route in {exact, alias, substring, fuzzy, default}.
    Same resolution ladder as gemma.digitize_sentiment, instrumented."""
    key = str(output).strip().lower()
    if key in SENTIMENT_MAP:
        return SENTIMENT_MAP[key], "exact"
    if key in SENTIMENT_ALIASES:
        return SENTIMENT_MAP[SENTIMENT_ALIASES[key]], "alias"
    for word, val in SENTIMENT_MAP.items():
        if word in key:
            return val, "substring"
    close = difflib.get_close_matches(key, SENTIMENT_MAP.keys(), n=1, cutoff=0.8)
    if close:
        return SENTIMENT_MAP[close[0]], "fuzzy"
    return SENTIMENT_MAP["neutral"], "default"


def digitize_sentiment(output) -> int:
    return classify_parse(output)[0]


# --------------------------------------------------------------------------
# Sentiment-token log-probabilities (the logit-margin instrumentation)
# --------------------------------------------------------------------------

def resolve_sentiment_token_ids(tokenizer) -> dict:
    """word -> sorted list of candidate first-token ids. Covers the leading-space
    and capitalised realisations a chat template can produce at the answer
    position. The audit dump in record_logit_margins() cross-checks this against
    the tokens the model actually puts mass on."""
    out = {}
    for word in SENTIMENT_MAP:
        ids = set()
        for variant in (word, " " + word, word.capitalize(), " " + word.capitalize()):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if enc:
                ids.add(int(enc[0]))
        out[word] = sorted(ids)
    return out


def _to_numpy(logprobs):
    """mlx arrays can be bf16, which np.asarray refuses (PEP-3118 itemsize
    mismatch). Route through float32 when that happens; pass plain arrays
    (tests) straight through."""
    import numpy as np

    try:
        return np.asarray(logprobs, dtype=float)
    except (RuntimeError, TypeError):
        import mlx.core as mx

        return np.array(logprobs.astype(mx.float32)).astype(float)


def _lp_for_word(logprobs, ids) -> float:
    """max log-prob over a word's candidate token ids (a word can be reached by
    more than one first-token id; the model's mass may sit on any of them)."""
    return float(max(float(logprobs[i]) for i in ids)) if ids else float("nan")


def record_logit_margins(firm: str, prompt_id: str, logprobs, tokenizer,
                         token_ids: dict) -> None:
    """Append one row per (firm, prompt_id) to LOGIT_CSV. Idempotent: skips if the
    pair is already recorded. `logprobs` is the log-softmax vector over the vocab
    at the first answer token (see CachedGemmaSession.answer_logprobs)."""
    import json

    import numpy as np

    if LOGIT_CSV.exists():
        done = pd.read_csv(LOGIT_CSV, usecols=["firm", "prompt_id"])
        if ((done["firm"] == firm) & (done["prompt_id"] == prompt_id)).any():
            return

    logprobs = _to_numpy(logprobs)
    lp = {w: _lp_for_word(logprobs, ids) for w, ids in token_ids.items()}
    probs = {w: float(np.exp(v)) for w, v in lp.items()}
    ordered = sorted(lp.values(), reverse=True)
    margin_logprob = ordered[0] - ordered[1]
    p_ordered = sorted(probs.values(), reverse=True)
    margin_prob = p_ordered[0] - p_ordered[1]

    arr = np.asarray(logprobs, dtype=float)
    top5_idx = arr.argsort()[-5:][::-1]
    top5 = [(tokenizer.decode([int(i)]), round(float(arr[i]), 4)) for i in top5_idx]
    argmax_id = int(top5_idx[0])
    argmax_str = tokenizer.decode([argmax_id])
    argmax_is_sentiment = classify_parse(argmax_str)[1] in ("exact", "substring")

    row = {
        "firm": firm, "prompt_id": prompt_id,
        "logprob_positive": lp["positive"], "logprob_neutral": lp["neutral"],
        "logprob_negative": lp["negative"],
        "p_positive": probs["positive"], "p_neutral": probs["neutral"],
        "p_negative": probs["negative"],
        "margin_logprob": margin_logprob, "margin_prob": margin_prob,
        "argmax_token_id": argmax_id, "argmax_token_str": argmax_str,
        "p_argmax": float(np.exp(arr[argmax_id])),
        "argmax_is_sentiment": argmax_is_sentiment,
        "top5_tokens": json.dumps(top5),
    }
    pd.DataFrame([row]).to_csv(LOGIT_CSV, mode="a",
                              header=not LOGIT_CSV.exists(), index=False)


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

def _seed_for(firm: str, prompt_id: str, temperature: float, run: int) -> int:
    return zlib.crc32(f"{firm}|{prompt_id}|{temperature}|{run}".encode())


def process_firm(firm: str, make_session, tokenizer, token_ids: dict) -> None:
    excerpt = (CORPUS_DIR / f"{firm}.txt").read_text(encoding="utf-8")
    tmp_path = RESULTS_DIR / f"{firm}.tmp.csv"
    final_path = RESULTS_DIR / f"{firm}.csv"

    if final_path.exists():
        if len(load_matching_rows(final_path)) == TOTAL_PER_FIRM:
            return
        if tmp_path.exists():
            raise RuntimeError(
                f"{firm}: both {final_path.name} and {tmp_path.name} exist -- "
                "inconsistent state, resolve manually before re-running"
            )
        os.rename(final_path, tmp_path)

    existing = set()
    for _, r in load_matching_rows(tmp_path).iterrows():
        existing.add((r["prompt_id"], r["question"],
                      float(r["temperature"]), int(r["run"])))

    import mlx.core as mx

    try:
        t0 = time.time()
        for prompt_id in PROMPTS:
            for qkey, qspec in QUESTIONS.items():
                pending = [
                    (prompt_id, qkey, temp, run)
                    for temp in TEMPERATURES
                    for run in range(RUNS_PER_TEMP[temp])
                    if (prompt_id, qkey, temp, run) not in existing
                ]
                need_logits = not _logit_row_exists(firm, prompt_id)
                if not pending and not need_logits:
                    continue

                session = make_session(build_prompt(excerpt, prompt_id))

                if need_logits:
                    record_logit_margins(firm, prompt_id,
                                         session.answer_logprobs(),
                                         tokenizer, token_ids)

                for temp in TEMPERATURES:
                    temp_outputs = []
                    for run in range(RUNS_PER_TEMP[temp]):
                        key = (prompt_id, qkey, temp, run)
                        if key in existing:
                            continue
                        mx.random.seed(_seed_for(firm, prompt_id, temp, run))
                        output = session.generate(qspec["max_tokens"], temp)
                        temp_outputs.append(output)
                        row = {"firm": firm, "prompt_id": prompt_id,
                               "question": qkey, "model": MODEL_LABEL,
                               "temperature": temp, "run": run, "output": output}
                        pd.DataFrame([row]).to_csv(
                            tmp_path, mode="a",
                            header=not tmp_path.exists(), index=False)
                    if temp == 0.0 and len(set(temp_outputs)) > 1:
                        raise RuntimeError(
                            f"DETERMINISM VIOLATION: {firm}/{prompt_id} temp=0.0 "
                            f"produced {len(set(temp_outputs))} distinct outputs: "
                            f"{set(temp_outputs)}"
                        )
                del session

        os.rename(tmp_path, final_path)
        print(f"[{MODEL_LABEL}:prompteng] {firm} done in {time.time()-t0:.0f}s")
    except Exception as e:
        print(f"[{MODEL_LABEL}:prompteng] [FAILED] {firm}: {type(e).__name__}: {e}")
        traceback.print_exc()
        # partial tmp_path stays -- resumes from here next run


def _logit_row_exists(firm: str, prompt_id: str) -> bool:
    if not LOGIT_CSV.exists():
        return False
    done = pd.read_csv(LOGIT_CSV, usecols=["firm", "prompt_id"])
    return bool(((done["firm"] == firm) & (done["prompt_id"] == prompt_id)).any())


def _firm_complete(firm: str) -> bool:
    path = RESULTS_DIR / f"{firm}.csv"
    return path.exists() and len(load_matching_rows(path)) == TOTAL_PER_FIRM


def run_all(limit: int = None) -> None:
    """Load Gemma once (if any firm is pending), then process every not-yet-complete
    firm. Apple Silicon + mlx + mlx_vlm only."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    from .gemma_cache import CachedGemmaSession

    firms = load_firms()
    if limit:
        firms = firms[:limit]
    pending = [f for f in firms if not _firm_complete(f)]
    print(f"[{MODEL_LABEL}:prompteng] {len(firms) - len(pending)}/{len(firms)} "
          f"firms complete ({TOTAL_PER_FIRM} rows/firm), {len(pending)} remaining\n")
    if not pending:
        return

    import gc

    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_vlm import load

    local_path = snapshot_download(GEMMA_REPO, revision=GEMMA_REVISION)
    model, processor = load(local_path)
    tokenizer = getattr(processor, "tokenizer", processor)
    token_ids = resolve_sentiment_token_ids(tokenizer)
    print(f"Gemma loaded ({GEMMA_REPO} @ {GEMMA_REVISION[:12]})")
    print(f"sentiment token ids: {token_ids}\n")

    def make_session(prompt: str):
        return CachedGemmaSession(model, processor, prompt)

    t_start = time.time()
    for firm in pending:
        process_firm(firm, make_session, tokenizer, token_ids)
    print(f"\nDone this session in {(time.time()-t_start)/60:.1f}min")

    del model, processor
    gc.collect()
    _ = mx  # silence unused when the loop body raises early
