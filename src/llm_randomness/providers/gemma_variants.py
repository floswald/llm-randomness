"""Sampled-continuation variety -- Gemma-2-2B run locally via MLX.

Asks the follow-up to "what's the single most likely next token": "if I actually sample from that
distribution (temperature > 0) and keep going for a few words, how
different do the resulting sentences look?" It's the book-figure trick of
showing one sentence stem fanning out into N independently-sampled
continuations.

Sampling recipe (frequency_penalty=2.0, max_tokens=50) and model choice are
ported from the same demo in stephencwelch/ai_book's mech-interp notebook
(there: Gemma-2-2B via transformer_lens; here: the MLX port
mlx-community/gemma-2-2b-it-4bit, run via mlx_lm). Gemma-2-2B is used
deliberately rather than this repo's much larger pinned Gemma-4 MoE instruct
checkpoint (see gemma.py): that checkpoint does not raw-complete
this stem at all, even with the frequency penalty -- it degenerates into
token salad. Gemma-2-2B raw-completes it fine, matching the notebook.

First-word diversity no longer depends on temperature: sample_continuations_seeded()
forces each continuation's first token to a specific top-k pick (see
next_token_topk -- one continuation per bar of
next_token_topk_gemma2.pdf), rather than hoping free sampling lands
on all of them. That means temperature only has to keep the *rest* of each
sentence fluent, so it's set to 0.8, not the 1.3 an earlier version needed
to get spread out of unseeded sampling (at 1.3, un-forced continuations
often degenerated into token salad -- "dueoe guarded", CJK glyphs mid-word).
--free-sample (sentence_variants.py) still samples every continuation from
scratch rather than forcing the first token; raise --temperature by hand if
using that path and the output collapses onto one token.

Uses mlx_lm (text-only), not mlx_vlm (the multimodal wrapper gemma.py
needs for the VLM checkpoint) -- simpler API, and all that's needed here.

Gemma 4 for comparison: gemma4_next_token_topk() gives the same top-k next-token
probabilities for the paper's Gemma 4 checkpoint. As a chat model it cannot continue a
raw stem, so the stem is pre-filled as the start of its reply to GEMMA4_INSTRUCTION
(after the chat template's empty thought block). The wording matters: with the stem
repeated in the instruction, Gemma 4 opens its reply in bold and "**" takes almost all
of the probability.

Requires mlx + mlx-lm (Gemma 2) or mlx-vlm (Gemma 4) + huggingface_hub -- Apple
Silicon only.
"""
from pathlib import Path

from ..models import MODELS, model_path

ROOT = Path(__file__).resolve().parents[3]

GEMMA2_REPO = "mlx-community/gemma-2-2b-it-4bit"
GEMMA2_REVISION = MODELS[GEMMA2_REPO]   # pinned for reproducibility (models.py)


DEFAULT_TEXT = "The reliability of Wikipedia is very"
DEFAULT_N = 10
DEFAULT_MAX_TOKENS = 50
DEFAULT_TEMPERATURE = 0.8
DEFAULT_FREQUENCY_PENALTY = 2.0
DEFAULT_SEED = 1
DEFAULT_FIG_PATH = ROOT / "figures" / "gemma_sentence_variants.pdf"

GEMMA4_INSTRUCTION = "Continue this sentence."


def load_gemma2(repo: str = GEMMA2_REPO, revision: str | None = GEMMA2_REVISION):
    """Load the weights: pinned repos from data/models/ (downloaded if missing), others
    from the Hugging Face cache.

    A `repo` without a matching pinned revision must be loaded at whatever
    HEAD is, so pass revision=None.
    """
    from mlx_lm import load

    local_path = model_path(repo, revision)
    return load(local_path)


def sample_continuations(model, tokenizer, text: str = DEFAULT_TEXT, n: int = DEFAULT_N,
                          max_tokens: int = DEFAULT_MAX_TOKENS,
                          temperature: float = DEFAULT_TEMPERATURE,
                          frequency_penalty: float = DEFAULT_FREQUENCY_PENALTY) -> list:
    """Draw `n` independent samples continuing `text` as literal raw
    continuation (the tokenizer adds BOS on its own), each up to `max_tokens`
    tokens (stopped early on EOS). Returns a list of decoded continuation
    strings (the stem itself is not included)."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    ids = tokenizer.encode(text)
    eos_ids = set(tokenizer.eos_token_ids) if hasattr(tokenizer, "eos_token_ids") \
        else {tokenizer.eos_token_id}

    continuations = []
    for _ in range(n):
        sampler = make_sampler(temp=temperature)
        processors = make_logits_processors(frequency_penalty=frequency_penalty)
        tokens = []
        for token, _ in generate_step(mx.array(ids), model, max_tokens=max_tokens,
                                       sampler=sampler, logits_processors=processors):
            if token in eos_ids:
                break
            tokens.append(token)
        continuations.append(tokenizer.decode(tokens))
    return continuations


def format_variants(text: str, continuations: list, temperature: float) -> str:
    """The stdout report: the stem once, then one sampled continuation per line."""
    lines = [f"{text!r} @ temperature={temperature} -> {len(continuations)} sampled continuations:"]
    for i, cont in enumerate(continuations, start=1):
        lines.append(f"  {i:>2}. {text} {cont.strip()}")
    return "\n".join(lines)


def _first_clause(cont: str, max_words: int = 14) -> str:
    """First line, truncated to `max_words` words, trailing '...' -- the book
    figure (7.6) shows one short clause per continuation, not the full 50
    sampled tokens."""
    first_line = cont.strip().split("\n")[0]
    words = first_line.split()
    return " ".join(words[:max_words])


def plot_variants(text: str, continuations: list, temperature: float,
                   out_path=DEFAULT_FIG_PATH):
    """Reproduce the book's Figure 7.6 layout: the stem printed once on the
    left (vertically centered against the stack), each sampled continuation
    on its own row to its right, colored by a viridis gradient over rank and
    ending in '...'. Saves to `out_path`."""
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(continuations)
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]  # rank 1 (first row) = darkest

    fig_h = (1.2 + 0.54 * n) * 1.27
    fig, ax = plt.subplots(figsize=(13, fig_h))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n + 2)

    cont_x = 0.4
    ax.text(0.2, n + 1.2, f"{text} ...", fontsize=21.83, fontweight="bold",
             color="#222222", ha="left", va="center")

    for i, (cont, c) in enumerate(zip(continuations, colors)):
        y = n - i
        ax.text(cont_x, y, f"{_first_clause(cont)}...", fontsize=21, fontweight="bold",
                 color=c, ha="left", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def next_token_topk(model, tokenizer, text: str = DEFAULT_TEXT, k: int = 10) -> list:
    """Top-k next tokens after `text` (raw continuation), as
    [(token_str, token_id, prob)], best first. `token_id` is the raw vocabulary id (not just
    the decoded string), so callers can force-feed it as the first token of
    a continuation -- see sample_continuations_seeded()."""
    import mlx.core as mx
    import numpy as np

    ids = tokenizer.encode(text)
    logits = model(mx.array([ids]))
    probs = np.array(mx.softmax(logits[0, -1].astype(mx.float32), axis=-1))
    idx = np.argsort(probs)[::-1][:k]
    return [(tokenizer.decode([int(i)]).strip(), int(i), float(probs[i])) for i in idx]


def load_gemma4():
    """The paper's pinned Gemma 4 checkpoint (see gemma.py), via mlx_vlm."""
    from mlx_vlm import load

    from .gemma import GEMMA_REPO, GEMMA_REVISION

    return load(model_path(GEMMA_REPO, GEMMA_REVISION))


def gemma4_next_token_topk(model, processor, text: str = DEFAULT_TEXT, k: int = 10,
                           instruction: str = GEMMA4_INSTRUCTION) -> list:
    """Top-k next tokens after `text` for Gemma 4, as [(token_str, token_id, prob)],
    best first. `text` is pre-filled as the start of the model's reply to `instruction`
    (see the module docstring), so this is the distribution its first sampled token
    after the stem is drawn from."""
    import mlx.core as mx
    import numpy as np
    from mlx_vlm.generate import generate_step
    from mlx_vlm.sample_utils import make_sampler

    tok = getattr(processor, "tokenizer", processor)
    messages = [{"role": "user", "content": instruction}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + text
    ids = tok.encode(prompt, add_special_tokens=False)
    for _token, logprobs in generate_step(mx.array([ids]), model, None, None, max_tokens=1,
                                          sampler=make_sampler(temp=0.0)):
        probs = np.array(mx.softmax(logprobs.reshape(-1).astype(mx.float32)))
        break
    idx = np.argsort(probs)[::-1][:k]
    return [(tok.decode([int(i)]).strip(), int(i), float(probs[i])) for i in idx]


def sample_continuations_seeded(model, tokenizer, text: str, topk: list,
                                 max_tokens: int = DEFAULT_MAX_TOKENS,
                                 temperature: float = DEFAULT_TEMPERATURE,
                                 frequency_penalty: float = DEFAULT_FREQUENCY_PENALTY,
                                 seed: int = DEFAULT_SEED) -> list:
    """The book's actual Figure 7.5 -> 7.6 pipeline: force each continuation to
    start with one of `topk`'s tokens (as returned by next_token_topk, so its
    token_id is used directly -- not re-tokenized from the decoded string,
    which could pick a different piece), then sample the rest normally.
    One continuation per entry of `topk`, in the same order. Returns decoded
    continuation strings (including the forced first token, excluding the
    stem `text` itself).

    `seed` is re-set before each continuation's generation, varied by its
    rank (seed + i), so the whole batch is reproducible given `seed` while
    each continuation still draws from an independent stream."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    stem_ids = tokenizer.encode(text)
    eos_ids = set(tokenizer.eos_token_ids) if hasattr(tokenizer, "eos_token_ids") \
        else {tokenizer.eos_token_id}

    continuations = []
    for i, (_, seed_id, _) in enumerate(topk):
        mx.random.seed(seed + i)
        ids = stem_ids + [seed_id]
        sampler = make_sampler(temp=temperature)
        processors = make_logits_processors(frequency_penalty=frequency_penalty)
        tokens = [seed_id]
        for token, _ in generate_step(mx.array(ids), model, max_tokens=max_tokens - 1,
                                       sampler=sampler, logits_processors=processors):
            if token in eos_ids:
                break
            tokens.append(token)
        continuations.append(tokenizer.decode(tokens))
    return continuations


def plot_single_topk(topk: list, model_name: str = "gemma-2-2b-it",
                      out_path=None, figsize: tuple = (16, 9), fontsize: float = 20):
    """Single-panel horizontal bar chart of top-k next-token probabilities,
    bars colored by rank on a viridis gradient (darkest = rank 1).
    Default figsize is 16:9, which fits a slide and half a page side by side."""
    import matplotlib.pyplot as plt

    if out_path is None:
        out_path = ROOT / "figures" / "next_token_topk_gemma2.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    k = len(topk)
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(k - 1, 1)) for i in range(k)]  # rank 1 = darkest

    fig, ax = plt.subplots(figsize=figsize)
    tokens = [t for t, _id, _p in topk][::-1]
    probs = [p for _t, _id, p in topk][::-1]
    bar_colors = colors[::-1]
    ax.barh(tokens, probs, color=bar_colors)
    for y, p in enumerate(probs):
        ax.text(p + max(probs) * 0.02, y, f"{p:.3f}", va="center", fontsize=fontsize, color="#444")
    ax.tick_params(axis="y", labelsize=fontsize)
    ax.set_xlim(0, max(probs) * 1.2)
    ax.xaxis.set_visible(False)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.text(0.9, 0.1, f"({model_name})", transform=ax.transAxes, fontsize=fontsize, color="black",
            ha="right", va="bottom")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
