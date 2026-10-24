"""Sampled-continuation variety -- Gemma-2-2B run locally via MLX.

Companion to gemma_nexttoken.py (which runs the much larger pinned Gemma-4
MoE checkpoint). That module asks "what's the single most likely next
token"; this one asks the follow-up: "if I actually sample from that
distribution (temperature > 0) and keep going for a few words, how
different do the resulting sentences look?" It's the book-figure trick of
showing one sentence stem fanning out into N independently-sampled
continuations.

Sampling recipe (frequency_penalty=2.0, max_tokens=50) and model choice are
ported from the same demo in stephencwelch/ai_book's mech-interp notebook
(there: Gemma-2-2B via transformer_lens; here: the MLX port
mlx-community/gemma-2-2b-it-4bit, run via mlx_lm). Gemma-2-2B is used
deliberately rather than this repo's much larger pinned Gemma-4 MoE instruct
checkpoint (see gemma_nexttoken.py): that checkpoint does not raw-complete
this stem at all, even with the frequency penalty -- it degenerates into
token salad. Gemma-2-2B raw-completes it fine, matching the notebook.

First-word diversity no longer depends on temperature: sample_continuations_seeded()
forces each continuation's first token to a specific top-k pick (see
next_token_topk/plot_tuning_comparison -- one continuation per bar of
gemma2_instruction_tuning_topk.png), rather than hoping free sampling lands
on all of them. That means temperature only has to keep the *rest* of each
sentence fluent, so it's set to 0.8, not the 1.3 an earlier version needed
to get spread out of unseeded sampling (at 1.3, un-forced continuations
often degenerated into token salad -- "dueoe guarded", CJK glyphs mid-word).
--free-sample (sentence_variants.py) still samples every continuation from
scratch rather than forcing the first token; raise --temperature by hand if
using that path and the output collapses onto one token.

Uses mlx_lm (text-only), not mlx_vlm (the multimodal wrapper gemma_nexttoken
needs for the VLM checkpoint) -- simpler API, and all that's needed here.

Requires mlx + mlx-lm + huggingface_hub -- Apple Silicon only.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

GEMMA2_REPO = "mlx-community/gemma-2-2b-it-4bit"
GEMMA2_REVISION = "2c715097ff9c081a6ac1e5cd239e2ac756b5bd99"   # pinned for reproducibility

GEMMA2_BASE_REPO = "mlx-community/gemma-2-2b-4bit"             # not instruction-tuned
GEMMA2_BASE_REVISION = "2da7060bea6e767e27d7a776f834071ba69bd3ba"  # pinned for reproducibility

DEFAULT_TEXT = "The reliability of Wikipedia is very"
DEFAULT_N = 10
DEFAULT_MAX_TOKENS = 50
DEFAULT_TEMPERATURE = 0.8
DEFAULT_FREQUENCY_PENALTY = 2.0
DEFAULT_SEED = 1
DEFAULT_FIG_PATH = ROOT / "figures" / "gemma_sentence_variants.png"


def load_gemma2(repo: str = GEMMA2_REPO, revision: str | None = GEMMA2_REVISION):
    """Download (or reuse the cached copy of) the pinned weights and load them.

    A `repo` without a matching pinned revision must be loaded at whatever
    HEAD is, so pass revision=None.
    """
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    local_path = snapshot_download(repo, revision=revision)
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
    [(token_str, token_id, prob)], best first -- the mlx_lm equivalent of
    gemma_nexttoken.top_k(). `token_id` is the raw vocabulary id (not just
    the decoded string), so callers can force-feed it as the first token of
    a continuation -- see sample_continuations_seeded()."""
    import mlx.core as mx
    import numpy as np

    ids = tokenizer.encode(text)
    logits = model(mx.array([ids]))
    probs = np.array(mx.softmax(logits[0, -1].astype(mx.float32), axis=-1))
    idx = np.argsort(probs)[::-1][:k]
    return [(tokenizer.decode([int(i)]).strip(), int(i), float(probs[i])) for i in idx]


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


def plot_tuning_comparison(base_topk: list, it_topk: list,
                            base_label: str = "Gemma\ngemma-2-2b",
                            it_label: str = "Instruction Tuned Gemma\ngemma-2-2b-it",
                            out_path=None):
    """Reproduce the book's Figure 7.7: side-by-side horizontal bar charts of
    the top-k next-token probabilities for the base vs. instruction-tuned
    model, bars colored by rank on a viridis gradient (darkest = rank 1)."""
    import matplotlib.pyplot as plt

    if out_path is None:
        out_path = ROOT / "figures" / "gemma2_instruction_tuning_topk.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    k = max(len(base_topk), len(it_topk))
    cmap = plt.get_cmap("viridis")
    colors = [cmap(1 - i / max(k - 1, 1)) for i in range(k)]  # rank 1 = darkest

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, topk, label in zip(axes, (base_topk, it_topk), (base_label, it_label)):
        tokens = [t for t, _id, _p in topk][::-1]
        probs = [p for _t, _id, p in topk][::-1]
        bar_colors = colors[:len(topk)][::-1]
        ax.barh(tokens, probs, color=bar_colors)
        for y, p in enumerate(probs):
            ax.text(p + max(probs) * 0.02, y, f"{p:.4f}", va="center", fontsize=9, color="#444")
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_xlim(0, max(probs) * 1.2)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle('Next-token distribution after "The reliability of Wikipedia is very"',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_single_topk(topk: list, model_name: str = "gemma-2-2b-it",
                      out_path=None, figsize: tuple = (16, 9)):
    """Single-panel horizontal bar chart of top-k next-token probabilities,
    bars colored by rank on a viridis gradient (darkest = rank 1).
    Default figsize is 16:9 for slide use."""
    import matplotlib.pyplot as plt

    if out_path is None:
        out_path = ROOT / "figures" / "gemma2_it_topk_169.png"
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
        ax.text(p + max(probs) * 0.02, y, f"{p:.3f}", va="center", fontsize=20, color="#444")
    ax.tick_params(axis="y", labelsize=20)
    ax.set_xlim(0, max(probs) * 1.2)
    ax.xaxis.set_visible(False)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.text(0.9, 0.1, f"({model_name})", transform=ax.transAxes, fontsize=20, color="black",
            ha="right", va="bottom")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
