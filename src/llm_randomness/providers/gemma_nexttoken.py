"""Next-token probability figure -- Gemma-4 run locally via MLX.

Takes a short sentence, runs one forward pass, and exposes the model's full
output probability vector at every prompt position plus the top-k next-token
predictions for the final position. Two uses:

  - `plot_figure()` draws the token-index / model / probability-vector diagram
    (tokens on the left, one abbreviated [vocab]-long probability row each, the
    top-5 continuations of the last row called out on the right).
  - `top_k()` alone answers "what does the model think comes next", which is
    all the CLI prints when given a sentence.

Deliberately does NOT apply the chat template. Every other Gemma path in this
repo (see gemma_cache.CachedGemmaSession) templates the prompt, because those
paths ask the instruction-tuned model a question. Here the point is raw
next-token continuation of the literal text -- templating would prepend turn
markers and change both the tokenization shown and the distribution measured.

Probabilities come from the pinned 4-bit-quantized MoE checkpoint and are
therefore quantization-noisy relative to an fp16 run: the ranking of the top
few tokens is stable, the third decimal place is not.

Requires mlx + mlx_vlm + huggingface_hub -- Apple Silicon only. Downloads the
pinned weights on first use (~15GB), same checkpoint as gemma.py.
"""
from pathlib import Path

import numpy as np

from ..models import MODELS, model_path

ROOT = Path(__file__).resolve().parents[3]

GEMMA_REPO = "unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit"
GEMMA_REVISION = MODELS[GEMMA_REPO]   # pinned for reproducibility (models.py)

DEFAULT_TEXT = "John Maynard Keynes lived"
DEFAULT_TOP_K = 5
DEFAULT_FIG_PATH = ROOT / "figures" / "gemma_next_token_predictions.png"

# Row colours, cycled over the prompt's tokens.
BASE_COLORS = ["#2e8b57", "#c0392b", "#d2691e", "#1f9fd6", "#5b2c8d", "#008b8b", "#b8860b"]
PREDICTION_COLOR = "#5b2c8d"


def load_gemma(repo: str = GEMMA_REPO, revision: str | None = GEMMA_REVISION):
    """Load the weights: pinned repos from data/models/ (downloaded if missing), others
    from the Hugging Face cache.

    A `repo` without a matching pinned revision -- e.g. a small model passed for
    fast iteration -- must be loaded at whatever HEAD is, so pass revision=None.
    """
    from mlx_vlm import load

    local_path = model_path(repo, revision)
    return load(local_path)


def token_probs(model, processor, text: str, chat: bool = False):
    """One forward pass over `text`.

    Returns (tokens, ids, probs) where `tokens` are the decoded prompt pieces,
    `ids` their vocabulary indices, and `probs` a [n_tokens, vocab] numpy array:
    row i is the model's next-token distribution given tokens 0..i.

    `chat=False` (the default) feeds the literal text -- raw continuation, which
    is what the figure illustrates. `chat=True` wraps it in the model's chat
    template first, i.e. asks the instruction-tuned model to *answer* rather than
    continue. The difference is not cosmetic for instruction-shaped prompts:
    "reply with a weekday: the second day of the week is" continues with ' the'
    (p=0.43) raw, but answers 'Tuesday' (p=0.99) templated. Under `chat=True` the
    rows include the template's own turn-marker tokens, since those are genuinely
    part of what the model conditioned on.

    BOS is prepended if the tokenizer did not add it, and its row is dropped
    afterwards so the rows line up with the words actually written in the
    sentence. The prepending is not cosmetic: this processor's tokenizer emits
    no BOS even with add_special_tokens=True, and without one Gemma degenerates
    into predicting the token it has just been shown ("The capital of France is"
    continues " is is is is"). With BOS the same prompt behaves normally. The
    chat template supplies its own BOS, which is then found rather than added.
    """
    import mlx.core as mx

    tokenizer = getattr(processor, "tokenizer", processor)

    if chat:
        from mlx_vlm.prompt_utils import apply_chat_template

        text = apply_chat_template(processor, config=model.config, prompt=text)

    ids = list(tokenizer(text)["input_ids"])

    # Identity check against the BOS id -- not a string test on the decoded token.
    # Llama's <|begin_of_text|> is recognisable by its "<|" prefix, Gemma's <bos>
    # is not, so a prefix heuristic would both fail to spot an existing BOS and
    # leave its row in the figure.
    bos_id = getattr(tokenizer, "bos_token_id", None)
    has_bos = bool(ids) and bos_id is not None and ids[0] == bos_id
    if bos_id is not None and not has_bos:
        ids = [bos_id] + ids
        has_bos = True

    out = model.language_model(mx.array([ids]))
    logits = getattr(out, "logits", out)
    probs = np.array(mx.softmax(logits.astype(mx.float32), axis=-1)[0])

    if has_bos:
        ids, probs = ids[1:], probs[1:]

    tokens = [tokenizer.decode([i]).strip() for i in ids]
    return tokens, ids, probs


def top_k(probs_row, processor, k: int = DEFAULT_TOP_K):
    """Top-k entries of a single distribution, as [(token, id, prob)], best first."""
    tokenizer = getattr(processor, "tokenizer", processor)
    probs_row = np.asarray(probs_row)
    idx = np.argsort(probs_row)[::-1][:k]
    return [(tokenizer.decode([int(i)]), int(i), float(probs_row[i])) for i in idx]


def format_top_k(text: str, predictions) -> str:
    """The stdout report: one line per prediction, token / id / probability."""
    lines = [f"{text!r} -> top {len(predictions)} next tokens:"]
    for rank, (token, token_id, p) in enumerate(predictions, start=1):
        lines.append(f"  {rank}. {token!r:<20} (id {token_id:,})  p = {p:.4f}")
    return "\n".join(lines)


def plot_figure(tokens, ids, probs, predictions, out_path=DEFAULT_FIG_PATH):
    """Draw the next-token diagram and save it to `out_path` (returns that path).

    matplotlib is imported here rather than at module scope so that the
    print-only path costs nothing.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, ConnectionPatch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_tok = len(tokens)
    vocab_size = probs.shape[-1]
    colors = [BASE_COLORS[i % len(BASE_COLORS)] for i in range(n_tok)]

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 12)
    ax.set_ylim(3.6, 9.8)
    ax.axis("off")

    ax.text(1.0, 9.5, "TOKEN INDEX", fontsize=13, fontweight="bold", color="gray", ha="center")
    ax.text(6.9, 9.5, "PREDICTIONS", fontsize=13, fontweight="bold", color="gray", ha="center")

    # token rows
    row_ys = np.linspace(8.3, 5.3, n_tok)
    for tok, tok_id, y, c in zip(tokens, ids, row_ys, colors):
        ax.text(0.3, y, tok, fontsize=15, fontweight="bold", color=c, ha="left", va="center")
        ax.text(1.6, y, f"{tok_id:,}", fontsize=12, color=c, ha="center", va="center")
        ax.annotate("", xy=(3.0, 6.8), xytext=(2.3, y),
                    arrowprops=dict(arrowstyle="->", color="gray", alpha=0.6))

    # model box
    box = FancyBboxPatch((3.1, 6.0), 1.3, 1.6, boxstyle="round,pad=0.05",
                         linewidth=2, edgecolor="black", facecolor="#f0e6d2")
    ax.add_patch(box)
    ax.text(3.75, 6.95, "Gemma", fontsize=17, fontweight="bold", ha="center")
    ax.text(3.75, 6.5, "Gemma-4-26B-A4B", fontsize=8.5, ha="center")

    # probability vectors (abbreviated) per row
    char_w = 0.082  # monospace char width at fontsize 11, in data units
    vec_start = 5.0
    for i, (y, c) in enumerate(zip(row_ys, colors)):
        ax.annotate("", xy=(vec_start, y), xytext=(4.5, 6.8),
                    arrowprops=dict(arrowstyle="->", color="gray", alpha=0.6))
        row_probs = probs[i]
        argmax_val = float(row_probs.max())
        v0, v1 = float(row_probs[0]), float(row_probs[1])
        vlast1, vlast0 = float(row_probs[-2]), float(row_probs[-1])
        prefix = f"[ {v0:.2f}  {v1:.2f}  ...  "
        ax.text(vec_start, y, prefix, fontsize=11, color=c, ha="left", va="center", family="monospace")
        argmax_x = vec_start + char_w * len(prefix)
        ax.text(argmax_x, y, f"{argmax_val:.2f}", fontsize=11, color=c, ha="left", va="center",
                family="monospace")
        if i == n_tok - 1:
            argmax_val_x = argmax_x + char_w * len(f"{argmax_val:.2f}") / 2  # centre of the value
        suffix_x = argmax_x + char_w * len(f"{argmax_val:.2f}  ")
        suffix = f"...  {vlast1:.2f}  {vlast0:.2f} ]"
        ax.text(suffix_x, y, suffix, fontsize=11, color=c, ha="left", va="center", family="monospace")
        vec_end = suffix_x + char_w * len(suffix)

    ax.annotate(f"{vocab_size:,}", xy=((vec_start + vec_end) / 2, 9.1), fontsize=12,
                color="gray", ha="center")
    ax.annotate("", xy=(vec_start, 9.0), xytext=(vec_end, 9.0),
                arrowprops=dict(arrowstyle="-", color="gray"))

    # top-k predictions for the final row, placed beside/above that row
    list_x_word = vec_end + 0.5
    list_x_prob = list_x_word + 1.3
    start_y = row_ys[len(row_ys) // 2] + 0.8
    for rank, (token, token_id, p) in enumerate(predictions):
        y = start_y - rank * 0.4
        weight = "bold" if rank == 0 else "normal"
        alpha = 1.0 if rank < 2 else 0.6
        label = f"{token.strip()} ({token_id:,})" if rank == 0 else token.strip()
        ax.text(list_x_word, y, label, fontsize=13, fontweight=weight, color=PREDICTION_COLOR,
                alpha=alpha, ha="left")
        ax.text(list_x_prob, y, f"({p:.2f})", fontsize=10, color="gray", alpha=alpha, ha="left")

    # curved connector from the last row's argmax value to the top prediction
    con = ConnectionPatch(xyA=(argmax_val_x, row_ys[-1] - 0.1), coordsA="data",
                          xyB=(list_x_word - 0.1, start_y), coordsB="data",
                          connectionstyle="arc3,rad=0.3",
                          arrowstyle="-", linestyle=":", color=PREDICTION_COLOR,
                          alpha=0.6, linewidth=1.3)
    ax.add_artist(con)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
