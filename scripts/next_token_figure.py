#!/usr/bin/env python3
"""Next-token predictions of Gemma-4, run locally via MLX.

Two modes, mirroring the book figure this is ported from:

    python scripts/next_token_figure.py
        -> runs the default sentence and saves the diagram (tokens, their
           probability vectors, and the top-5 continuations) to figures/.

    python scripts/next_token_figure.py "The capital of France is"
        -> prints just the top-5 next tokens and their probabilities, and
           draws nothing.

    python scripts/next_token_figure.py --chat "reply with a weekday: the second day of the week is"
        -> same, but asks the instruction-tuned model rather than continuing
           the text. Instruction-shaped prompts need this: raw, that sentence
           continues with ' the' (p=0.43); templated, it answers 'Tuesday'
           (p=0.99).

Apple Silicon only -- MLX is Mac-only. Requires mlx, mlx-vlm>=0.6.4,
huggingface_hub (see requirements.txt's platform-marked lines). Downloads the
pinned unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit weights on first run (~15GB), the
same checkpoint as scripts/run_protocol_gemma.py. Pass --model (with
--revision none) to try a smaller MLX model instead.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.providers import gemma_nexttoken as nt


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="*",
                   help=f"sentence to feed the model (default: {nt.DEFAULT_TEXT!r}). "
                        "If given, only the top-k next tokens are printed -- no figure.")
    p.add_argument("--model", default=nt.GEMMA_REPO, help="MLX model repo id")
    p.add_argument("--revision", default=nt.GEMMA_REVISION,
                   help="pinned revision of --model; pass 'none' to take whatever HEAD is")
    p.add_argument("--chat", action="store_true",
                   help="wrap the text in the model's chat template, i.e. ask the "
                        "instruction-tuned model to answer rather than continue. Use this "
                        "for instruction-shaped prompts ('reply with a weekday: ...'), "
                        "which raw continuation does not obey")
    p.add_argument("--top-k", type=int, default=nt.DEFAULT_TOP_K)
    p.add_argument("--out", default=str(nt.DEFAULT_FIG_PATH), help="figure output path")
    return p.parse_args()


def main():
    args = parse_args()

    text = " ".join(args.text) if args.text else nt.DEFAULT_TEXT
    make_plot = not args.text
    revision = None if args.revision.lower() in ("none", "") else args.revision

    model, processor = nt.load_gemma(args.model, revision)
    tokens, ids, probs = nt.token_probs(model, processor, text, chat=args.chat)
    predictions = nt.top_k(probs[-1], processor, args.top_k)

    if not make_plot:
        print(nt.format_top_k(text, predictions))
        return

    out_path = nt.plot_figure(tokens, ids, probs, predictions, args.out)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
