#!/usr/bin/env python3
"""Part 2 -- Sentiment protocol, Gemma run locally (two temperature
conditions). Reproduces Figure 3 (right).

Cross-platform entry point -- dispatches to one of two backends so the same
command works on macOS/Apple Silicon and Linux/CUDA (see #17):
  - mlx  (gemma.py + gemma_cache.py): Apple Silicon only, MLX/Metal.
    Requires mlx, mlx-vlm>=0.6.4, huggingface_hub (platform-marked in
    requirements.txt so they're a no-op to install elsewhere).
  - cuda (gemma_cuda.py): Linux/CUDA, plain venv + pip, transformers +
    bitsandbytes + accelerate (see README's Reproducibility section).
    Verified live on a real CUDA box (2x RTX 3060 12GB) by @larsvilhuber,
    PR #18 -- bare metal, no Docker needed; CUDA/cuDNN come from the pip
    wheels (torch's own cu12x build, bitsandbytes' prebuilt binaries), not
    a separately-installed toolkit.
--backend auto (default) picks mlx on Darwin/arm64, cuda otherwise.

Both backends use the SAME pending-firm/resumability/regression/plotting
code in gemma.py -- only the model load and per-prompt generate() call
differ. Downloads the pinned model weights on first run (~15GB for the MLX
4-bit build; CUDA loads the full-precision checkpoint, ~50GB+, and
quantizes on load). See README.md.

Usage:
    python scripts/run_protocol_gemma.py
    python scripts/run_protocol_gemma.py --backend cuda --precision 4bit --device auto
    python scripts/run_protocol_gemma.py --n-runs 5 --corpus-dir data/sec_filings/item1_and_item1a_excerpts
"""
import argparse
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.paths import NO_EXCERPTS_HINT
from llm_randomness.providers import gemma as gm


def default_backend() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mlx"
    return "cuda"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus-dir", default=str(gm.CORPUS_DIR))
    p.add_argument("--results-dir", default=str(ROOT / "results_gemma"))
    p.add_argument("--output-dir", default=str(ROOT / "data"),
                    help="where the combined CSV, regression table, and t-stat figures are written "
                         "(default: data/, which is tracked by git -- point elsewhere, e.g. a "
                         "run-specific directory, to avoid overwriting the committed copies)")
    p.add_argument("--n-runs", type=int, default=gm.N_RUNS, help="repeated calls per firm PER TEMPERATURE")
    p.add_argument("--skip-regression", action="store_true",
                    help="only run generation + combine, skip returns/regression/plot")
    p.add_argument("--backend", choices=["auto", "mlx", "cuda"], default="auto",
                    help="auto picks mlx on Apple Silicon macOS, cuda otherwise")
    p.add_argument("--precision", choices=["4bit", "8bit", "bf16"], default="4bit",
                    help="cuda backend only -- not fp16, Gemma overflows in float16")
    p.add_argument("--device", default="auto",
                    help="cuda backend only -- device_map value, 'auto' splits across visible GPUs")
    return p.parse_args()


def main():
    args = parse_args()
    backend = default_backend() if args.backend == "auto" else args.backend

    gm.ROOT = ROOT
    gm.CORPUS_DIR = Path(args.corpus_dir)
    gm.RESULTS_DIR = Path(args.results_dir)
    gm.DATA_DIR = Path(args.output_dir)
    gm.N_RUNS = args.n_runs
    # TOTAL_PER_FIRM is derived at import time -- must be recomputed in lockstep, or a
    # short run (e.g. --n-runs 1 for a smoke test) can never reach "complete".
    gm.TOTAL_PER_FIRM = len(gm.QUESTIONS) * len(gm.TEMPERATURES) * gm.N_RUNS

    n_files = len(list(gm.CORPUS_DIR.glob("*.txt")))
    print(f"backend: {backend}")
    print(f"{n_files} firm excerpts found at {gm.CORPUS_DIR.resolve()}")
    print(f"Results will be written to {gm.RESULTS_DIR.resolve()}")
    print(f"Combined CSV/regressions/figures will be written to {gm.DATA_DIR.resolve()}")
    if n_files == 0:
        raise SystemExit(f"No excerpts found at {gm.CORPUS_DIR.resolve()}. {NO_EXCERPTS_HINT}")

    if backend == "mlx":
        gm.run_all()
    else:
        from llm_randomness.providers import gemma_cuda as gc
        gc.run_all_cuda(precision=args.precision, device=args.device)

    gm.combine_results()

    if not args.skip_regression:
        sent_df, returns = gm.prepare_sentiment_frame()
        reg_df = gm.run_regressions(sent_df, returns)
        gm.plot_tstat_distributions(reg_df)


if __name__ == "__main__":
    main()
