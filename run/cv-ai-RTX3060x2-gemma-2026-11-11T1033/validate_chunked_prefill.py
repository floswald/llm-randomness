#!/usr/bin/env python3
"""Validate CudaGemmaSession with MLX-style chunked prefill (PREFILL_STEP_SIZE=2048).

Per firm: chunked session init (time, peak GPU memory), T=0 determinism over
repeated calls, and -- for firms that one-pass prefill can handle -- T=0 output
and first-token log-probs vs a one-pass prefill session built from the same
class (chunking disabled by setting PREFILL_STEP_SIZE to a huge value).

Firms: CPT, CSX (validated before), GIS (OOMed with one-pass prefill in run
cv-ai-RTX3060x2-gemma-2026-11-11T1033), ORLY (largest excerpt, 98 KB).
Writes validate_chunked_prefill.json next to this script.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from llm_randomness.providers import gemma as gm  # noqa: E402
from llm_randomness.providers import gemma_cuda as gc  # noqa: E402

FIRMS = ["CPT", "CSX", "GIS", "ORLY"]
ONE_PASS_FIRMS = {"CPT", "CSX"}
N_DET = 10


def peak():
    return {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
            for i in range(torch.cuda.device_count())}


def reset_peak():
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def main():
    torch.manual_seed(0)
    max_tokens = gm.QUESTIONS["sentiment"]["max_tokens"]
    corpus = ROOT / "item1_and_item1a_excerpts"
    t0 = time.time()
    model, processor = gc.load_model("4bit", "auto")
    res = {"load_seconds": round(time.time() - t0, 1), "prefill_step_size": gc.PREFILL_STEP_SIZE,
           "after_load_allocated_gib": {f"cuda:{i}": round(torch.cuda.memory_allocated(i) / 2**30, 2)
                                        for i in range(torch.cuda.device_count())},
           "firms": {}}
    print(f"loaded in {res['load_seconds']}s", flush=True)

    for firm in FIRMS:
        prompt = gm.build_prompt((corpus / f"{firm}.txt").read_text(encoding="utf-8"), "sentiment")
        r = {}
        torch.cuda.empty_cache()
        reset_peak()
        t = time.time()
        try:
            sess = gc.CudaGemmaSession(model, processor, prompt)
        except torch.OutOfMemoryError as e:
            r["chunked_prefill"] = f"OOM: {str(e)[:200]}"
            res["firms"][firm] = r
            print(firm, json.dumps(r), flush=True)
            continue
        r["n_prompt_tokens"] = sess._n_prefix + 1
        r["chunked_prefill_seconds"] = round(time.time() - t, 2)
        r["chunked_prefill_peak_gib"] = peak()
        times, outs = [], []
        for _ in range(N_DET):
            t = time.time()
            outs.append(sess.generate(max_tokens, 0.0))
            times.append(time.time() - t)
        r["chunked_T0_outputs"] = {o: outs.count(o) for o in set(outs)}
        r["chunked_T0_deterministic"] = len(set(outs)) == 1
        r["seconds_per_call_mean"] = round(sum(times) / len(times), 3)
        r["peak_incl_decode_gib"] = peak()
        lp_c = sess.answer_logprobs()
        del sess
        torch.cuda.empty_cache()

        if firm in ONE_PASS_FIRMS:
            saved = gc.PREFILL_STEP_SIZE
            gc.PREFILL_STEP_SIZE = 10**9   # one pass, i.e. the 1fc8773 behaviour
            try:
                one = gc.CudaGemmaSession(model, processor, prompt)
                out1 = one.generate(max_tokens, 0.0)
                lp_1 = one.answer_logprobs()
                del one
            finally:
                gc.PREFILL_STEP_SIZE = saved
            torch.cuda.empty_cache()
            idx = torch.topk(lp_1, 1000).indices
            dec = processor.tokenizer.decode
            r["one_pass_T0_output"] = out1
            r["T0_chunked_equals_one_pass"] = out1 == outs[0]
            r["first_token_argmax_equal"] = int(lp_c.argmax()) == int(lp_1.argmax())
            r["first_token_logprob_max_abs_diff_top1000"] = round(float((lp_c[idx] - lp_1[idx]).abs().max()), 5)
            r["first_token_top5_chunked"] = [(dec([i]), round(float(lp_c[i]), 4)) for i in torch.topk(lp_c, 5).indices]
            r["first_token_top5_one_pass"] = [(dec([i]), round(float(lp_1[i]), 4)) for i in torch.topk(lp_1, 5).indices]
        res["firms"][firm] = r
        print(firm, json.dumps(r, ensure_ascii=False), flush=True)

    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
