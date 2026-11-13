#!/usr/bin/env python3
"""Validate the KV-cached CudaGemmaSession (branch cuda-kv-cache-align) against
the uncached model.generate() path it replaces (PR #25 head cd9c146).

For each firm (shortest excerpts first, plus CPT, the firm the stopped run completed):
  (a) T=0: cached generate() == uncached greedy model.generate(), and repeated
      cached calls are identical (determinism)
  (b) first-answer-token log-probs: cached session vs a full uncached forward
  (c) timing: prefill (session init) and per-call
  (d) T=1.5: output distribution, cached+pure-temperature (new) vs
      model.generate() with the checkpoint's generation_config (old; top_k=64, top_p=0.95)

Writes validate_cuda_cache.json next to this script.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from llm_randomness.providers import gemma as gm  # noqa: E402
from llm_randomness.providers import gemma_cuda as gc  # noqa: E402


def old_generate(model, processor, prompt, max_tokens, temperature, eos_ids):
    """The PR #25 CudaGemmaSession.generate() computation, but decoded the MLX
    way (raw, stop at EOS) so strings are comparable."""
    templated = gc._apply_chat_template(processor, prompt)
    inputs = processor(text=templated, return_tensors="pt", add_special_tokens=False).to(model.device)
    kw = {"max_new_tokens": max_tokens}
    kw.update(do_sample=True, temperature=temperature) if temperature > 0 else kw.update(do_sample=False, num_beams=1)
    with torch.no_grad():
        out = model.generate(**inputs, **kw)
    toks = []
    for t in out[0, inputs["input_ids"].shape[1]:].tolist():
        if t in eos_ids:
            break
        toks.append(t)
    return processor.tokenizer.decode(toks)


def full_forward_logprobs(model, processor, prompt):
    templated = gc._apply_chat_template(processor, prompt)
    ids = processor(text=templated, return_tensors="pt", add_special_tokens=False)["input_ids"]
    dev = model.get_input_embeddings().weight.device
    with torch.no_grad():
        out = model(input_ids=ids.to(dev), use_cache=False, logits_to_keep=1)
    return torch.log_softmax(out.logits[0, -1].float(), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-firms", type=int, default=3)
    ap.add_argument("--n-det", type=int, default=10, help="repeated cached T=0 calls per firm")
    ap.add_argument("--n-hot", type=int, default=50, help="T=1.5 samples per method (first firm only)")
    ap.add_argument("--n-old-hot", type=int, default=10, help="old-path T=1.5 samples (slow, ~12s each)")
    args = ap.parse_args()

    torch.manual_seed(0)
    max_tokens = gm.QUESTIONS["sentiment"]["max_tokens"]
    corpus = ROOT / "item1_and_item1a_excerpts"
    sizes = sorted((p.stat().st_size, p.stem) for p in corpus.glob("*.txt"))
    firms = [s for _, s in sizes[: args.n_firms - 1]] + ["CPT"]

    t0 = time.time()
    model, processor = gc.load_model("4bit", "auto")
    res = {"load_seconds": round(time.time() - t0, 1), "max_tokens": max_tokens,
           "torch": torch.__version__, "firms": {}}
    print(f"loaded in {res['load_seconds']}s", flush=True)

    for k, firm in enumerate(firms):
        excerpt = (corpus / f"{firm}.txt").read_text(encoding="utf-8")
        prompt = gm.build_prompt(excerpt, "sentiment")   # exactly what process_firm() sends
        r = {}
        t = time.time()
        sess = gc.CudaGemmaSession(model, processor, prompt)
        r["n_prompt_tokens"] = sess._n_prefix + 1
        r["prefill_seconds"] = round(time.time() - t, 2)

        times, outs = [], []
        for _ in range(args.n_det):
            t = time.time()
            outs.append(sess.generate(max_tokens, 0.0))
            times.append(time.time() - t)
        r["cached_T0_outputs"] = dict(Counter(outs))
        r["cached_T0_deterministic"] = len(set(outs)) == 1
        r["cached_seconds_per_call_mean"] = round(sum(times) / len(times), 3)

        t = time.time()
        old = old_generate(model, processor, prompt, max_tokens, 0.0, sess._eos_ids)
        r["uncached_seconds_per_call"] = round(time.time() - t, 2)
        r["uncached_T0_output"] = old
        r["T0_cached_equals_uncached"] = old == outs[0]

        lp_c = sess.answer_logprobs()
        lp_f = full_forward_logprobs(model, processor, prompt)
        top_c, top_f = torch.topk(lp_c, 5), torch.topk(lp_f, 5)
        dec = processor.tokenizer.decode
        r["first_token_top5_cached"] = [(dec([i]), round(float(v), 4)) for v, i in zip(top_c.values, top_c.indices)]
        r["first_token_top5_uncached"] = [(dec([i]), round(float(v), 4)) for v, i in zip(top_f.values, top_f.indices)]
        idx = torch.topk(lp_f, 1000).indices
        r["first_token_logprob_max_abs_diff_top1000"] = round(float((lp_c[idx] - lp_f[idx]).abs().max()), 5)
        r["first_token_argmax_equal"] = int(lp_c.argmax()) == int(lp_f.argmax())

        if k == 0:
            hot = [sess.generate(max_tokens, 1.5) for _ in range(args.n_hot)]
            r["cached_T1.5_pure_temperature"] = dict(Counter(hot))
            oldhot = [old_generate(model, processor, prompt, max_tokens, 1.5, sess._eos_ids)
                      for _ in range(args.n_old_hot)]
            r["uncached_T1.5_generation_config_topk64_topp095"] = dict(Counter(oldhot))
        res["firms"][firm] = r
        print(firm, json.dumps(r, ensure_ascii=False), flush=True)
        del sess
        torch.cuda.empty_cache()

    res["max_memory_allocated_gib"] = {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                                       for i in range(torch.cuda.device_count())}
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
