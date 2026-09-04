"""Prefix-cached generation for Gemma-4-26B-A4B via mlx_vlm.

One CachedGemmaSession = one fully-prefilled prompt, reused across as many
generate() calls as needed. Only the one-time prefill is eliminated; decode
cost is unchanged and inherently sequential, so this is caching, not
parallelism. Roughly 15x end-to-end on this project's workload, with the
speedup shrinking as output length grows and decode starts to dominate.

Snapshot-and-reconstruct, not trim-and-restore. Two constraints force that
design:

1. Gemma-4's 30-layer cache mixes 5 KVCache (full attention) with 25
   RotatingKVCache (sliding window = 1024). trim_prompt_cache does not
   reliably restore a RotatingKVCache once its window has wrapped, which it
   always has for these excerpts (7K-40K tokens). Forcing all 30 layers to
   plain KVCache is correct but ~13x slower to prefill, because the windowed
   layers then matmul against the full prefix only to have it masked away.
   So: prefill with the model's own fast mixed cache, snapshot each layer's
   (class, .state, .meta_state), and rebuild via Cache.from_state().

2. from_state() re-wraps the snapshot's array objects rather than copying
   them, and RotatingKVCache's decode step writes in place. Without an
   explicit copy, every generate() call overwrites the shared snapshot and
   each subsequent call starts from a more corrupted prefix. _fresh_cache()
   wraps each array in mx.array() to force an independent copy. Do not
   remove this: the failure is silent and appears only in longer
   generations (a 10-token determinism check passes; a 40-token one fails).

mlx_vlm also ships a general prefix-cache subsystem (mlx_vlm/apc.py), but
its hook is wired only into the batch path, not the single-prompt
generate() used here. Revisit only if this moves to batched generation.

Requires mlx-vlm>=0.6.4 (earlier versions have no prompt_cache support).
"""

# Provenance note (not part of the original docstring above): this file was missing
# from the repo as distributed -- run_protocol_gemma.ipynb imports it and the README
# said it ships "beside the notebook," but no copy existed in git history. A
# reconstruction was built here from call-site inference (generic mlx_vlm
# PromptCacheState + stream_generate), then replaced with this, the original file,
# supplied directly. Verified live against the real pinned weights on an M1 Pro: one
# ~42s prefill per session, then ~0.2s/call for 10 subsequent generate() calls (vs.
# ~34s/call with no measurable speedup from the reconstruction) -- clean output
# throughout, no leaked template/channel tokens. Confirms the docstring's "roughly
# 15x end-to-end" claim and the notebook's "~1 minute per firm instead of 52".

import mlx.core as mx
from mlx_vlm.generate import generate_step
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.sample_utils import make_sampler
from mlx_vlm.utils import prepare_inputs


class CachedGemmaSession:
    """One checkpoint = one (firm, question) pair's fully-prefilled prompt.
    Call .generate() as many times as needed; each call reconstructs a
    fresh cache from the untouched snapshot, so calls are fully independent."""

    def __init__(self, model, processor, question_prompt: str):
        self.model = model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)

        templated = apply_chat_template(processor, config=model.config, prompt=question_prompt)
        inputs = prepare_inputs(processor, prompts=templated, add_special_tokens=False)
        self._mask = inputs.get("attention_mask")

        ids = inputs["input_ids"].reshape(-1).tolist()
        checkpoint_ids = mx.array(ids[:-1])[None]
        self._seed_token = ids[-1]

        eos_ids = model.config.eos_token_id
        self._eos_ids = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else {eos_ids}

        cache = model.language_model.make_cache()  # the model's own fast mixed cache
        for _ in generate_step(checkpoint_ids, model, None, self._mask,
                               prompt_cache=cache, max_tokens=0):
            pass
        self._snapshot = [(type(c), c.state, c.meta_state) for c in cache]

    def _fresh_cache(self):
        # mx.array(x) forces an independent copy -- see point 2 of the module
        # docstring. Removing it silently corrupts every call after the first.
        return [
            cls.from_state(tuple(mx.array(a) for a in state), meta)
            for cls, state, meta in self._snapshot
        ]

    def answer_logprobs(self):
        """Log-softmax over the vocabulary for the FIRST answer token, from the
        prefilled prompt. Temperature-independent (this is the distribution the
        sampler would draw from). One decode step; the reconstructed cache is
        discarded, so this does not disturb generate()."""
        cache = self._fresh_cache()
        for _token, logprobs in generate_step(
            mx.array([[self._seed_token]]), self.model, None, self._mask,
            prompt_cache=cache, max_tokens=1, sampler=make_sampler(temp=0.0),
        ):
            return logprobs

    def generate(self, max_tokens: int, temperature: float) -> str:
        cache = self._fresh_cache()
        tokens = []
        for token, _ in generate_step(
            mx.array([[self._seed_token]]), self.model, None, self._mask,
            prompt_cache=cache, max_tokens=max_tokens,
            # An explicit sampler takes precedence in generate_step, so the
            # temperature kwarg is redundant. Kept deliberately: mlx_vlm's own
            # default is 0.0, and the sampling regime IS the measurement here.
            temperature=temperature, sampler=make_sampler(temp=temperature),
        ):
            if token in self._eos_ids:
                break
            tokens.append(token)
        return self.tokenizer.decode(tokens)
