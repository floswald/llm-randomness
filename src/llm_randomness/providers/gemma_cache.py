"""Reconstruction of gemma_cache.py, referenced by notebooks/run_protocol_gemma.ipynb
("gemma_cache.py beside the notebook") but not present anywhere in this repository as
shipped -- see the commit that added this file.

THIS IS NOT THE ORIGINAL FILE. The README's "perfect reproducibility" claim for the
Gemma path cannot be verified against this reconstruction; it has not been run against
the pinned unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit weights.

Rebuilt from the notebook's own call sites (run_protocol_gemma.ipynb, "3. Prefix-cached
generation" / "4. process_firm"):

    session = CachedGemmaSession(model, processor, prompt)   # one prefill per prompt
    output = session.generate(max_tokens, temperature)        # reused for every repeat
    del session

and from the notebook's docstring claim: "prefills each prompt once and reuses the KV
cache across repeats -- roughly 1 minute per firm instead of 52", plus the README's
requirement of mlx-vlm>=0.6.4 specifically because "the prefix caching relies on
prompt-cache support that earlier versions lack".

Implementation follows mlx_vlm's own public, documented reuse pattern -- the same
`PromptCacheState` + `stream_generate(..., prompt_cache_state=...)` mechanism used by
mlx_vlm's own `chat.py` reference client (mlx_vlm 0.6.8, installed and inspected while
writing this). `PromptCacheState.find_prefix_length()` matches leading tokens against
the previous call's full sequence, so calling `generate()` repeatedly with the SAME
`prompt` (this session's prompt never changes) reuses the full prefill after the first
call -- only the short generation itself re-runs per (temperature, run).

UPDATE, first live run against the real pinned weights on an M1 Pro (32GB), two
issues found and fixed:

1. Without `skip_special_tokens=True`, output was polluted with raw special tokens,
   e.g. "<|channel><channel|>negative" instead of "negative" -- `stream_generate`'s
   own default for that kwarg is False (confirmed by reading
   mlx_vlm/generate/dispatch.py, `kwargs.pop("skip_special_tokens", False)`), not
   True. Fixed by passing it explicitly below.

2. Bigger issue, found on a second firm even with (1) fixed: an occasional mangled
   fragment before the answer, e.g. "�thought\nnegative". Root cause: this class
   was passing the raw prompt string straight to `stream_generate` WITHOUT ever
   calling `apply_chat_template()` first. mlx_vlm's own reference client (chat.py)
   always calls `apply_chat_template(processor, model.config, history, ...)` before
   `stream_generate` -- `stream_generate` itself does NOT template the prompt
   internally (confirmed by reading its source: it just tokenizes `prompt` as-is via
   `prepare_inputs`). The templated prompt for this instruction-tuned ("-it") model
   turns out to literally contain Gemma-4's own "<|channel>thought\n<channel|>"
   structural markers before the assistant's turn -- feeding raw untemplated text
   omitted that structure entirely, and the model's completion sometimes tried to
   ad-lib fragments of the missing template, which is what leaked through as
   mangled text. Verified live: same prompt, same weights -- broken without the
   template, clean "neutral" with `apply_chat_template()` applied. Fixed below.
"""
from mlx_vlm import PromptCacheState, stream_generate
from mlx_vlm.prompt_utils import apply_chat_template


class CachedGemmaSession:
    def __init__(self, model, processor, prompt: str):
        self.model = model
        self.processor = processor
        self.prompt = apply_chat_template(processor, model.config, prompt, num_images=0)
        self.prompt_cache_state = PromptCacheState()

    def generate(self, max_tokens: int, temperature: float) -> str:
        text = ""
        for chunk in stream_generate(
            self.model,
            self.processor,
            self.prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            prompt_cache_state=self.prompt_cache_state,
            skip_special_tokens=True,
        ):
            text += chunk.text
        return text.strip()
