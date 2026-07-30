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
"""
from mlx_vlm import PromptCacheState, stream_generate


class CachedGemmaSession:
    def __init__(self, model, processor, prompt: str):
        self.model = model
        self.processor = processor
        self.prompt = prompt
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
        ):
            text += chunk.text
        return text.strip()
