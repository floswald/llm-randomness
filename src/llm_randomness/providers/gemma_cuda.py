"""Gemma-4-26B-A4B via transformers+bitsandbytes on CUDA/Linux -- the second
leg of the cross-device/cross-library robustness check referee comment #14
asks for (Section 3.5: does determinism hold *within* a config, and do
different configs *disagree* with each other?).

Deliberately NOT a port of gemma.py's full 100-firm x 200-run x 2-temperature
paper protocol -- that script answers "what does the paper's own figure
need"; this one answers "does Gemma stay internally deterministic if you
change device, precision, quantization, or batch size", which only needs a
handful of firms and runs per config. See scripts/run_protocol_gemma_cuda.py.

Weights: unsloth/gemma-4-26B-A4B-it (full-precision checkpoint, pinned
revision below) -- the SAME upstream checkpoint family as gemma.py, but
quantized on-load via bitsandbytes (NF4/int8) rather than loaded from a
pre-quantized repo. There is no bnb-4bit repo for this model (checked via
the HF API -- only GGUF, MLX, and NVFP4 pre-quantized builds exist); the
standard transformers path is to load the full checkpoint and pass
BitsAndBytesConfig to from_pretrained, which quantizes at load time. This
means gemma.py (MLX, pre-quantized UD-MLX-4bit) and this module (CUDA,
on-load bitsandbytes NF4) start from differently-prepared weights even at
the "same" nominal 4-bit precision -- exactly the kind of configuration
difference comment #14 wants surfaced, not hidden.

No KV-cache reuse (contrast gemma_cache.py's CachedGemmaSession): each call
re-runs the full forward pass from scratch. Simpler, and the robustness
check's run counts are small enough that prefill-caching's complexity
isn't worth it here.
"""
import time
from pathlib import Path

GEMMA_REPO = "unsloth/gemma-4-26B-A4B-it"
GEMMA_REVISION = "60941ad6341d0b7af91277ff25c4175f08b56819"   # pinned via HfApi().model_info(), verified to exist

PRECISION_CONFIGS = {
    # name -> kwargs for transformers.BitsAndBytesConfig / from_pretrained dtype
    "4bit": {"load_in_4bit": True},
    "8bit": {"load_in_8bit": True},
    "fp16": {"torch_dtype": "float16"},
}


def load_model(precision: str, device: str):
    # config.json: architectures=["Gemma4ForConditionalGeneration"], model_type="gemma4",
    # with both text_config AND vision_config -- this is a multimodal checkpoint
    # (same family gemma.py loads via mlx_vlm's `load()`, which also returns a
    # processor, not a plain tokenizer). AutoModelForCausalLM would fail against
    # this config; AutoModelForImageTextToText/AutoProcessor are the matching pair.
    # We only ever send text (no pixel_values), which this architecture supports.
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    processor = AutoProcessor.from_pretrained(GEMMA_REPO, revision=GEMMA_REVISION)

    kwargs = {"revision": GEMMA_REVISION, "device_map": device}
    cfg = PRECISION_CONFIGS[precision]
    if "load_in_4bit" in cfg or "load_in_8bit" in cfg:
        kwargs["quantization_config"] = BitsAndBytesConfig(**cfg)
    else:
        kwargs["torch_dtype"] = getattr(torch, cfg["torch_dtype"])

    model = AutoModelForImageTextToText.from_pretrained(GEMMA_REPO, **kwargs)
    model.eval()
    return model, processor


def generate_batch(model, processor, prompt: str, max_tokens: int, batch_size: int) -> list[str]:
    """Greedy-decode the SAME prompt `batch_size` times in one batched forward
    pass. Purpose: test whether batch size itself (not the prompt, not the
    seed) changes the output -- batched matmuls can reduce in a different
    order than the unbatched call, which is exactly the kind of
    config-dependent nondeterminism comment #14 is asking to be surfaced.
    """
    import torch

    # Left-padding is required for batch_size > 1 with a causal LM: with
    # right-padding, generate() would continue from each sequence's last
    # (padding) token rather than its last real token.
    processor.tokenizer.padding_side = "left"
    inputs = processor(text=[prompt] * batch_size, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,  # greedy -- the temperature=0.0 analogue
            num_beams=1,
        )
    gen_only = out[:, inputs["input_ids"].shape[1]:]
    return [processor.tokenizer.decode(seq, skip_special_tokens=True).strip() for seq in gen_only]


def run_config(prompt: str, max_tokens: int, precision: str, device: str,
                batch_size: int, n_repeats: int) -> dict:
    """One (precision, device, batch_size) configuration: load once, generate
    n_repeats batches of batch_size, check batch-internal AND repeat-to-repeat
    agreement. Returns a dict suitable for one row of the cross-config table."""
    t0 = time.time()
    model, processor = load_model(precision, device)
    load_s = time.time() - t0

    all_outputs = []
    for _ in range(n_repeats):
        all_outputs.append(generate_batch(model, processor, prompt, max_tokens, batch_size))

    flat = [o for batch in all_outputs for o in batch]
    distinct = sorted(set(flat))

    del model
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "precision": precision,
        "device": device,
        "batch_size": batch_size,
        "n_repeats": n_repeats,
        "load_seconds": round(load_s, 1),
        "n_distinct_outputs": len(distinct),
        "distinct_outputs": distinct,
        "internally_deterministic": len(distinct) == 1,
        "outputs": flat,
    }
