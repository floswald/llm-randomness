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

Verified live against real CUDA hardware (2x RTX 3060 12GB, driver 580.178,
CUDA 13.0) by @larsvilhuber -- see PR #18 comments. Three things fixed as a
result, none of which showed up without a real GPU to test against:
  - "fp16" -> "bf16": Gemma is known to overflow (NaN/garbage) in float16;
    Ampere+ cards support bf16 natively, so there is no reason to risk fp16.
  - device_map="cuda:0" (hardcoded single device) -> "auto" default: a
    12GB-class consumer card can't hold a 4-bit 26B model alone, needs to
    split across multiple GPUs (or offload) via Accelerate's auto placement.
  - torch_dtype= -> dtype=: transformers renamed this from_pretrained kwarg;
    torch_dtype now only warns-and-forwards in some versions, dtype= is the
    one that definitely works against modern transformers.
Not yet verified on that hardware: the full PRECISION_CONFIGS matrix (8bit
and bf16 need more than 24GB total for this model) and whether
AutoProcessor's text-only path needs an explicit image stub for this
checkpoint -- still open per the PR thread.
"""
import time
from pathlib import Path

GEMMA_REPO = "unsloth/gemma-4-26B-A4B-it"
GEMMA_REVISION = "60941ad6341d0b7af91277ff25c4175f08b56819"   # pinned via HfApi().model_info(), verified to exist

PRECISION_CONFIGS = {
    # name -> kwargs for transformers.BitsAndBytesConfig / from_pretrained dtype
    "4bit": {"load_in_4bit": True},
    "8bit": {"load_in_8bit": True},
    "bf16": {"dtype": "bfloat16"},   # NOT fp16 -- Gemma overflows in float16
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

    # device="auto" (the default -- see run_all_cuda/run_config) lets Accelerate
    # split the model across however many GPUs are visible; a single consumer
    # card below ~18GB can't hold the 4-bit model alone. Pass e.g. "cuda:0" only
    # if you specifically want a single-GPU run and know it fits.
    kwargs = {"revision": GEMMA_REVISION, "device_map": device}
    cfg = PRECISION_CONFIGS[precision]
    if "load_in_4bit" in cfg or "load_in_8bit" in cfg:
        kwargs["quantization_config"] = BitsAndBytesConfig(**cfg)
    else:
        kwargs["dtype"] = getattr(torch, cfg["dtype"])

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


class CudaGemmaSession:
    """CUDA counterpart to gemma_cache.py's CachedGemmaSession, with the same
    .generate(max_tokens, temperature) interface so it drops straight into
    gemma.py's process_firm() unchanged -- generation logic, resumability,
    regression and plotting are backend-agnostic there, only the model
    load/generate calls differ by backend.

    No KV-cache reuse across generate() calls (unlike CachedGemmaSession):
    every call re-runs the full forward pass against the same prompt. Slower
    per-firm, but simpler, and avoids re-deriving MLX's snapshot-and-restore
    design (see gemma_cache.py's own docstring for why that was non-trivial)
    for a different cache implementation (transformers' DynamicCache) with
    no CUDA hardware available here to verify a from-scratch port against.
    """

    def __init__(self, model, processor, prompt: str):
        self.model = model
        self.processor = processor
        self.inputs = processor(text=prompt, return_tensors="pt").to(model.device)

    def generate(self, max_tokens: int, temperature: float) -> str:
        import torch

        gen_kwargs = {"max_new_tokens": max_tokens}
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False, num_beams=1)

        with torch.no_grad():
            out = self.model.generate(**self.inputs, **gen_kwargs)
        gen_only = out[:, self.inputs["input_ids"].shape[1]:]
        return self.processor.tokenizer.decode(gen_only[0], skip_special_tokens=True).strip()


def run_all_cuda(precision: str = "4bit", device: str = "auto", seed: int = 0) -> None:
    """CUDA counterpart to gemma.run_all() -- same resumability/firm-ordering
    logic (imported, not reimplemented), only the model load and the session
    class differ. Figure 3 (right) should be bit-identical in STRUCTURE
    (same firms, same N_RUNS/TEMPERATURES) when run this way, though not
    bit-identical in OUTPUT to the MLX run -- see this module's docstring on
    why the two backends start from differently-prepared weights even at
    nominally the same precision.
    """
    import torch

    from . import gemma as gm
    from ..manifest import write_manifest

    torch.manual_seed(seed)

    gm.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    firms = gm.load_firms()
    pending = [f for f in firms if not (
        (gm.RESULTS_DIR / f"{f}.csv").exists()
        and len(gm.load_matching_rows(gm.RESULTS_DIR / f"{f}.csv")) == gm.TOTAL_PER_FIRM
    )]
    print(f"[{gm.MODEL_LABEL}/cuda] {len(firms) - len(pending)}/{len(firms)} firms already "
          f"complete under the current scope, {len(pending)} remaining\n")

    if not pending:
        return

    model, processor = load_model(precision, device)
    print(f"Gemma loaded ({GEMMA_REPO} @ {GEMMA_REVISION[:12]}, precision={precision}, device={device})\n")

    def make_session(prompt: str) -> CudaGemmaSession:
        return CudaGemmaSession(model, processor, prompt)

    t_start = time.time()
    for firm in pending:
        gm.process_firm(firm, make_session)
    print(f"\nDone this session in {(time.time() - t_start) / 60:.1f}min")

    write_manifest(
        gm.RESULTS_DIR,
        backend="cuda",
        model_repo=GEMMA_REPO,
        model_revision=GEMMA_REVISION,
        device=device,
        seed=seed,
        packages=["torch", "transformers", "bitsandbytes", "accelerate"],
        extra={"precision": precision},
    )

    del model, processor
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
