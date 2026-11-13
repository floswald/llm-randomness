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
quantized on-load via bitsandbytes rather than loaded from a pre-quantized
repo. There is no bnb-4bit repo for this model (checked via the HF API --
only GGUF, MLX, and NVFP4 pre-quantized builds exist). This means gemma.py
(MLX, pre-quantized UD-MLX-4bit) and this module (CUDA, on-load bitsandbytes)
start from differently-prepared weights even at the "same" nominal 4-bit
precision -- exactly the kind of configuration difference comment #14 wants
surfaced, not hidden.

CUDA-specific loading (why not `from_pretrained(quantization_config=...)`):

  * In transformers 5.x, Gemma-4's MoE experts are fused 3-D nn.Parameters
    (Gemma4TextExperts.gate_up_proj / down_proj), not nn.Linear. The
    bitsandbytes integration only replaces nn.Linear, so
    `BitsAndBytesConfig(load_in_4bit=True)` leaves the experts -- ~22.8B of
    the 26B parameters, ~46 GB in bf16 -- unquantized, and the model does not
    fit on any GPU below ~48 GB. load_model() therefore reproduces what
    from_pretrained + BitsAndBytesConfig does, plus the experts: every
    nn.Linear except the ones transformers itself skips (lm_head and
    embed_tokens, per HfQuantizer.get_modules_to_not_convert) becomes a bnb
    Linear4bit/Linear8bitLt with BitsAndBytesConfig's default settings, and
    each expert's slice of the fused tensors becomes its own bnb linear.
    Everything else keeps the checkpoint dtype (bf16), as from_pretrained's
    default dtype="auto" would. Found by @larsvilhuber running this against
    real CUDA hardware -- see PR #18 and #22's threads.
  * The checkpoint is read tensor by tensor with plain file reads, not
    safetensors' mmap: the main shard is 50 GB, and the kernel's heuristic
    overcommit refuses that mmap on a machine with less RAM+swap ("unable to
    mmap ... Cannot allocate memory"). Peak host RAM is ~1 tensor (~1 GB).
  * device="auto" splits the decoder layers evenly across however many GPUs
    are visible (accelerate hooks move activations between them); with one
    GPU, everything lands on it. Needed on multi-GPU boxes where no single
    card holds the model (e.g. 2x RTX 3060 12GB); on a single 48GB card
    (A40, RTX 6000/A6000 Ada) it's a no-op.

Also fixed against real CUDA hardware (@larsvilhuber, PR #18): "fp16" ->
"bf16" (Gemma overflows/NaNs in float16; Ampere+ supports bf16 natively) and
torch_dtype= -> dtype= (transformers renamed this from_pretrained kwarg).

CudaGemmaSession (the Figure 3 path, run_protocol_gemma.py --backend cuda)
mirrors gemma_cache.py's CachedGemmaSession step for step: prefill once,
snapshot, restore an independent copy per call, explicit decode loop with a
pure-temperature sampler. See its docstring for the correspondence.
generate_batch() (the #14 grid, run_protocol_gemma_cuda.py) deliberately
keeps model.generate() with no cache reuse -- it measures batch effects.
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

# Modules transformers' bnb quantizer leaves unquantized for this model
# (HfQuantizer.get_modules_to_not_convert -> ['lm_head',
# 'model.language_model.embed_tokens']).
SKIP_MODULES = ("lm_head", "model.language_model.embed_tokens")


def _bnb_settings(precision):
    """BitsAndBytesConfig(**PRECISION_CONFIGS[precision]) -- read its defaults
    rather than hard-coding them, so this follows whatever transformers would do."""
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(**PRECISION_CONFIGS[precision])


def _new_linear(precision, bnb_cfg, in_f, out_f, bias):
    import bitsandbytes as bnb
    import torch
    with torch.device("meta"):
        if precision == "4bit":
            return bnb.nn.Linear4bit(in_f, out_f, bias=bias, compute_dtype=bnb_cfg.bnb_4bit_compute_dtype,
                                     quant_type=bnb_cfg.bnb_4bit_quant_type,
                                     compress_statistics=bnb_cfg.bnb_4bit_use_double_quant,
                                     quant_storage=bnb_cfg.bnb_4bit_quant_storage)
        return bnb.nn.Linear8bitLt(in_f, out_f, bias=bias, has_fp16_weights=bnb_cfg.llm_int8_has_fp16_weight,
                                   threshold=bnb_cfg.llm_int8_threshold)


def _quantize_into(lin, precision, bnb_cfg, weight, device):
    import bitsandbytes as bnb
    weight = weight.contiguous()
    if precision == "4bit":
        lin.weight = bnb.nn.Params4bit(weight, requires_grad=False, quant_type=bnb_cfg.bnb_4bit_quant_type,
                                       compress_statistics=bnb_cfg.bnb_4bit_use_double_quant,
                                       quant_storage=bnb_cfg.bnb_4bit_quant_storage, module=lin).to(device)
    else:
        lin.weight = bnb.nn.Int8Params(weight, requires_grad=False,
                                       has_fp16_weights=bnb_cfg.llm_int8_has_fp16_weight).to(device)


def _make_quant_experts(orig, precision, bnb_cfg):
    """Drop-in for Gemma4TextExperts with one bnb linear per expert. forward()
    mirrors transformers' Gemma4TextExperts.forward exactly, except each
    F.linear(x, W[e]) becomes a call to that expert's quantized linear."""
    import torch
    from torch import nn

    class QuantGemma4TextExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = orig.num_experts
            self.act_fn = orig.act_fn
            self.gate_up = nn.ModuleList(
                _new_linear(precision, bnb_cfg, orig.hidden_dim, 2 * orig.intermediate_dim, False)
                for _ in range(orig.num_experts))
            self.down = nn.ModuleList(
                _new_linear(precision, bnb_cfg, orig.intermediate_dim, orig.hidden_dim, False)
                for _ in range(orig.num_experts))

        def forward(self, hidden_states, top_k_index, top_k_weights):
            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for expert_idx in expert_hit:
                expert_idx = expert_idx[0]
                if expert_idx == self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                current_state = hidden_states[token_idx]
                gate, up = self.gate_up[expert_idx](current_state).chunk(2, dim=-1)
                current_hidden_states = self.act_fn(gate) * up
                current_hidden_states = self.down[expert_idx](current_hidden_states)
                current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
            return final_hidden_states

    return QuantGemma4TextExperts()


_ST_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "I64": "int64", "I32": "int32",
              "U8": "uint8", "I8": "int8", "BOOL": "bool"}


def _iter_safetensors(path):
    """Yield (key, cpu tensor) from a .safetensors file using plain seek+read
    (no mmap -- see module docstring)."""
    import json
    import struct
    import torch
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            f.seek(base + start)
            buf = bytearray(end - start)
            f.readinto(buf)
            dtype = getattr(torch, _ST_DTYPES[meta["dtype"]])
            yield key, torch.frombuffer(buf, dtype=dtype).reshape(meta["shape"])


def _layer_devices(n_layers, device):
    """device="auto" splits layers across torch.cuda.device_count() GPUs;
    with one visible GPU this reduces to [device]*n_layers, so the same code
    path covers single-48GB-card (A40, A6000 Ada) and multi-GPU (2x12GB)
    boxes without a separate branch."""
    import torch
    if device != "auto":
        return [device] * n_layers
    n_gpus = torch.cuda.device_count()
    if n_gpus <= 1:
        return ["cuda:0"] * n_layers
    # The first GPU also holds the token embeddings (tied lm_head, 1.5 GB bf16)
    # and the vision tower, together worth ~3 decoder layers at 4-bit, so it
    # gets correspondingly fewer layers.
    extra_on_first = 3
    per = (n_layers + extra_on_first) // n_gpus
    counts = [per - extra_on_first] + [per] * (n_gpus - 1)
    counts[-1] += n_layers - sum(counts)
    return [f"cuda:{g}" for g, c in enumerate(counts) for _ in range(c)]


def load_model(precision: str, device: str):
    # config.json: architectures=["Gemma4ForConditionalGeneration"], model_type="gemma4",
    # with both text_config AND vision_config -- this is a multimodal checkpoint
    # (same family gemma.py loads via mlx_vlm's `load()`, which also returns a
    # processor, not a plain tokenizer). AutoModelForCausalLM would fail against
    # this config; AutoModelForImageTextToText/AutoProcessor are the matching pair.
    # We only ever send text (no pixel_values), which this architecture supports.
    import glob
    import os
    import re

    import torch
    from accelerate import dispatch_model, init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(GEMMA_REPO, revision=GEMMA_REVISION)

    cfg = PRECISION_CONFIGS[precision]
    quantized = "load_in_4bit" in cfg or "load_in_8bit" in cfg
    if not quantized:
        # Unquantized (bf16): the 3-D-expert issue does not arise, from_pretrained's
        # own device_map="auto" handles multi-GPU placement fine here.
        model = AutoModelForImageTextToText.from_pretrained(
            GEMMA_REPO, revision=GEMMA_REVISION, device_map=device,
            dtype=getattr(torch, cfg["dtype"]))
        model.eval()
        return model, processor

    bnb_cfg = _bnb_settings(precision)
    dtype = torch.bfloat16   # checkpoint dtype == from_pretrained's default dtype="auto"

    config = AutoConfig.from_pretrained(GEMMA_REPO, revision=GEMMA_REVISION)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(config, dtype=dtype)

    lm = model.model.language_model
    layer_dev = _layer_devices(len(lm.layers), device)
    first, last = layer_dev[0], layer_dev[-1]

    to_quantize = {}   # checkpoint key -> (module(s), kind)
    for name, child in list(model.named_modules()):
        if not isinstance(child, torch.nn.Linear) or name.startswith(SKIP_MODULES):
            continue
        parent_name, _, attr = name.rpartition(".")
        q = _new_linear(precision, bnb_cfg, child.in_features, child.out_features, child.bias is not None)
        setattr(model.get_submodule(parent_name), attr, q)
        to_quantize[f"{name}.weight"] = (q, "linear")
    for i, layer in enumerate(lm.layers):
        prefix = f"model.language_model.layers.{i}.experts."
        layer.experts = _make_quant_experts(layer.experts, precision, bnb_cfg)
        to_quantize[prefix + "gate_up_proj"] = (layer.experts.gate_up, "experts")
        to_quantize[prefix + "down_proj"] = (layer.experts.down, "experts")

    def device_for(key):
        m = re.match(r"model\.language_model\.layers\.(\d+)\.", key)
        if m:
            return layer_dev[int(m.group(1))]
        if key.startswith("model.language_model.norm"):
            return last
        return first

    local = snapshot_download(GEMMA_REPO, revision=GEMMA_REVISION,
                              allow_patterns=["*.safetensors", "*.json", "*.jinja"])
    for shard in sorted(glob.glob(os.path.join(local, "*.safetensors"))):
        for key, t in _iter_safetensors(shard):
            dev = device_for(key)
            if t.is_floating_point():
                t = t.to(dtype)
            if key in to_quantize:
                mod, kind = to_quantize[key]
                if kind == "linear":
                    _quantize_into(mod, precision, bnb_cfg, t, dev)
                else:
                    for e, lin in enumerate(mod):
                        _quantize_into(lin, precision, bnb_cfg, t[e], dev)
            else:
                set_module_tensor_to_device(model, key, dev, value=t.clone())
            del t

    model.lm_head.weight = lm.embed_tokens.weight     # tied (tie_word_embeddings=True)
    leftover = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if leftover:
        raise RuntimeError(f"parameters never loaded: {leftover[:5]}")
    # Buffers not stored in the checkpoint (rotary inv_freq, embed_scale) were
    # computed on CPU by the skeleton; move each to its module's device.
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "cpu":
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            parent._buffers[attr] = buf.to(device_for(name))

    if len(set(layer_dev)) > 1:
        device_map = {"model.vision_tower": first, "model.embed_vision": first,
                      "model.language_model.embed_tokens": first, "model.language_model.rotary_emb": first,
                      "model.language_model.norm": last, "lm_head": first}
        device_map.update({f"model.language_model.layers.{i}": d for i, d in enumerate(layer_dev)})
        model = dispatch_model(model, device_map=device_map, main_device=first)
    model.eval()
    return model, processor


def _apply_chat_template(processor, prompt: str) -> str:
    """Same wrapping as the MLX leg (gemma_cache.py: mlx_vlm apply_chat_template,
    then prepare_inputs(add_special_tokens=False) -- the template already emits
    <bos>), so both backends feed the instruction-tuned model the same string."""
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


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
    templated = _apply_chat_template(processor, prompt)
    inputs = processor(text=[templated] * batch_size, return_tensors="pt", padding=True,
                       add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,  # greedy -- the temperature=0.0 analogue
            num_beams=1,
        )
    gen_only = out[:, inputs["input_ids"].shape[1]:]
    return [processor.tokenizer.decode(seq, skip_special_tokens=True).strip() for seq in gen_only]


PREFILL_STEP_SIZE = 2048   # mlx_vlm's DEFAULT_PREFILL_STEP_SIZE (generate/ar.py)


class CudaGemmaSession:
    """CUDA counterpart to gemma_cache.py's CachedGemmaSession -- same
    .generate(max_tokens, temperature) / .answer_logprobs() interface, so it
    drops straight into gemma.py's process_firm(), AND the same computation:

    MLX (CachedGemmaSession)                    | here
    --------------------------------------------+-------------------------------
    apply_chat_template, add_special_tokens=False | _apply_chat_template, same
    prefill ids[:-1] into model's own mixed cache | prefill ids[:-1] into the hybrid
      (KVCache full-attn + RotatingKVCache)       |   DynamicCache (full + sliding-
                                                  |   window layers)
    chunked: min(2048, remaining-1) per step      | same chunk schedule
      while >1 left, then the last token alone    |   (PREFILL_STEP_SIZE)
    snapshot; _fresh_cache() copies per call      | snapshot; copy.deepcopy per call
    decode starts from seed token ids[-1]         | same
    make_sampler(temp): argmax at 0, else         | argmax at 0, else multinomial
      categorical(logits/temp); no top-k/top-p    |   (softmax(logits/temp)); no
                                                  |   top-k/top-p/penalties
    stop on model.config.eos_token_id ([1,106,50])| stop on the same EOS set
    tokenizer.decode(tokens), raw                 | tokenizer.decode(tokens), raw

    Deliberately NOT model.generate(): it merges the checkpoint's
    generation_config.json (top_k=64, top_p=0.95), which truncates the T=1.5
    sampling distribution that MLX samples from untruncated.

    Chunking also bounds peak attention memory by the chunk size rather than
    the prompt length -- one-pass prefill OOMed on a 65 KB excerpt on 12 GB
    cards (run cv-ai-RTX3060x2-gemma-2026-11-11T1033).

    Not alignable here: the RNG stream (torch vs MLX -- same distribution,
    different draws), kernel-level numerics, and the weights' quantization
    (bnb on load vs Unsloth's MLX build; see issue #27).
    """

    def __init__(self, model, processor, prompt: str):
        import torch

        self.model = model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self._device = model.get_input_embeddings().weight.device

        templated = _apply_chat_template(processor, prompt)
        ids = processor(text=templated, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        self._n_prefix = len(ids) - 1
        self._seed_token = int(ids[-1])

        # MLX reads model.config.eos_token_id, which in the MLX checkpoint's
        # config.json is [1, 106, 50]. The HF checkpoint's top-level config has
        # only 106, but its generation_config.json has [1, 106, 50] -- take the
        # union so both backends stop on the same set.
        self._eos_ids = set()
        for eos in (model.config.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
            if eos is not None:
                self._eos_ids |= set(eos) if isinstance(eos, (list, tuple)) else {eos}

        # Chunk schedule copied from mlx_vlm generate_step (generate/ar.py):
        # while more than one token remains, process min(step, remaining - 1);
        # the final token is then processed on its own.
        prefix = ids[:-1][None].to(self._device)
        cache, start, m = None, 0, self._n_prefix
        with torch.no_grad():
            while start < m:
                remaining = m - start
                n = min(PREFILL_STEP_SIZE, remaining - 1) if remaining > 1 else 1
                out = model(input_ids=prefix[:, start:start + n], past_key_values=cache,
                            use_cache=True, logits_to_keep=1,
                            position_ids=torch.arange(start, start + n, device=self._device)[None])
                cache = out.past_key_values
                del out
                start += n
                torch.cuda.empty_cache()   # cf. mx.clear_cache() between MLX chunks
        self._snapshot = cache

    def _step(self, cache, token: int, pos: int):
        import torch
        out = self.model(input_ids=torch.tensor([[token]], device=self._device),
                         past_key_values=cache, use_cache=True, logits_to_keep=1,
                         position_ids=torch.tensor([[pos]], device=self._device))
        return out.logits[0, -1].float()

    def answer_logprobs(self):
        """Log-softmax over the vocabulary for the FIRST answer token -- same
        quantity as CachedGemmaSession.answer_logprobs()."""
        import copy

        import torch
        with torch.no_grad():
            logits = self._step(copy.deepcopy(self._snapshot), self._seed_token, self._n_prefix)
        return torch.log_softmax(logits, dim=-1)

    def generate(self, max_tokens: int, temperature: float) -> str:
        import copy

        import torch

        cache = copy.deepcopy(self._snapshot)   # independent copy, cf. _fresh_cache()
        tokens, token, pos = [], self._seed_token, self._n_prefix
        with torch.no_grad():
            for _ in range(max_tokens):
                logits = self._step(cache, token, pos)
                if temperature and temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    token = int(torch.multinomial(probs, 1))
                else:
                    token = int(torch.argmax(logits))
                if token in self._eos_ids:
                    break
                tokens.append(token)
                pos += 1
        del cache
        return self.tokenizer.decode(tokens)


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
