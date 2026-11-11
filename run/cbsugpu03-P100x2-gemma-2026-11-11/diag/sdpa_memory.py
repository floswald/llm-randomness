"""Diagnostic (run-record tooling, not repo code): peak memory of torch SDPA
per dtype/backend on this GPU, to explain step-6 OOMs on Tesla P100 (sm_60)."""
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
print("torch", torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
H, D = 16, 256
for L in (2048, 8192):
    for dt in (torch.bfloat16, torch.float16):
        for be in (SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH):
            q = k = v = None
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try:
                q = torch.randn(1, H, L, D, device="cuda", dtype=dt); k = torch.randn_like(q); v = torch.randn_like(q)
                base = torch.cuda.max_memory_allocated()
                with sdpa_kernel([be]):
                    F.scaled_dot_product_attention(q, k, v, is_causal=True)
                torch.cuda.synchronize()
                res = f"OK peak_extra={(torch.cuda.max_memory_allocated()-base)/2**30:.2f} GiB"
            except Exception as e:
                res = f"UNAVAILABLE/FAIL: {type(e).__name__}: {str(e).splitlines()[0][:120]}"
            print(f"L={L:5d} {str(dt):15s} {be.name:20s} {res}", flush=True)
        # default dispatch (what transformers' sdpa path gets)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        q = torch.randn(1, H, L, D, device="cuda", dtype=dt); k = torch.randn_like(q); v = torch.randn_like(q)
        base = torch.cuda.max_memory_allocated()
        F.scaled_dot_product_attention(q, k, v, is_causal=True); torch.cuda.synchronize()
        print(f"L={L:5d} {str(dt):15s} {'DEFAULT':20s} peak_extra={(torch.cuda.max_memory_allocated()-base)/2**30:.2f} GiB", flush=True)
