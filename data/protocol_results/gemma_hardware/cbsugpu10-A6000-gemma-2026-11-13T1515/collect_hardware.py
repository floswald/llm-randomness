#!/usr/bin/env python3
"""Collect machine-readable hardware/software specs for a run record.

Run-record tooling only (not part of the llm_randomness package). Writes JSON to
stdout. Uses only the stdlib plus, if importable, torch/bitsandbytes/transformers.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable", "SwapTotal"):
                    out[k + "_kB"] = int(v.split()[0])
    except OSError:
        pass
    return out


def lscpu():
    out = {}
    for line in sh("lscpu").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    keep = ["Architecture", "Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket",
            "Socket(s)", "NUMA node(s)", "CPU max MHz", "L3 cache", "Flags"]
    d = {k: out.get(k) for k in keep if k in out}
    if "Flags" in d:
        flags = d.pop("Flags").split()
        d["flags_subset"] = [f for f in flags if f.startswith(("avx", "fma", "sse4", "amx"))]
    return d


def gpus():
    fields = ["index", "name", "uuid", "pci.bus_id", "memory.total", "driver_version",
              "compute_cap", "power.limit", "clocks.max.sm", "clocks.max.mem", "vbios_version"]
    raw = sh(f"nvidia-smi --query-gpu={','.join(fields)} --format=csv,noheader,nounits")
    rows = []
    for line in raw.splitlines():
        vals = [v.strip() for v in line.split(",")]
        if len(vals) == len(fields):
            rows.append(dict(zip(fields, vals)))
    cuda_ver = ""
    for line in sh("nvidia-smi").splitlines():
        if "CUDA Version" in line:
            cuda_ver = line.split("CUDA Version:")[1].split("|")[0].strip()
    return {"driver_cuda_version": cuda_ver, "devices": rows,
            "topology": sh("nvidia-smi topo -m")}


def python_stack():
    d = {"python": sys.version, "executable": sys.executable}
    for mod in ("torch", "torchvision", "transformers", "bitsandbytes", "accelerate", "huggingface_hub"):
        try:
            m = __import__(mod)
            d[mod] = getattr(m, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            d[mod] = f"not importable: {type(e).__name__}: {e}"[:300]
    try:
        import torch
        d["torch_cuda_build"] = torch.version.cuda
        d["torch_cuda_available"] = torch.cuda.is_available()
        d["torch_arch_list"] = torch.cuda.get_arch_list()
        d["torch_device_count"] = torch.cuda.device_count()
        d["torch_devices"] = [
            {"name": torch.cuda.get_device_name(i),
             "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
             "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory}
            for i in range(torch.cuda.device_count())]
        d["cudnn"] = torch.backends.cudnn.version()
    except Exception as e:  # noqa: BLE001
        d["torch_cuda_error"] = f"{type(e).__name__}: {e}"[:300]
    return d


def main():
    slurm = {k: v for k, v in os.environ.items() if k.startswith("SLURM_") and k in {
        "SLURM_JOB_ID", "SLURM_CLUSTER_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST",
        "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_JOB_GPUS", "SLURM_GPUS_ON_NODE"}}
    doc = {
        "schema": "llm-randomness/run-hardware/v1",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "run_id": os.environ.get("RUN_ID"),
        "git_branch": sh("git rev-parse --abbrev-ref HEAD"),
        "git_commit": sh("git rev-parse HEAD"),
        "kernel": platform.release(),
        "ram_gb": round(meminfo().get("MemTotal_kB", 0) / 1024**2, 1),
        "python": platform.python_version(),
        "gpus": [{"name": g["name"], "memory_mib": g["memory.total"], "compute_cap": g["compute_cap"],
                  "driver": g["driver_version"]} for g in gpus()["devices"]],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "os": {"system": platform.system(), "release": platform.release(),
               "pretty_name": sh(". /etc/os-release && echo $PRETTY_NAME"),
               "glibc": " ".join(platform.libc_ver())},
        "cpu": lscpu(),
        "memory": meminfo(),
        "gpu": gpus(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "scheduler": {"type": "slurm", **slurm},
        "scratch_disk": dict(zip(("total", "used", "free"),
                                 shutil.disk_usage(os.environ.get("SLURM_TMPDIR", "/tmp")))),
        "software": python_stack(),
        "git": {"commit": sh("git rev-parse HEAD"), "branch": sh("git rev-parse --abbrev-ref HEAD"),
                "dirty_outside_run": sh("git status --porcelain -- . ':!run' ':!.venv'")},
    }
    json.dump(doc, sys.stdout, indent=2, default=str)
    print()


if __name__ == "__main__":
    main()
