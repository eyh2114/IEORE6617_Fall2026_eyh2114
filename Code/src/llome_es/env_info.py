"""Collect environment / hardware metadata for reproducibility records."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from typing import Any


def _nvidia_smi() -> dict[str, str] | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
    name, driver, mem = (s.strip() for s in out.split(","))
    return {"name": name, "driver_version": driver, "memory_total": mem}


def collect() -> dict[str, Any]:
    import torch
    import transformers

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "nvidia_smi": _nvidia_smi(),
        # Non-secret Runpod identifiers only.
        "runpod_pod_id": os.environ.get("RUNPOD_POD_ID"),
        "runpod_gpu_name": os.environ.get("RUNPOD_GPU_NAME"),
        "hf_home": os.environ.get("HF_HOME"),
    }
    return info
