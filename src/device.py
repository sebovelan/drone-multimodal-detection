"""
Compute Device Resolution Utility (`--device auto|cuda|cpu|mps`).

Automatically selects CUDA GPU when `torch.cuda.is_available()`, Apple MPS when
available, or falls back cleanly to CPU, printing a clear human-readable banner
at pipeline startup so GPU acceleration can be verified immediately.
"""

from __future__ import annotations

from typing import Tuple
import warnings

try:
    import torch
except ImportError:
    torch = None


def resolve_device(requested: str = "auto") -> Tuple[str, str]:
    """
    Resolve a CLI device specification (`auto`, `cuda`, `cuda:0`, `mps`, `cpu`)
    into `(device_string, human_readable_description)`.
    """
    req = (requested or "auto").strip().lower()

    if req == "auto":
        if torch is not None and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return "cuda:0", f"CUDA GPU ({gpu_name})"
        if (
            torch is not None
            and hasattr(torch, "backends")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return "mps", "Apple Silicon GPU (MPS)"
        if torch is None:
            return "cpu", "CPU (PyTorch not installed; install torch+CUDA for GPU acceleration)"
        return "cpu", "CPU (no CUDA/MPS GPU detected)"

    if req == "cpu":
        return "cpu", "CPU (explicit)"

    if req.startswith("cuda"):
        if torch is not None and torch.cuda.is_available():
            idx = 0
            if ":" in req:
                try:
                    idx = int(req.split(":", 1)[1])
                except ValueError:
                    idx = 0
            gpu_name = torch.cuda.get_device_name(idx)
            return f"cuda:{idx}", f"CUDA GPU ({gpu_name})"
        warnings.warn(
            f"Requested device '{requested}', but CUDA is unavailable. Falling back to CPU.",
            RuntimeWarning,
        )
        return "cpu", "CPU (fallback; CUDA unavailable)"

    if req == "mps":
        if (
            torch is not None
            and hasattr(torch, "backends")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return "mps", "Apple Silicon GPU (MPS)"
        warnings.warn("Requested device 'mps', but MPS is unavailable. Falling back to CPU.", RuntimeWarning)
        return "cpu", "CPU (fallback; MPS unavailable)"

    raise ValueError(f"Unsupported device '{requested}'. Expected auto | cuda | cpu | mps.")
