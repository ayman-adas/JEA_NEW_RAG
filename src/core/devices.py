"""Torch device choice and the inference lock shared by the embedder and the reranker."""

import threading

# One model call at a time per process: the fast tokenizers are not thread-safe
# ("Already borrowed"), and concurrent MPS graphs from two threads stall on Apple GPUs.
INFERENCE_LOCK = threading.RLock()


def pick_device(requested: str) -> str:
    """``auto`` -> CUDA, else Apple GPU (MPS), else CPU. An explicit value is honoured if available."""
    req = str(requested or "auto").lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch
    except Exception:  # noqa: BLE001
        return "cpu"
    try:
        if req in ("cuda", "auto") and torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if req in ("mps", "auto") and mps is not None and mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def pick_onnx_provider(device: str) -> str:
    """Return ``CUDAExecutionProvider`` when ``device == 'cuda'`` and ORT GPU is installed, else ``CPUExecutionProvider``."""
    if str(device or "").lower() == "cuda":
        try:
            import onnxruntime as ort
            if "CUDAExecutionProvider" in ort.get_available_providers():
                return "CUDAExecutionProvider"
        except Exception:  # noqa: BLE001
            pass
    return "CPUExecutionProvider"
