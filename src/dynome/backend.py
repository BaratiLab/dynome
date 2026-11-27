"""Choice of compute backend for the heavy kernels.

``numpy`` (the default) always works. ``torch`` runs RMSD, distances and surface area through
PyTorch on a CPU or GPU and needs ``pip install torch``. Results are NumPy arrays either way
and agree to the tolerances stated in the tests.

    import dynome as dn
    dn.set_backend("torch", device="cuda")   # or dn.set_backend("auto")
"""
from __future__ import annotations

_state = {"name": "numpy", "device": None}
NAMES = ("numpy", "torch", "auto")


def set_backend(name: str = "numpy", device: str | None = None) -> str:
    """Select the backend. ``"auto"`` uses a CUDA or Apple GPU when PyTorch can see one.

    Returns the backend actually chosen.
    """
    if name not in NAMES:
        raise ValueError(f"backend must be one of {NAMES}, got {name!r}")
    if name == "numpy":
        if device is not None:
            raise ValueError("the numpy backend takes no device")
        _state.update(name="numpy", device=None)
        return "numpy"
    try:
        import torch
    except ImportError as exc:
        if name == "auto":
            _state.update(name="numpy", device=None)
            return "numpy"
        raise ImportError("the torch backend needs PyTorch: pip install torch") from exc
    if name == "auto":
        if torch.cuda.is_available():
            device = device or "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = device or "mps"
        else:
            _state.update(name="numpy", device=None)
            return "numpy"
    device = device or "cpu"
    torch.empty(1, device=device)        # fail now, with PyTorch's message, if the device is unusable
    _state.update(name="torch", device=device)
    return "torch"


def get_backend() -> str:
    return _state["name"]


def get_device() -> str | None:
    return _state["device"]


class use_backend:
    """Context manager: ``with dn.use_backend("torch"): ...`` restores the old backend after."""

    def __init__(self, name: str, device: str | None = None):
        self.name, self.device = name, device

    def __enter__(self):
        self._old = dict(_state)
        set_backend(self.name, self.device)
        return self

    def __exit__(self, *exc):
        _state.update(self._old)
        return False
