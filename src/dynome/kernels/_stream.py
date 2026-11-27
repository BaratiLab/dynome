"""Let per-frame kernels accept a stored (on-disk) ensemble by running chunk by chunk."""
from __future__ import annotations

import functools
import numpy as np


def streamed(frame_output=None):
    """Decorate a kernel whose result has frames on the first axis.

    ``frame_output`` says where the per-frame array sits in the result: ``None`` (the result
    itself), an integer (that element of a returned tuple), or ``"list"`` (one entry per frame).
    """
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(ens, *args, **kwargs):
            if not getattr(ens, "is_lazy", False):
                return fn(ens, *args, **kwargs)
            parts = [fn(chunk, *args, **kwargs) for chunk in ens.iter_chunks()]
            if not parts:
                return fn(ens[0:0], *args, **kwargs)
            if frame_output is None:
                return np.concatenate(parts)
            if frame_output == "list":
                return [item for part in parts for item in part]
            first = list(parts[0])
            first[frame_output] = np.concatenate([p[frame_output] for p in parts])
            return tuple(first)
        return wrapper
    return decorate
