"""PyTorch implementations of the heavy kernels. Imported only when the torch backend is on."""
from __future__ import annotations

import numpy as np
import torch

from .. import backend


def _dev():
    return torch.device(backend.get_device() or "cpu")


def _float():
    # Apple's MPS device has no float64.
    return torch.float32 if _dev().type == "mps" else torch.float64


def rmsd(xyz: np.ndarray, ref: np.ndarray, chunk: int = 8192) -> np.ndarray:
    dev, ft = _dev(), _float()
    y = torch.as_tensor(ref, dtype=ft, device=dev)
    n = y.shape[0]
    cy = y.mean(0)
    gb = (y * y).sum() - n * (cy * cy).sum()
    out = []
    for s in range(0, xyz.shape[0], chunk):
        x = torch.as_tensor(xyz[s:s + chunk], dtype=ft, device=dev)
        cx = x.mean(1)
        m = x.transpose(1, 2) @ y - n * cx[:, :, None] * cy[None, None, :]
        ga = (x * x).sum((1, 2)) - n * (cx * cx).sum(1)
        lam = torch.linalg.eigvalsh(_key_matrix(m))[:, -1]
        out.append(torch.sqrt(torch.clamp((ga + gb - 2 * lam) / n, min=0)).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def _key_matrix(m):
    sxx, sxy, sxz = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    syx, syy, syz = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    szx, szy, szz = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    rows = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    return torch.stack([torch.stack(r, dim=1) for r in rows], dim=1)


def distances(xyz: np.ndarray, pairs: np.ndarray, chunk: int = 2048) -> np.ndarray:
    dev = _dev()
    i = torch.as_tensor(pairs[:, 0], device=dev)
    j = torch.as_tensor(pairs[:, 1], device=dev)
    out = []
    for s in range(0, xyz.shape[0], chunk):
        x = torch.as_tensor(xyz[s:s + chunk], dtype=torch.float32, device=dev)
        out.append(torch.linalg.vector_norm(x[:, j] - x[:, i], dim=2).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, len(pairs)), dtype=np.float32)


def sasa_frame(x: np.ndarray, radii: np.ndarray, points: np.ndarray,
               budget: int = 32_000_000) -> np.ndarray:
    """Number of exposed sphere points per atom for one frame (see kernels.sasa for the method)."""
    from .sasa import atom_chunks
    dev = _dev()
    n = x.shape[0]
    xt = torch.as_tensor(x, dtype=torch.float32, device=dev)
    xt = xt - xt.mean(0)
    r = torch.as_tensor(radii, dtype=torch.float32, device=dev)
    s = torch.as_tensor(points, dtype=torch.float32, device=dev)
    p = s.shape[0]
    exposed = torch.full((n,), p, dtype=torch.int64, device=dev)
    rows = max(1, budget // max(n, 1))
    for a in range(0, n, rows):
        b = min(a + rows, n)
        near = torch.cdist(xt[a:b], xt) < (r[a:b, None] + r[None, :])
        near[torch.arange(b - a, device=dev), torch.arange(a, b, device=dev)] = False
        ii, jj = torch.nonzero(near, as_tuple=True)                 # sorted by ii
        if ii.numel() == 0:
            continue
        counts = torch.bincount(ii, minlength=b - a).cpu().numpy()
        ii = ii + a
        for lo, hi, plo, phi in atom_chunks(counts, max(1, budget // p)):
            ic, jc = ii[plo:phi], jj[plo:phi]
            d = xt[jc] - xt[ic]
            thresh = ((d * d).sum(1) + r[ic] ** 2 - r[jc] ** 2) / (2 * r[ic])
            buried = ((s @ d.T) > thresh[None, :]).to(torch.uint8)    # (P, M)
            any_buried = torch.zeros((p, hi - lo), dtype=torch.uint8, device=dev)
            local = (ic - (a + lo))[None, :].expand(p, -1)
            any_buried.scatter_reduce_(1, local, buried, reduce="amax")
            exposed[a + lo:a + hi] = p - any_buried.sum(0, dtype=torch.int64)
    return exposed.cpu().numpy()
