"""Optimal superposition (Kabsch, via SVD), RMSD and RMSF."""
from __future__ import annotations

import numpy as np


def _fit(mobile: np.ndarray, target: np.ndarray):
    """Least-squares fit of ``mobile`` (F, N, 3) onto ``target`` (N, 3).

    Returns rotation matrices R (F, 3, 3) for row vectors (fitted = (x - cm) @ R + ct),
    the centroids, and the minimal RMSD per frame.
    """
    cm = mobile.mean(axis=1)
    ct = target.mean(axis=0)
    p = mobile - cm[:, None, :]
    q = target - ct
    h = np.einsum("fni,nj->fij", p, q)
    u, s, vt = np.linalg.svd(h)
    sign = np.sign(np.linalg.det(u) * np.linalg.det(vt))
    sign[sign == 0] = 1.0
    s[:, 2] *= sign
    u[:, :, 2] *= sign[:, None]
    rot = u @ vt
    n = mobile.shape[1]
    msd = (np.einsum("fni,fni->f", p, p) + np.einsum("ni,ni->", q, q) - 2.0 * s.sum(axis=1)) / n
    return rot, cm, ct, np.sqrt(np.maximum(msd, 0.0))


def _indices(atom_indices, n_atoms):
    return np.arange(n_atoms) if atom_indices is None else np.asarray(atom_indices, dtype=np.int64)


def superpose(xyz, reference_frame, atom_indices=None, ref_atom_indices=None) -> np.ndarray:
    """Return ``xyz`` (F, N, 3) fitted onto ``reference_frame`` (M, 3) using the given atoms."""
    xyz = np.asarray(xyz, dtype=np.float64)
    ref = np.asarray(reference_frame, dtype=np.float64)
    idx = _indices(atom_indices, xyz.shape[1])
    ref_idx = idx if ref_atom_indices is None else np.asarray(ref_atom_indices, dtype=np.int64)
    if len(idx) != len(ref_idx):
        raise ValueError("atom_indices and ref_atom_indices must have the same length")
    rot, cm, ct, _ = _fit(xyz[:, idx], ref[ref_idx])
    return (np.einsum("fni,fij->fnj", xyz - cm[:, None, :], rot) + ct).astype(np.float32)


def _key_matrices(m: np.ndarray) -> np.ndarray:
    """Horn's symmetric 4x4 matrices from the 3x3 correlation matrices ``m`` (F, 3, 3).

    The largest eigenvalue is the maximal overlap attainable by a proper rotation.
    """
    sxx, sxy, sxz = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    syx, syy, syz = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    szx, szy, szz = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    k = np.empty((m.shape[0], 4, 4))
    k[:, 0, 0] = sxx + syy + szz
    k[:, 1, 1] = sxx - syy - szz
    k[:, 2, 2] = -sxx + syy - szz
    k[:, 3, 3] = -sxx - syy + szz
    k[:, 0, 1] = k[:, 1, 0] = syz - szy
    k[:, 0, 2] = k[:, 2, 0] = szx - sxz
    k[:, 0, 3] = k[:, 3, 0] = sxy - syx
    k[:, 1, 2] = k[:, 2, 1] = sxy + syx
    k[:, 1, 3] = k[:, 3, 1] = szx + sxz
    k[:, 2, 3] = k[:, 3, 2] = syz + szy
    return k


def _min_rmsd(xyz: np.ndarray, ref: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """Minimal RMSD of frames ``xyz`` (F, N, 3) to ``ref`` (N, 3) without building rotations.

    Uses the quaternion eigenvalue form (Horn 1987), with centring folded into the sums so no
    centred copy of the coordinates is made.
    """
    y = np.asarray(ref, dtype=np.float64)
    n = y.shape[0]
    cy = y.sum(axis=0) / n
    gb = np.einsum("ni,ni->", y, y) - n * (cy @ cy)
    out = np.empty(xyz.shape[0])
    for s in range(0, xyz.shape[0], chunk):
        x = np.asarray(xyz[s:s + chunk], dtype=np.float64)
        cx = np.einsum("fni->fi", x) / n
        m = np.matmul(x.transpose(0, 2, 1), y) - n * cx[:, :, None] * cy[None, None, :]
        ga = np.einsum("fni,fni->f", x, x) - n * np.einsum("fi,fi->f", cx, cx)
        lam = np.linalg.eigvalsh(_key_matrices(m))[:, -1]
        out[s:s + chunk] = np.sqrt(np.maximum((ga + gb - 2.0 * lam) / n, 0.0))
    return out


def rmsd(target, reference, frame: int = 0, atom_indices=None, parallel: bool = True,
         precentered: bool = False, ref_atom_indices=None) -> np.ndarray:
    """Minimal RMSD of each frame of ``target`` to ``reference[frame]`` after optimal fitting, nm."""
    from .. import backend
    idx = _indices(atom_indices, target.xyz.shape[1])
    ref_idx = idx if ref_atom_indices is None else np.asarray(ref_atom_indices, dtype=np.int64)
    if len(idx) != len(ref_idx):
        raise ValueError("atom_indices and ref_atom_indices must have the same length")
    if len(idx) == 0:
        raise ValueError("rmsd needs at least one atom")
    xyz = target.xyz if atom_indices is None else np.take(target.xyz, idx, axis=1)
    ref = np.asarray(reference.xyz[frame], dtype=np.float64)[ref_idx]
    if backend.get_backend() == "torch":
        from ._torch import rmsd as torch_rmsd
        return torch_rmsd(xyz, ref)
    return _min_rmsd(xyz, ref).astype(np.float32)


def rmsf(target, reference=None, frame: int = 0, atom_indices=None, parallel: bool = True,
         precentered: bool = False, ref_atom_indices=None, weights=None) -> np.ndarray:
    """Root-mean-square fluctuation of each selected atom about its mean position, nm.

    With a ``reference``, every frame is first fitted onto ``reference[frame]`` using the
    selected atoms. With ``reference=None`` frames are only centred (translation removed, no
    rotation), which is MDTraj's behaviour; pass ``reference=target`` to remove rotation too.
    ``weights`` (per frame) defaults to the target's own ensemble weights.
    """
    xyz = np.asarray(target.xyz, dtype=np.float64)
    idx = _indices(atom_indices, xyz.shape[1])
    w = np.asarray(target.weights if weights is None else weights, dtype=np.float64)
    w = w / w.sum()
    if reference is None:
        fitted = xyz[:, idx] - xyz[:, idx].mean(axis=1, keepdims=True)
    else:
        ref = np.asarray(reference.xyz[frame], dtype=np.float64)
        ref_idx = idx if ref_atom_indices is None else np.asarray(ref_atom_indices, dtype=np.int64)
        fitted = superpose(xyz, ref, idx, ref_idx).astype(np.float64)[:, idx]
    dev = fitted - np.einsum("f,fni->ni", w, fitted)
    return np.sqrt(np.einsum("f,fni,fni->n", w, dev, dev)).astype(np.float32)
