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


def rmsd(target, reference, frame: int = 0, atom_indices=None, parallel: bool = True,
         precentered: bool = False, ref_atom_indices=None) -> np.ndarray:
    """Minimal RMSD of each frame of ``target`` to ``reference[frame]`` after optimal fitting, nm."""
    xyz = np.asarray(target.xyz, dtype=np.float64)
    ref = np.asarray(reference.xyz[frame], dtype=np.float64)
    idx = _indices(atom_indices, xyz.shape[1])
    ref_idx = idx if ref_atom_indices is None else np.asarray(ref_atom_indices, dtype=np.int64)
    if len(idx) != len(ref_idx):
        raise ValueError("atom_indices and ref_atom_indices must have the same length")
    if len(idx) == 0:
        raise ValueError("rmsd needs at least one atom")
    return _fit(xyz[:, idx], ref[ref_idx])[3].astype(np.float32)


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
