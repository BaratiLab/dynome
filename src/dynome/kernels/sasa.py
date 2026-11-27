"""Solvent-accessible surface area by the Shrake-Rupley algorithm (J. Mol. Biol. 79, 351, 1973)."""
from __future__ import annotations

import numpy as np

from ..core.elements import radius as _radius
from ._stream import streamed


def sphere_points(n: int) -> np.ndarray:
    """``n`` near-uniform points on the unit sphere (golden-section spiral)."""
    inc = np.pi * (3.0 - np.sqrt(5.0))
    offset = 2.0 / n
    i = np.arange(n)
    y = i * offset - 1.0 + offset / 2.0
    r = np.sqrt(np.maximum(1.0 - y * y, 0.0))
    phi = i * inc
    return np.stack([np.cos(phi) * r, y, np.sin(phi) * r], axis=1)


def atom_chunks(counts: np.ndarray, max_pairs: int):
    """Split atoms into runs whose neighbour pairs total at most ``max_pairs`` (one atom minimum).

    Yields (atom_lo, atom_hi, pair_lo, pair_hi).
    """
    cum = np.concatenate([[0], np.cumsum(counts)])
    lo, n = 0, len(counts)
    while lo < n:
        hi = int(np.searchsorted(cum, cum[lo] + max_pairs, side="right")) - 1
        hi = min(max(hi, lo + 1), n)
        if cum[hi] > cum[lo]:
            yield lo, hi, int(cum[lo]), int(cum[hi])
        lo = hi


def _exposed_points(x: np.ndarray, radii: np.ndarray, points: np.ndarray,
                    budget: int = 8_000_000) -> np.ndarray:
    """Number of exposed sphere points per atom for one frame.

    A point ``c_i + R_i s`` on atom i lies inside atom j exactly when
    ``s . d > (|d|^2 + R_i^2 - R_j^2) / (2 R_i)`` with ``d = c_j - c_i``, so all points of all
    atoms are tested with one matrix product per chunk of neighbour pairs.
    """
    n, p = x.shape[0], points.shape[0]
    x = (x - x.mean(axis=0)).astype(np.float32)
    r = radii.astype(np.float32)
    s = points.astype(np.float32)
    exposed = np.full(n, p, dtype=np.int64)
    sq = np.einsum("ai,ai->a", x, x)
    rows = max(1, budget // max(n, 1))
    for a in range(0, n, rows):
        b = min(a + rows, n)
        d2 = sq[a:b, None] + sq[None, :] - 2.0 * (x[a:b] @ x.T)
        near = d2 < (r[a:b, None] + r[None, :]) ** 2
        near[np.arange(b - a), np.arange(a, b)] = False
        ii, jj = np.nonzero(near)                                   # sorted by ii
        if len(ii) == 0:
            continue
        counts = np.bincount(ii, minlength=b - a)
        ii = ii + a
        for lo, hi, plo, phi in atom_chunks(counts, max(1, budget // p)):
            ic, jc = ii[plo:phi], jj[plo:phi]
            d = x[jc] - x[ic]
            thresh = (np.einsum("mi,mi->m", d, d) + r[ic] ** 2 - r[jc] ** 2) / (2.0 * r[ic])
            buried = (s @ d.T) > thresh[None, :]                    # (P, M)
            sub = counts[lo:hi]
            has = np.flatnonzero(sub)
            starts = (np.cumsum(sub) - sub)[has]
            any_buried = np.logical_or.reduceat(buried, starts, axis=1)
            exposed[a + lo + has] = p - any_buried.sum(axis=0)
    return exposed


@streamed()
def shrake_rupley(ens, probe_radius: float = 0.14, n_sphere_points: int = 960,
                  mode: str = "atom", change_radii=None) -> np.ndarray:
    """Solvent-accessible surface area, nm^2.

    ``mode="atom"`` returns (n_frames, n_atoms); ``mode="residue"`` sums atoms per residue.
    ``change_radii`` maps element symbols to radii in nm to override the defaults.
    Frames are independent. Neighbour search is quadratic in atom count per frame.
    """
    if mode not in ("atom", "residue"):
        raise ValueError("mode must be 'atom' or 'residue'")
    from .. import backend
    top = ens.topology
    override = change_radii or {}
    radii = np.array([override.get(str(e), _radius(str(e))) for e in top.atom_elements],
                     dtype=np.float64) + probe_radius
    points = sphere_points(n_sphere_points)
    area_per_point = 4.0 * np.pi * radii ** 2 / n_sphere_points
    out = np.zeros((ens.n_frames, ens.n_atoms), dtype=np.float32)
    if ens.n_atoms:
        if backend.get_backend() == "torch":
            from ._torch import sasa_frame as count
        else:
            count = _exposed_points
        for f in range(ens.n_frames):
            out[f] = area_per_point * count(np.asarray(ens.xyz[f], dtype=np.float64), radii, points)
    if mode == "residue":
        res = np.zeros((ens.n_frames, top.n_residues), dtype=np.float32)
        np.add.at(res, (slice(None), top.atom_residue), out)
        return res
    return out
