"""Distances, angles, dihedrals and other per-frame geometry. NumPy reference kernels."""
from __future__ import annotations

import itertools
import numpy as np

from ._stream import streamed

_SHIFTS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.float64)


def _xyz(ens) -> np.ndarray:
    return np.asarray(ens.xyz, dtype=np.float64)


def _box(ens, periodic: bool):
    if not periodic or getattr(ens, "unitcell_lengths", None) is None:
        return None
    return np.asarray(ens.unitcell_vectors, dtype=np.float64)


def _index_array(values, width: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64)
    arr = arr.reshape(-1, width) if arr.size else np.zeros((0, width), dtype=np.int64)
    return arr


def minimum_image(d: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    """Wrap displacement vectors ``d`` (F, K, 3) to the nearest periodic image.

    ``box`` holds the cell vectors as rows, shape (F, 3, 3). Orthorhombic cells use the direct
    formula; triclinic cells are also checked against the 26 neighbouring images, so the result
    is the true minimum image even for strongly skewed cells.
    """
    if box is None:
        return d
    off_diagonal = box - np.einsum("fii->fi", box)[:, :, None] * np.eye(3)
    if np.allclose(off_diagonal, 0.0, atol=1e-7):
        lengths = np.einsum("fii->fi", box)[:, None, :]
        return d - lengths * np.round(d / lengths)
    inv = np.linalg.inv(box)
    frac = np.einsum("fki,fij->fkj", d, inv)
    frac -= np.round(frac)
    d = np.einsum("fki,fij->fkj", frac, box)
    shifts = np.einsum("si,fij->fsj", _SHIFTS, box)             # (F, 27, 3)
    best, best_len = d.copy(), np.einsum("fki,fki->fk", d, d)
    for s in range(shifts.shape[1]):
        cand = d + shifts[:, s][:, None, :]
        length = np.einsum("fki,fki->fk", cand, cand)
        better = length < best_len
        best[better], best_len[better] = cand[better], length[better]
    return best


@streamed()
def compute_displacements(ens, atom_pairs, periodic: bool = True) -> np.ndarray:
    """Vectors from the first to the second atom of each pair; shape (n_frames, n_pairs, 3)."""
    pairs = _index_array(atom_pairs, 2, "atom_pairs")
    xyz = _xyz(ens)
    d = xyz[:, pairs[:, 1]] - xyz[:, pairs[:, 0]]
    return minimum_image(d, _box(ens, periodic)).astype(np.float32)


@streamed()
def compute_distances(ens, atom_pairs, periodic: bool = True) -> np.ndarray:
    """Distance between each pair of atoms in each frame; shape (n_frames, n_pairs), nm."""
    from .. import backend
    pairs = _index_array(atom_pairs, 2, "atom_pairs")
    box = _box(ens, periodic)
    if box is None and len(pairs):
        if backend.get_backend() == "torch":
            from ._torch import distances
            return distances(np.asarray(ens.xyz), pairs)
        # Work in frame blocks small enough to stay in cache, one Cartesian component at a
        # time, so each gather is a run of short contiguous row copies.
        xyz = np.asarray(ens.xyz, dtype=np.float32)
        i, j = pairs[:, 0], pairs[:, 1]
        out = np.empty((ens.n_frames, len(pairs)), dtype=np.float32)
        block = int(min(max(320_000 // len(pairs), 8), 1024))
        for s in range(0, ens.n_frames, block):
            chunk = xyz[s:s + block]
            total = None
            for c in range(3):
                column = np.ascontiguousarray(chunk[:, :, c].T)        # (n_atoms, block)
                d = column[j]
                d -= column[i]
                d *= d
                total = d if total is None else np.add(total, d, out=total)
            np.sqrt(total, out=total)
            out[s:s + block] = total.T
        return out
    xyz = _xyz(ens)
    d = minimum_image(np.take(xyz, pairs[:, 1], axis=1) - np.take(xyz, pairs[:, 0], axis=1), box)
    return np.sqrt(np.einsum("fki,fki->fk", d, d)).astype(np.float32)


@streamed()
def compute_angles(ens, angle_indices, periodic: bool = True) -> np.ndarray:
    """Angle at the middle atom of each triplet; shape (n_frames, n_angles), radians."""
    idx = _index_array(angle_indices, 3, "angle_indices")
    xyz, box = _xyz(ens), _box(ens, periodic)
    u = minimum_image(xyz[:, idx[:, 0]] - xyz[:, idx[:, 1]], box)
    v = minimum_image(xyz[:, idx[:, 2]] - xyz[:, idx[:, 1]], box)
    cos = np.einsum("fki,fki->fk", u, v) / (np.linalg.norm(u, axis=2) * np.linalg.norm(v, axis=2))
    return np.arccos(np.clip(cos, -1.0, 1.0)).astype(np.float32)


@streamed()
def compute_dihedrals(ens, indices, periodic: bool = True) -> np.ndarray:
    """Torsion angle of each atom quartet; shape (n_frames, n_dihedrals), radians in (-pi, pi]."""
    idx = _index_array(indices, 4, "indices")
    xyz, box = _xyz(ens), _box(ens, periodic)
    b1 = minimum_image(xyz[:, idx[:, 1]] - xyz[:, idx[:, 0]], box)
    b2 = minimum_image(xyz[:, idx[:, 2]] - xyz[:, idx[:, 1]], box)
    b3 = minimum_image(xyz[:, idx[:, 3]] - xyz[:, idx[:, 2]], box)
    c1 = np.cross(b2, b3)
    c2 = np.cross(b1, b2)
    p1 = np.einsum("fki,fki->fk", b1, c1) * np.linalg.norm(b2, axis=2)
    p2 = np.einsum("fki,fki->fk", c1, c2)
    return np.arctan2(p1, p2).astype(np.float32)


# -- backbone torsions --------------------------------------------------------------------------
def _backbone_quartets(top, pattern):
    """Atom quartets for a backbone torsion. ``pattern`` is four (atom name, residue offset)."""
    lookup = {}
    for i in range(top.n_atoms):
        lookup.setdefault((int(top.atom_residue[i]), str(top.atom_names[i])), i)
    out = []
    lo = min(off for _, off in pattern)
    hi = max(off for _, off in pattern)
    for r in range(top.n_residues):
        if r + lo < 0 or r + hi >= top.n_residues:
            continue
        if top.residue_chain[r + lo] != top.residue_chain[r + hi]:
            continue
        quartet = [lookup.get((r + off, name)) for name, off in pattern]
        if all(q is not None for q in quartet):
            out.append(quartet)
    return np.asarray(out, dtype=np.int64).reshape(-1, 4)


def _torsion(ens, pattern, periodic):
    idx = _backbone_quartets(ens.topology, pattern)
    return idx, compute_dihedrals(ens, idx, periodic)


@streamed(1)
def compute_phi(ens, periodic: bool = True):
    """Backbone phi (C-N-CA-C). Returns (atom indices (n, 4), angles (n_frames, n))."""
    return _torsion(ens, (("C", -1), ("N", 0), ("CA", 0), ("C", 0)), periodic)


@streamed(1)
def compute_psi(ens, periodic: bool = True):
    """Backbone psi (N-CA-C-N). Returns (atom indices (n, 4), angles (n_frames, n))."""
    return _torsion(ens, (("N", 0), ("CA", 0), ("C", 0), ("N", 1)), periodic)


@streamed(1)
def compute_omega(ens, periodic: bool = True):
    """Backbone omega (CA-C-N-CA). Returns (atom indices (n, 4), angles (n_frames, n))."""
    return _torsion(ens, (("CA", 0), ("C", 0), ("N", 1), ("CA", 1)), periodic)


# -- whole-molecule observables ---------------------------------------------------------------
@streamed()
def compute_center_of_mass(ens, select=None) -> np.ndarray:
    """Mass-weighted centre of each frame; shape (n_frames, 3), nm."""
    idx = np.arange(ens.n_atoms) if select is None else ens.topology.select(select)
    m = ens.topology.masses[idx]
    return np.einsum("fai,a->fi", _xyz(ens)[:, idx], m) / m.sum()


@streamed()
def compute_center_of_geometry(ens) -> np.ndarray:
    """Unweighted centre of each frame; shape (n_frames, 3), nm."""
    return _xyz(ens).mean(axis=1)


@streamed()
def compute_rg(ens, masses=None) -> np.ndarray:
    """Radius of gyration of each frame, nm. Equal masses unless ``masses`` is given."""
    xyz = _xyz(ens)
    m = np.ones(ens.n_atoms) if masses is None else np.asarray(masses, dtype=np.float64)
    com = np.einsum("fai,a->fi", xyz, m) / m.sum()
    diff = xyz - com[:, None]
    sq = np.einsum("fai,fai->fa", diff, diff)
    return np.sqrt(sq @ m / m.sum())


@streamed("list")
def compute_neighbors(ens, cutoff: float, query_indices, haystack_indices=None,
                      periodic: bool = True) -> list:
    """For each frame, the haystack atoms within ``cutoff`` nm of at least one *other* query atom.

    As in MDTraj, a query atom that is also in the haystack is returned when a different query
    atom lies within the cutoff. Each frame's result is sorted by atom index.
    """
    query = np.asarray(query_indices, dtype=np.int64)
    hay = (np.arange(ens.n_atoms) if haystack_indices is None
           else np.asarray(haystack_indices, dtype=np.int64))
    xyz, box = _xyz(ens), _box(ens, periodic)
    not_self = hay[:, None] != query[None, :]
    out = []
    for f in range(ens.n_frames):
        d = xyz[f, hay][:, None, :] - xyz[f, query][None, :, :]                  # (H, Q, 3)
        d = minimum_image(d.reshape(1, -1, 3), None if box is None else box[f:f + 1])
        dist2 = np.einsum("fki,fki->fk", d, d).reshape(len(hay), len(query))
        out.append(np.sort(hay[((dist2 < cutoff * cutoff) & not_self).any(axis=1)]))
    return out
