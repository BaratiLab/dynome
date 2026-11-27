"""Residue-residue contact distances."""
from __future__ import annotations

import numpy as np

from ..core.topology import PROTEIN_RESIDUES
from ._stream import streamed
from .geometry import _box, _xyz, minimum_image

_SCHEMES = ("ca", "closest", "closest-heavy", "sidechain", "sidechain-heavy")


def _residue_atoms(top, scheme):
    """For each residue, the atom indices that represent it under ``scheme``."""
    groups = []
    heavy = ~top.is_hydrogen
    starts = top.residue_starts
    for r in range(top.n_residues):
        idx = np.arange(starts[r], starts[r + 1])
        if scheme == "ca":
            idx = idx[top.atom_names[idx] == "CA"]
        elif scheme == "closest-heavy":
            idx = idx[heavy[idx]]
        elif scheme in ("sidechain", "sidechain-heavy"):
            side = idx[top.is_sidechain[idx]]
            if scheme == "sidechain-heavy" and heavy[side].any():
                side = side[heavy[side]]     # glycine has no heavy side chain: keep its hydrogens
            if len(side) == 0:               # no side-chain atoms at all: use the alpha carbon
                side = idx[top.atom_names[idx] == "CA"]
            idx = side
        groups.append(idx)
    return groups


@streamed(0)
def compute_contacts(ens, contacts="all", scheme: str = "closest-heavy",
                     ignore_nonprotein: bool = True, periodic: bool = True):
    """Distance between pairs of residues in every frame.

    ``contacts`` is ``"all"`` (every pair at least three residues apart) or an array of residue
    index pairs. ``scheme`` picks which atoms stand for a residue: ``"ca"``, ``"closest"``,
    ``"closest-heavy"``, ``"sidechain"`` or ``"sidechain-heavy"``.

    Returns (distances (n_frames, n_pairs) in nm, residue_pairs (n_pairs, 2)).
    """
    if scheme not in _SCHEMES:
        raise ValueError(f"scheme must be one of {_SCHEMES}, got {scheme!r}")
    top = ens.topology
    if isinstance(contacts, str):
        if contacts != "all":
            raise ValueError("contacts must be 'all' or an array of residue pairs")
        residues = np.arange(top.n_residues)
        if ignore_nonprotein:
            has_ca = np.zeros(top.n_residues, dtype=bool)
            has_ca[top.atom_residue[top.atom_names == "CA"]] = True
            protein = np.array([n in PROTEIN_RESIDUES
                                for n in top.residue_names], dtype=bool)
            residues = residues[has_ca & protein]
        pairs = np.array([(i, j) for a, i in enumerate(residues) for j in residues[a + 1:]
                          if j - i >= 3], dtype=np.int64).reshape(-1, 2)
    else:
        pairs = np.asarray(contacts, dtype=np.int64).reshape(-1, 2)
        if len(pairs) and (pairs.min() < 0 or pairs.max() >= top.n_residues):
            raise ValueError("residue index out of range in contacts")

    groups = _residue_atoms(top, scheme)
    used = np.unique(pairs)
    for r in used:
        if len(groups[r]) == 0:
            raise ValueError(f"residue {top.residue(int(r))} has no atoms for scheme {scheme!r}")
    xyz, box = _xyz(ens), _box(ens, periodic)
    out = np.empty((ens.n_frames, len(pairs)), dtype=np.float32)
    for k, (i, j) in enumerate(pairs):
        a, b = groups[i], groups[j]
        d = xyz[:, a][:, :, None, :] - xyz[:, b][:, None, :, :]
        d = minimum_image(d.reshape(ens.n_frames, -1, 3), box)
        out[:, k] = np.sqrt(np.einsum("fki,fki->fk", d, d).min(axis=1))
    return out, pairs
