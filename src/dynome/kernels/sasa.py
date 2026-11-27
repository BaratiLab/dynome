"""Solvent-accessible surface area by the Shrake-Rupley algorithm (J. Mol. Biol. 79, 351, 1973)."""
from __future__ import annotations

import numpy as np

from ..core.elements import radius as _radius


def sphere_points(n: int) -> np.ndarray:
    """``n`` near-uniform points on the unit sphere (golden-section spiral)."""
    inc = np.pi * (3.0 - np.sqrt(5.0))
    offset = 2.0 / n
    i = np.arange(n)
    y = i * offset - 1.0 + offset / 2.0
    r = np.sqrt(np.maximum(1.0 - y * y, 0.0))
    phi = i * inc
    return np.stack([np.cos(phi) * r, y, np.sin(phi) * r], axis=1)


def shrake_rupley(ens, probe_radius: float = 0.14, n_sphere_points: int = 960,
                  mode: str = "atom", change_radii=None) -> np.ndarray:
    """Solvent-accessible surface area, nm^2.

    ``mode="atom"`` returns (n_frames, n_atoms); ``mode="residue"`` sums atoms per residue.
    ``change_radii`` maps element symbols to van der Waals radii in nm to override defaults.
    """
    if mode not in ("atom", "residue"):
        raise ValueError("mode must be 'atom' or 'residue'")
    top = ens.topology
    override = change_radii or {}
    radii = np.array([override.get(str(e), _radius(str(e))) for e in top.atom_elements]) + probe_radius
    points = sphere_points(n_sphere_points)
    xyz = np.asarray(ens.xyz, dtype=np.float64)
    n_atoms = ens.n_atoms
    area_per_point = 4.0 * np.pi * radii ** 2 / n_sphere_points
    out = np.zeros((ens.n_frames, n_atoms), dtype=np.float32)
    max_r = radii.max() if n_atoms else 0.0
    for f in range(ens.n_frames):
        x = xyz[f]
        # Uniform grid so each atom is only tested against nearby atoms.
        cell = max(2.0 * max_r, 1e-6)
        keys = np.floor((x - x.min(axis=0)) / cell).astype(np.int64)
        table: dict = {}
        for i, key in enumerate(map(tuple, keys)):
            table.setdefault(key, []).append(i)
        for i in range(n_atoms):
            kx, ky, kz = keys[i]
            cand = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                    for j in table.get((kx + dx, ky + dy, kz + dz), ())]
            cand = np.array(cand, dtype=np.int64)
            cand = cand[cand != i]
            d2 = np.einsum("ji,ji->j", x[cand] - x[i], x[cand] - x[i])
            near = cand[d2 < (radii[i] + radii[cand]) ** 2]
            if len(near) == 0:
                out[f, i] = area_per_point[i] * n_sphere_points
                continue
            pts = x[i] + radii[i] * points                                  # (P, 3)
            diff = pts[:, None, :] - x[near][None, :, :]                    # (P, K, 3)
            buried = (np.einsum("pki,pki->pk", diff, diff) < radii[near] ** 2).any(axis=1)
            out[f, i] = area_per_point[i] * np.count_nonzero(~buried)
    if mode == "residue":
        res = np.zeros((ens.n_frames, top.n_residues), dtype=np.float32)
        np.add.at(res, (slice(None), top.atom_residue), out)
        return res
    return out
