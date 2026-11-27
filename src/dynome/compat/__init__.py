"""Drop-in names for MDTraj scripts: ``import dynome.compat as md``.

Covers the most used part of the MDTraj API. Units and return shapes follow MDTraj:
nanometres, radians for angles, picoseconds, float32 coordinates.
"""
from __future__ import annotations

import numpy as np

from ..core.ensemble import Ensemble
from ..core.topology import Topology
from ..io import load as _load
from ..kernels import (compute_angles, compute_center_of_geometry, compute_center_of_mass,
                       compute_contacts, compute_dihedrals, compute_displacements,
                       compute_distances, compute_neighbors, compute_omega, compute_phi,
                       compute_psi, compute_rg, rmsd, rmsf, shrake_rupley)


class Trajectory(Ensemble):
    """An Ensemble with MDTraj's constructor and a time axis that always exists."""

    def __init__(self, xyz, topology, time=None, unitcell_lengths=None, unitcell_angles=None,
                 **kwargs):
        xyz = np.asarray(xyz, dtype=np.float32)
        n = 1 if xyz.ndim == 2 else xyz.shape[0]
        if time is None:
            time = np.arange(n, dtype=np.float64)
        super().__init__(xyz, topology, time, unitcell_lengths, unitcell_angles, **kwargs)

    @classmethod
    def _wrap(cls, ens: Ensemble) -> "Trajectory":
        return cls(ens.xyz, ens.topology, ens.time, ens.unitcell_lengths, ens.unitcell_angles,
                   weights=ens._weights, annotations=ens.annotations, provenance=ens.provenance,
                   members=ens.members)

    @property
    def timestep(self) -> float:
        return float(self.time[1] - self.time[0]) if self.n_frames > 1 else 0.0

    def __getitem__(self, key):
        return self._wrap(super().__getitem__(key))

    slice = __getitem__

    def atom_slice(self, atom_indices, inplace: bool = False):
        out = self._wrap(super().atom_slice(atom_indices))
        if inplace:
            self.__dict__.update(out.__dict__)
            return self
        return out

    def join(self, other, check_topology: bool = True, discard_overlapping_frames: bool = False):
        return self._wrap(super().join(other, check_topology))

    def stack(self, other):
        return self._wrap(super().stack(other))

    def copy(self):
        return self._wrap(super().copy())

    def __repr__(self) -> str:
        cell = "unitcells" if self.unitcell_lengths is not None else "no unitcells"
        return (f"<dynome.compat.Trajectory with {self.n_frames} frames, {self.n_atoms} atoms, "
                f"{self.n_residues} residues, {cell}>")


def load(filename_or_filenames, top=None, stride=None, atom_indices=None, **kwargs) -> Trajectory:
    """Load a trajectory. Extra MDTraj keyword arguments are accepted and ignored.

    Atom names are kept exactly as written in the file (MDTraj's ``standard_names=False``).
    """
    return Trajectory._wrap(_load(filename_or_filenames, top=top, stride=stride,
                                  atom_indices=atom_indices))


def load_pdb(filename, stride=None, atom_indices=None, **kwargs) -> Trajectory:
    return load(filename, stride=stride, atom_indices=atom_indices)


def load_frame(filename, index, top=None, atom_indices=None, **kwargs) -> Trajectory:
    return load(filename, top=top, atom_indices=atom_indices)[index]


def load_topology(filename, **kwargs) -> Topology:
    return _load(filename).topology


def iterload(filename, chunk: int = 100, top=None, stride: int = 1, atom_indices=None, **kwargs):
    """Yield a trajectory in pieces of ``chunk`` frames without loading it whole.

    Dynome stores are read lazily; other formats are streamed through MDTraj when it is
    installed, and PDB/XYZ files (which are small) are loaded and then sliced.
    """
    import os
    from ..io import _kind, _mdtraj
    from ..store import is_store, open_store
    if os.path.isdir(filename) and is_store(filename):
        for piece in open_store(filename).iter_chunks(chunk, atom_indices, stride):
            yield Trajectory._wrap(piece)
        return
    if _kind(filename) in ("pdb", "xyz", "native"):
        whole = load(filename, top=top, atom_indices=atom_indices)[::stride]
        for s in range(0, whole.n_frames, chunk):
            yield whole[s:s + chunk]
        return
    md = _mdtraj(filename)
    kw = {"chunk": chunk, "stride": stride, "atom_indices": atom_indices}
    if top is not None:
        kw["top"] = (_load(top).topology if isinstance(top, (str, os.PathLike)) else
                     getattr(top, "topology", top)).to_mdtraj()
    for piece in md.iterload(os.fspath(filename), **kw):
        yield Trajectory._wrap(Ensemble.from_mdtraj(piece))


def join(trajs, check_topology: bool = True, discard_overlapping_frames: bool = False) -> Trajectory:
    trajs = list(trajs)
    if not trajs:
        raise ValueError("join needs at least one trajectory")
    first = trajs[0] if isinstance(trajs[0], Trajectory) else Trajectory._wrap(trajs[0])
    return first.join(trajs[1:], check_topology) if len(trajs) > 1 else first


__all__ = [
    "Topology", "Trajectory", "compute_angles", "compute_center_of_geometry",
    "compute_center_of_mass", "compute_contacts", "compute_dihedrals", "compute_displacements",
    "compute_distances", "compute_neighbors", "compute_omega", "compute_phi", "compute_psi",
    "compute_rg", "iterload", "join", "load", "load_frame", "load_pdb", "load_topology", "rmsd", "rmsf",
    "shrake_rupley",
]
