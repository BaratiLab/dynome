"""Ensemble: a set of conformations from any source, with weights and provenance."""
from __future__ import annotations

import numpy as np

from .topology import Topology


def cell_vectors(lengths, angles) -> np.ndarray:
    """Unit-cell vectors (rows a, b, c) from lengths (nm) and angles (degrees); shape (F, 3, 3)."""
    lengths = np.asarray(lengths, dtype=np.float64)
    al, be, ga = np.deg2rad(np.asarray(angles, dtype=np.float64)).T
    a, b, c = lengths.T
    zero = np.zeros_like(a)
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(np.maximum(c * c - cx * cx - cy * cy, 0.0))
    v = np.stack([
        np.stack([a, zero, zero], axis=1),
        np.stack([b * np.cos(ga), b * np.sin(ga), zero], axis=1),
        np.stack([cx, cy, cz], axis=1),
    ], axis=1)
    v[np.abs(v) < 1e-9] = 0.0
    return v


class Ensemble:
    """Conformations of one molecular system.

    Unlike a trajectory, an ensemble need not be ordered in time: frames may come from MD,
    from a generative emulator or from a structure predictor. Each frame has a statistical
    weight, and the ensemble records where it came from.

    Parameters
    ----------
    xyz : array, shape (n_frames, n_atoms, 3) or (n_atoms, 3), nanometres
    topology : Topology
    time : array (n_frames,) in picoseconds, or None when frames have no time order
    unitcell_lengths, unitcell_angles : arrays (n_frames, 3) or (3,), nm and degrees, or None
    weights : array (n_frames,), unnormalised statistical weights; None means uniform
    annotations : dict of named arrays, per atom or per residue (e.g. predictor confidence)
    provenance : dict describing the source (e.g. {"source": "md", "engine": "openmm"})
    members : int array (n_frames,), which independent run or sample batch a frame belongs to
    """

    def __init__(self, xyz, topology: Topology, time=None, unitcell_lengths=None,
                 unitcell_angles=None, weights=None, annotations=None, provenance=None,
                 members=None):
        xyz = np.asarray(xyz, dtype=np.float32)
        if xyz.ndim == 2:
            xyz = xyz[None]
        if xyz.ndim != 3 or xyz.shape[2] != 3:
            raise ValueError(f"xyz must have shape (n_frames, n_atoms, 3), got {xyz.shape}")
        if topology is not None and xyz.shape[1] != topology.n_atoms:
            raise ValueError(f"xyz has {xyz.shape[1]} atoms but topology has {topology.n_atoms}")
        self.xyz = xyz
        self.topology = topology
        n = xyz.shape[0]
        self.time = None if time is None else self._per_frame(time, n, "time", np.float64)
        self.unitcell_lengths = self._cell(unitcell_lengths, n, "unitcell_lengths")
        self.unitcell_angles = self._cell(unitcell_angles, n, "unitcell_angles")
        if (self.unitcell_lengths is None) != (self.unitcell_angles is None):
            raise ValueError("give both unitcell_lengths and unitcell_angles, or neither")
        self._weights = None if weights is None else self._per_frame(weights, n, "weights", np.float64)
        if self._weights is not None and (np.any(self._weights < 0) or self._weights.sum() <= 0):
            raise ValueError("weights must be non-negative and not all zero")
        self.annotations = dict(annotations or {})
        self.provenance = dict(provenance or {})
        self.members = (np.zeros(n, dtype=np.int64) if members is None
                        else self._per_frame(members, n, "members", np.int64))

    @staticmethod
    def _per_frame(values, n, name, dtype):
        arr = np.asarray(values, dtype=dtype).reshape(-1)
        if arr.shape[0] != n:
            raise ValueError(f"{name} has {arr.shape[0]} entries for {n} frames")
        return arr

    @staticmethod
    def _cell(values, n, name):
        if values is None:
            return None
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.tile(arr, (n, 1))
        if arr.shape != (n, 3):
            raise ValueError(f"{name} must have shape ({n}, 3), got {arr.shape}")
        return arr

    # -- sizes and aliases ---------------------------------------------------------------------
    @property
    def top(self) -> Topology:
        return self.topology

    @property
    def n_frames(self) -> int:
        return self.xyz.shape[0]

    @property
    def n_atoms(self) -> int:
        return self.xyz.shape[1]

    @property
    def n_residues(self) -> int:
        return self.topology.n_residues

    @property
    def n_chains(self) -> int:
        return self.topology.n_chains

    @property
    def has_time(self) -> bool:
        return self.time is not None

    @property
    def unitcell_vectors(self):
        if self.unitcell_lengths is None:
            return None
        return cell_vectors(self.unitcell_lengths, self.unitcell_angles).astype(np.float32)

    def __len__(self) -> int:
        return self.n_frames

    def __repr__(self) -> str:
        src = self.provenance.get("source")
        extra = f", source={src!r}" if src else ""
        cell = "unitcells" if self.unitcell_lengths is not None else "no unitcells"
        return (f"<dynome.Ensemble with {self.n_frames} frames, {self.n_atoms} atoms, "
                f"{self.n_residues} residues, {cell}{extra}>")

    # -- weights -------------------------------------------------------------------------------
    @property
    def weights(self) -> np.ndarray:
        """Normalised per-frame weights (sum to 1). Uniform unless set."""
        if self._weights is None:
            return np.full(self.n_frames, 1.0 / max(self.n_frames, 1))
        return self._weights / self._weights.sum()

    @weights.setter
    def weights(self, values):
        self._weights = None if values is None else self._per_frame(
            values, self.n_frames, "weights", np.float64)

    @property
    def effective_sample_size(self) -> float:
        """Kish effective number of frames: 1 / sum(w^2). Equals n_frames for uniform weights."""
        w = self.weights
        return float(1.0 / np.sum(w * w)) if len(w) else 0.0

    def average(self, values) -> np.ndarray:
        """Weighted ensemble average of a per-frame observable (first axis = frames)."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape[0] != self.n_frames:
            raise ValueError(f"values has {values.shape[0]} rows for {self.n_frames} frames")
        return np.tensordot(self.weights, values, axes=(0, 0))

    def resample(self, n: int, seed=None) -> "Ensemble":
        """Draw ``n`` frames with probability equal to their weights; the result is unweighted."""
        rng = np.random.default_rng(seed)
        out = self[rng.choice(self.n_frames, size=n, p=self.weights)]
        out._weights = None
        return out

    # -- slicing and combining -----------------------------------------------------------------
    def __getitem__(self, key) -> "Ensemble":
        if isinstance(key, (int, np.integer)):
            key = [range(self.n_frames)[key]]
        pick = lambda a: None if a is None else a[key]
        return Ensemble(self.xyz[key], self.topology, pick(self.time), pick(self.unitcell_lengths),
                        pick(self.unitcell_angles), pick(self._weights), self.annotations,
                        self.provenance, self.members[key])

    slice = __getitem__

    def atom_slice(self, atom_indices) -> "Ensemble":
        """A new ensemble with only the given atoms (indices must be increasing)."""
        idx = np.asarray(atom_indices, dtype=np.int64)
        top = self.topology.subset(idx)
        ann = {}
        res_idx = np.unique(self.topology.atom_residue[idx])
        for k, v in self.annotations.items():
            v = np.asarray(v)
            if v.shape[:1] == (self.n_atoms,):
                ann[k] = v[idx]
            elif v.shape[:1] == (self.n_residues,):
                ann[k] = v[res_idx]
            else:
                ann[k] = v
        return Ensemble(self.xyz[:, idx], top, self.time, self.unitcell_lengths,
                        self.unitcell_angles, self._weights, ann, self.provenance, self.members)

    def join(self, other, check_topology: bool = True) -> "Ensemble":
        """Append the frames of one or more ensembles. Each joined ensemble becomes new members.

        Time is kept only if every part has it. Weights are kept as given, so parts that carry
        weights should use a common scale; an unweighted part counts 1 per frame.
        """
        parts = [self] + (list(other) if isinstance(other, (list, tuple)) else [other])
        for p in parts[1:]:
            if p.n_atoms != self.n_atoms or (check_topology and p.topology != self.topology):
                raise ValueError("cannot join ensembles with different topologies")
        cat = lambda xs: None if any(x is None for x in xs) else np.concatenate(xs)
        weighted = any(p._weights is not None for p in parts)
        weights = (np.concatenate([np.ones(p.n_frames) if p._weights is None else p._weights
                                   for p in parts]) if weighted else None)
        members, offset = [], 0
        for p in parts:
            members.append(p.members + offset)
            offset += int(p.members.max()) + 1 if p.n_frames else 0
        prov = self.provenance if all(p.provenance == self.provenance for p in parts) else {
            "source": "joined", "parts": [p.provenance for p in parts]}
        return Ensemble(np.concatenate([p.xyz for p in parts]), self.topology,
                        cat([p.time for p in parts]), cat([p.unitcell_lengths for p in parts]),
                        cat([p.unitcell_angles for p in parts]), weights, self.annotations, prov,
                        np.concatenate(members))

    def stack(self, other) -> "Ensemble":
        """Combine the atoms of two ensembles with the same number of frames."""
        if other.n_frames != self.n_frames:
            raise ValueError("stack needs the same number of frames")
        return Ensemble(np.concatenate([self.xyz, other.xyz], axis=1),
                        self.topology.join(other.topology), self.time, self.unitcell_lengths,
                        self.unitcell_angles, self._weights, None, self.provenance, self.members)

    def copy(self) -> "Ensemble":
        cp = lambda a: None if a is None else a.copy()
        return Ensemble(self.xyz.copy(), self.topology.copy(), cp(self.time),
                        cp(self.unitcell_lengths), cp(self.unitcell_angles), cp(self._weights),
                        {k: np.copy(v) for k, v in self.annotations.items()},
                        dict(self.provenance), self.members.copy())

    # -- geometry in place ---------------------------------------------------------------------
    def center_coordinates(self, mass_weighted: bool = False) -> "Ensemble":
        """Move each frame's centre (of geometry, or of mass) to the origin, in place."""
        if mass_weighted:
            m = self.topology.masses
            c = np.einsum("fai,a->fi", self.xyz.astype(np.float64), m) / m.sum()
        else:
            c = self.xyz.mean(axis=1, dtype=np.float64)
        self.xyz = (self.xyz - c[:, None, :]).astype(np.float32)
        return self

    def superpose(self, reference=None, frame: int = 0, atom_indices=None,
                  ref_atom_indices=None, parallel: bool = True) -> "Ensemble":
        """Rotate and translate every frame onto ``reference[frame]``, in place (least squares)."""
        from ..kernels.rmsd import superpose
        reference = self if reference is None else reference
        self.xyz = superpose(self.xyz, reference.xyz[frame], atom_indices, ref_atom_indices)
        return self

    # -- I/O and interop -----------------------------------------------------------------------
    def save(self, path, **kwargs) -> None:
        from ..io import save
        save(self, path, **kwargs)

    @classmethod
    def from_mdtraj(cls, traj, **kwargs) -> "Ensemble":
        kwargs.setdefault("provenance", {"source": "mdtraj"})
        return cls(traj.xyz, Topology.from_mdtraj(traj.topology), traj.time,
                   traj.unitcell_lengths, traj.unitcell_angles, **kwargs)

    def to_mdtraj(self):
        import mdtraj
        time = self.time if self.time is not None else np.arange(self.n_frames, dtype=np.float64)
        return mdtraj.Trajectory(self.xyz, self.topology.to_mdtraj(), time=time,
                                 unitcell_lengths=self.unitcell_lengths,
                                 unitcell_angles=self.unitcell_angles)
