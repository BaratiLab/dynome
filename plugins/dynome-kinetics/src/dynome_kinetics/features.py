"""Turn an ensemble into per-trajectory feature matrices for kinetic analysis."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import dynome as dn


class KineticsError(ValueError):
    """The ensemble cannot be used for kinetics as given; the message says why."""


@dataclass
class FeatureSet:
    """Features split into independent trajectories.

    data[k] has shape (frames in trajectory k, n_features). ``frames[k]`` holds the positions
    of those frames in the source ensemble, so results can be mapped back to it.
    """
    data: list
    labels: list
    frames: list
    dt_ps: float
    spec: tuple = field(default=())

    @property
    def n_features(self) -> int:
        return len(self.labels)

    @property
    def n_frames(self) -> int:
        return int(sum(len(d) for d in self.data))

    @property
    def n_trajectories(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return (f"<FeatureSet: {self.n_trajectories} trajectories, {self.n_frames} frames, "
                f"{self.n_features} features, dt = {self.dt_ps:g} ps>")


def trajectory_runs(ens) -> list:
    """Frame positions of each independent trajectory: consecutive frames sharing a member id."""
    members = np.asarray(ens.members)
    if len(members) == 0:
        return []
    breaks = np.flatnonzero(np.diff(members) != 0) + 1
    return np.split(np.arange(len(members)), breaks)


def time_step(ens, runs, rtol: float = 1e-3) -> float:
    """The single frame spacing (ps) shared by every trajectory, or raise KineticsError."""
    if ens.time is None:
        raise KineticsError(
            "kinetics needs time-ordered frames, and this ensemble has no time axis (as with "
            "emulator or predictor samples). Use it to seed simulations, then analyse those.")
    steps = []
    time = np.asarray(ens.time, dtype=np.float64)
    for k, run in enumerate(runs):
        if len(run) < 2:
            continue
        d = np.diff(time[run])
        if np.any(d <= 0):
            raise KineticsError(f"time does not increase within trajectory {k}")
        if d.max() - d.min() > rtol * d.mean():
            raise KineticsError(
                f"trajectory {k} has uneven frame spacing ({d.min():g} to {d.max():g} ps); "
                "resave it at a fixed interval first")
        steps.append(d.mean())
    if not steps:
        raise KineticsError("every trajectory has a single frame; kinetics needs longer ones")
    steps = np.array(steps)
    if steps.max() - steps.min() > rtol * steps.mean():
        raise KineticsError(
            f"trajectories have different frame spacings ({steps.min():g} to {steps.max():g} "
            "ps); a lag time in frames would mean different things for each")
    return float(steps.mean())


def _sincos(angles, names):
    data = np.concatenate([np.sin(angles), np.cos(angles)], axis=1)
    return data, [f"sin({n})" for n in names] + [f"cos({n})" for n in names]


def _one(ens, item):
    """(array (n_frames, d), labels) for one feature description."""
    top = ens.topology
    kind, arg = (item, None) if isinstance(item, str) else (item[0], item[1]) \
        if isinstance(item, (tuple, list)) else (item, None)
    if callable(kind):
        data = np.asarray(kind(ens), dtype=np.float64)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or data.shape[0] != ens.n_frames:
            raise KineticsError("a custom feature must return an array (n_frames, n_features)")
        name = getattr(kind, "__name__", "custom")
        return data, [f"{name}[{i}]" for i in range(data.shape[1])]
    if kind == "backbone_torsions":
        parts, names = [], []
        for label, fn in (("phi", dn.compute_phi), ("psi", dn.compute_psi)):
            idx, ang = fn(ens)
            parts.append(ang)
            names += [f"{label} {top.atom(int(q[1])).residue}" for q in idx]
        if not names:
            raise KineticsError("no backbone torsions found; choose other features for this system")
        return _sincos(np.concatenate(parts, axis=1), names)
    if kind == "dihedrals":
        quartets = np.asarray(arg, dtype=np.int64).reshape(-1, 4)
        return _sincos(dn.compute_dihedrals(ens, quartets),
                       ["dihedral " + "-".join(map(str, q)) for q in quartets])
    if kind == "distances":
        pairs = np.asarray(arg, dtype=np.int64).reshape(-1, 2)
        return dn.compute_distances(ens, pairs), [f"dist {i}-{j}" for i, j in pairs]
    if kind == "ca_distances":
        ca = top.select("name CA")
        sep = 3 if arg is None else int(arg)
        pairs = np.array([(i, j) for a, i in enumerate(ca) for j in ca[a + sep:]],
                         dtype=np.int64).reshape(-1, 2)
        if len(pairs) == 0:
            raise KineticsError("too few CA atoms for ca_distances")
        return dn.compute_distances(ens, pairs), [
            f"dist {top.atom(int(i)).residue}-{top.atom(int(j)).residue}" for i, j in pairs]
    if kind == "contacts":
        dist, pairs = dn.compute_contacts(ens, scheme=arg or "closest-heavy")
        return dist, [f"contact {top.residue(int(i))}-{top.residue(int(j))}" for i, j in pairs]
    raise KineticsError(
        f"unknown feature {kind!r}; use 'backbone_torsions', 'ca_distances', 'contacts', "
        "('dihedrals', quartets), ('distances', pairs) or a function of the ensemble")


def featurize(ens, features=("backbone_torsions",)) -> FeatureSet:
    """Compute features for every frame and split them into independent trajectories.

    ``features`` is a list whose items are ``"backbone_torsions"`` (sine and cosine of phi and
    psi), ``"ca_distances"``, ``"contacts"``, ``("dihedrals", quartets)``,
    ``("distances", pairs)`` or a function ``f(ensemble) -> array (n_frames, d)``.
    Frames with different ``members`` values are never paired across the boundary.
    Works on in-memory and stored ensembles; the feature matrix itself is held in memory.
    """
    if isinstance(features, str) or callable(features) or (
            isinstance(features, tuple) and len(features) == 2 and isinstance(features[0], str)
            and not isinstance(features[1], str)):
        features = [features]
    if ens.n_frames == 0:
        raise KineticsError("the ensemble has no frames")
    runs = trajectory_runs(ens)
    dt = time_step(ens, runs)
    blocks, labels = [], []
    for item in features:
        data, names = _one(ens, item)
        blocks.append(np.asarray(data, dtype=np.float64))
        labels += names
    matrix = np.concatenate(blocks, axis=1)
    if not np.isfinite(matrix).all():
        raise KineticsError("features contain NaN or infinite values")
    return FeatureSet([matrix[r] for r in runs], labels, runs, dt, tuple(features))
