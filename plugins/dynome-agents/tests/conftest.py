import os
import shutil

import numpy as np
import pytest

import dynome as dn
from dynome_agents import Workspace, build_registry

PDB = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tests", "data", "2EQQ.pdb")


def toy_trajectories(n_traj=3, n_frames=4000, seed=0):
    """Four atoms whose torsion hops between three wells; returns a time-ordered Ensemble."""
    rng = np.random.default_rng(seed)
    P = np.array([[0.97, 0.03, 0.0], [0.02, 0.96, 0.02], [0.0, 0.05, 0.95]])
    cum, centers = np.cumsum(P, axis=1), np.deg2rad([-60.0, 60.0, 180.0])
    xyz, members, time = [], [], []
    for k in range(n_traj):
        s = np.zeros(n_frames, dtype=int)
        u = rng.random(n_frames)
        for t in range(1, n_frames):
            s[t] = np.searchsorted(cum[s[t - 1]], u[t])
        phi = centers[s] + rng.normal(0, 0.2, n_frames)
        x = np.zeros((n_frames, 4, 3))
        x[:, 0], x[:, 2] = [-0.05, 0.14, 0.0], [0.15, 0.0, 0.0]
        x[:, 3] = np.stack([np.full(n_frames, 0.2), 0.14 * np.cos(phi), 0.14 * np.sin(phi)], axis=1)
        xyz.append(x)
        members.append(np.full(n_frames, k))
        time.append(np.arange(n_frames) * 2.0)
    top = dn.Topology(["C1", "C2", "C3", "C4"], ["C"] * 4, [0] * 4, ["LIG"], [1], [0])
    return dn.Ensemble(np.concatenate(xyz), top, time=np.concatenate(time),
                       members=np.concatenate(members))


@pytest.fixture
def ws(tmp_path):
    shutil.copy(PDB, tmp_path / "peptide.pdb")
    dn.save(dn.load(PDB), tmp_path / "peptide.dynome", chunk_frames=6)
    return Workspace(tmp_path)


@pytest.fixture(scope="session")
def reg():
    return build_registry()
