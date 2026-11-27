import numpy as np
import pytest

import dynome as dn

P_TRUE = np.array([[0.97, 0.03, 0.00],
                   [0.02, 0.96, 0.02],
                   [0.00, 0.05, 0.95]])
CENTERS = np.deg2rad([-60.0, 60.0, 180.0])
DT = 2.0                                        # ps per frame


def truth():
    vals, vecs = np.linalg.eig(P_TRUE.T)
    order = np.argsort(-vals.real)
    pi = vecs[:, order[0]].real
    pi /= pi.sum()
    timescales = -1.0 / np.log(vals.real[order[1:]]) * DT
    return pi, timescales


def make_topology():
    return dn.Topology(["C1", "C2", "C3", "C4"], ["C"] * 4, [0] * 4, ["LIG"], [1], [0])


def simulate(n_traj=4, n_frames=10000, seed=0, start=None, dt=DT):
    """Four-atom molecule whose one torsion hops between three wells as a Markov chain."""
    rng = np.random.default_rng(seed)
    cum = np.cumsum(P_TRUE, axis=1)
    xyz, states, members, time = [], [], [], []
    for k in range(n_traj):
        s = np.empty(n_frames, dtype=int)
        s[0] = rng.integers(3) if start is None else start
        u = rng.random(n_frames)
        for t in range(1, n_frames):
            s[t] = np.searchsorted(cum[s[t - 1]], u[t])
        phi = CENTERS[s] + rng.normal(0, np.deg2rad(12), n_frames)
        frame = np.zeros((n_frames, 4, 3))
        frame[:, 0] = [-0.05, 0.14, 0.0]
        frame[:, 2] = [0.15, 0.0, 0.0]
        frame[:, 3, 0] = 0.20
        frame[:, 3, 1] = 0.14 * np.cos(phi)
        frame[:, 3, 2] = 0.14 * np.sin(phi)
        frame += rng.normal(0, 0.002, frame.shape)
        # random rigid rotation about z and a shift per frame: features must not care
        a = rng.uniform(0, 2 * np.pi, n_frames)
        rot = np.zeros((n_frames, 3, 3))
        rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = (
            np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1.0)
        frame = np.einsum("fai,fij->faj", frame, rot) + rng.normal(0, 1, (n_frames, 1, 3))
        xyz.append(frame)
        states.append(s)
        members.append(np.full(n_frames, k))
        time.append(np.arange(n_frames) * dt)
    ens = dn.Ensemble(np.concatenate(xyz), make_topology(), time=np.concatenate(time),
                      members=np.concatenate(members), provenance={"source": "toy"})
    return ens, np.concatenate(states)


FEATURES = [("dihedrals", [[0, 1, 2, 3]])]


@pytest.fixture(scope="session")
def toy():
    return simulate()


@pytest.fixture(scope="session")
def model(toy):
    import dynome_kinetics as dk
    return dk.build_msm(toy[0], lag=5, features=FEATURES, n_clusters=30)
