import os

import numpy as np
import pytest

import dynome as dn
import dynome_accel as da
from dynome.kernels.rmsd import _min_rmsd

PDB = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tests", "data", "2EQQ.pdb")


def cloud(n_frames=400, n_atoms=137, offset=5.0, seed=0):
    rng = np.random.default_rng(seed)
    ref = rng.normal(0, 1, (n_atoms, 3)) + offset
    x = ref[None] + rng.normal(0, 0.3, (n_frames, n_atoms, 3)) + rng.normal(0, 4, (n_frames, 1, 3))
    return x.astype(np.float32), ref


@pytest.mark.parametrize("n_atoms", [1, 2, 3, 7, 8, 9, 137, 1000])
def test_matches_the_double_precision_kernel(n_atoms):
    x, ref = cloud(n_atoms=n_atoms)
    np.testing.assert_allclose(da.rmsd_many(x, ref), _min_rmsd(x, ref), atol=2e-5)


def test_far_from_the_origin_and_rotated():
    x, ref = cloud(offset=250.0)
    np.testing.assert_allclose(da.rmsd_many(x, ref), _min_rmsd(x, ref), atol=1e-4)
    a = 1.1
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    turned = (ref @ rot.T + 3.0)[None].astype(np.float32)
    assert da.rmsd_many(turned, ref)[0] < 2e-5         # float32 input limits this far from 0


def test_near_identical_frames_are_exact():
    """Single precision cancels here; the kernel must fall back to double precision."""
    _, ref = cloud(offset=0.0)
    x = np.repeat(ref[None], 4, 0).astype(np.float32)
    x[1] += 1e-4
    x[2] += np.random.default_rng(1).normal(0, 1e-3, ref.shape).astype(np.float32)
    x[3] += np.random.default_rng(2).normal(0, 1e-5, ref.shape).astype(np.float32)
    got, want = da.rmsd_many(x, ref.astype(np.float32).astype(np.float64)), _min_rmsd(x, ref.astype(np.float32).astype(np.float64))
    np.testing.assert_allclose(got, want, atol=2e-7)
    assert got[0] < 1e-7 and got[1] < 1e-6


def test_mirror_images_are_not_superposed():
    x, ref = cloud(n_frames=3, n_atoms=40, offset=0.0)
    mirrored = (ref * [1, 1, -1])[None].astype(np.float32)
    np.testing.assert_allclose(da.rmsd_many(mirrored, ref), _min_rmsd(mirrored, ref), atol=2e-5)
    assert da.rmsd_many(mirrored, ref)[0] > 0.1


def test_thread_counts_agree_and_inputs_are_checked():
    x, ref = cloud()
    np.testing.assert_array_equal(da.rmsd_many(x, ref, 1), da.rmsd_many(x, ref, 2))
    assert da.rmsd_many(x[:0], ref).shape == (0,)
    np.testing.assert_allclose(da.rmsd_many(x.astype(np.float64)[::2], ref), da.rmsd_many(x, ref)[::2])
    for bad_x, bad_ref in ((x, ref[:-1]), (x[0], ref), (x[:, :, :2], ref[:, :2])):
        with pytest.raises(ValueError):
            da.rmsd_many(bad_x, bad_ref)


def test_dynome_uses_it_and_can_switch_it_off():
    ens = dn.load(PDB)
    ca = ens.topology.select("name CA")
    assert dn.use_compiled(True) is True
    fast = dn.rmsd(ens, ens, 3, atom_indices=ca)
    assert dn.use_compiled(False) is False
    slow = dn.rmsd(ens, ens, 3, atom_indices=ca)
    dn.use_compiled(True)
    np.testing.assert_allclose(fast, slow, atol=2e-6)
    assert fast[3] < 1e-6 and fast.dtype == np.float32


def test_default_threads_respects_limits(monkeypatch):
    assert 1 <= da.default_threads() <= (os.cpu_count() or 1)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert da.default_threads() == 1
    x, ref = cloud(n_frames=50)
    np.testing.assert_array_equal(da.rmsd_many(x, ref), da.rmsd_many(x, ref, 2))
