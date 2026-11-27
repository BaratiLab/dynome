import numpy as np
import pytest

import dynome as dn

torch = pytest.importorskip("torch")


@pytest.fixture
def pairs(ens):
    p = np.random.default_rng(3).choice(ens.n_atoms, size=(300, 2))
    return p[p[:, 0] != p[:, 1]]


def test_default_backend_is_numpy():
    assert dn.get_backend() == "numpy"


def test_use_backend_restores_previous():
    with dn.use_backend("torch", device="cpu"):
        assert dn.get_backend() == "torch" and dn.backend.get_device() == "cpu"
    assert dn.get_backend() == "numpy"


def test_bad_backend_names():
    with pytest.raises(ValueError):
        dn.set_backend("cupy")
    with pytest.raises(ValueError):
        dn.set_backend("numpy", device="cuda")
    assert dn.get_backend() == "numpy"


def test_auto_falls_back_without_gpu():
    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    try:
        assert dn.set_backend("auto") in ("numpy", "torch")
    finally:
        dn.set_backend("numpy")


def test_torch_matches_numpy(ens, pairs):
    ca = ens.topology.select("name CA")
    want = (dn.rmsd(ens, ens, 3), dn.rmsd(ens, ens, 3, atom_indices=ca),
            dn.compute_distances(ens, pairs), dn.shrake_rupley(ens[:2]))
    with dn.use_backend("torch", device="cpu"):
        got = (dn.rmsd(ens, ens, 3), dn.rmsd(ens, ens, 3, atom_indices=ca),
               dn.compute_distances(ens, pairs), dn.shrake_rupley(ens[:2]))
    np.testing.assert_allclose(got[0], want[0], atol=1e-5)
    np.testing.assert_allclose(got[1], want[1], atol=1e-5)
    np.testing.assert_allclose(got[2], want[2], atol=1e-6)
    np.testing.assert_allclose(got[3], want[3], atol=3e-3)
    np.testing.assert_allclose(got[3].sum(1), want[3].sum(1), rtol=5e-4)
