import numpy as np
import pytest

import dynome as dn


def test_basic_shape(ens):
    assert ens.n_frames == 20 and ens.xyz.dtype == np.float32
    assert len(ens[::2]) == 10 and ens[3].n_frames == 1 and ens[-1].n_frames == 1


def test_default_weights_are_uniform(ens):
    np.testing.assert_allclose(ens.weights, 1 / 20)
    assert ens.effective_sample_size == pytest.approx(20)


def test_weighted_average_and_slicing(ens):
    w = np.arange(1, 21, dtype=float)
    e = dn.Ensemble(ens.xyz, ens.topology, weights=w)
    rg = dn.compute_rg(e)
    assert e.average(rg) == pytest.approx(np.sum(w * rg) / w.sum())
    np.testing.assert_allclose(e[5:10].weights, w[5:10] / w[5:10].sum())
    assert e.effective_sample_size < 20


def test_bad_weights_rejected(ens):
    with pytest.raises(ValueError):
        dn.Ensemble(ens.xyz, ens.topology, weights=np.zeros(20))
    with pytest.raises(ValueError):
        dn.Ensemble(ens.xyz, ens.topology, weights=np.ones(3))


def test_no_time_axis_works_everywhere(ens):
    e = dn.Ensemble(ens.xyz, ens.topology, provenance={"source": "emulator"})
    assert e.time is None and not e.has_time
    assert e[::2].time is None
    assert e.atom_slice(e.topology.select("name CA")).time is None
    assert e.join(e).time is None and e.join(ens).time is None
    ca = e.topology.select("name CA")
    assert dn.rmsd(e, e, 0, atom_indices=ca).shape == (20,)
    assert dn.compute_rg(e).shape == (20,)
    assert dn.rmsf(e, e, 0).shape == (e.n_atoms,)
    assert "emulator" in repr(e)


def test_join_tracks_members_and_weights(ens):
    a = dn.Ensemble(ens.xyz[:5], ens.topology, weights=np.full(5, 2.0))
    b = dn.Ensemble(ens.xyz[5:8], ens.topology)
    j = a.join(b)
    assert j.n_frames == 8
    assert list(j.members) == [0] * 5 + [1] * 3
    np.testing.assert_allclose(j.weights, np.array([2] * 5 + [1] * 3) / 13)
    with pytest.raises(ValueError):
        a.join(b.atom_slice(np.arange(10)))


def test_annotations_follow_atom_slice(ens):
    e = dn.Ensemble(ens.xyz, ens.topology, annotations={
        "per_atom": np.arange(ens.n_atoms), "per_residue": np.arange(ens.n_residues)})
    idx = e.topology.select("resid 4 to 6 and name CA")
    s = e.atom_slice(idx)
    np.testing.assert_array_equal(s.annotations["per_atom"], idx)
    np.testing.assert_array_equal(s.annotations["per_residue"], [4, 5, 6])


def test_superpose_reduces_to_minimal_rmsd(ens):
    e = ens.copy()
    ca = e.topology.select("name CA")
    expected = dn.rmsd(e, e, 0, atom_indices=ca)
    e.superpose(e, 0, atom_indices=ca)
    d = e.xyz[:, ca] - e.xyz[0, ca]
    np.testing.assert_allclose(np.sqrt((d ** 2).sum(-1).mean(-1)), expected, atol=2e-5)


def test_resample_is_unweighted_and_seeded(ens):
    w = np.zeros(20)
    w[7] = 1.0
    e = dn.Ensemble(ens.xyz, ens.topology, weights=w)
    r = e.resample(4, seed=1)
    assert r.n_frames == 4 and np.allclose(r.xyz, ens.xyz[7])
    np.testing.assert_allclose(r.weights, 0.25)


def test_shape_errors(ens):
    with pytest.raises(ValueError):
        dn.Ensemble(np.zeros((2, 5, 3)), ens.topology)
    with pytest.raises(ValueError):
        dn.Ensemble(ens.xyz, ens.topology, unitcell_lengths=[1, 1, 1])


def test_unitcell_vectors_match_mdtraj(ens, ref):
    import mdtraj
    lengths, angles = [[2.0, 3.0, 4.0]] * 20, [[80.0, 95.0, 110.0]] * 20
    e = dn.Ensemble(ens.xyz, ens.topology, unitcell_lengths=lengths, unitcell_angles=angles)
    t = mdtraj.Trajectory(ref.xyz, ref.topology, unitcell_lengths=lengths, unitcell_angles=angles)
    np.testing.assert_allclose(e.unitcell_vectors, t.unitcell_vectors, atol=1e-5)
