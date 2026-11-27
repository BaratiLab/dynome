import numpy as np
import pytest

import dynome as dn

mdtraj = pytest.importorskip("mdtraj")


@pytest.fixture(scope="module")
def pairs(ens):
    rng = np.random.default_rng(0)
    return rng.choice(ens.n_atoms, size=(200, 2), replace=True)


def test_distances(ens, ref, pairs):
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    np.testing.assert_allclose(dn.compute_distances(ens, pairs),
                               mdtraj.compute_distances(ref, pairs), atol=1e-5)


def test_displacements(ens, ref, pairs):
    np.testing.assert_allclose(dn.compute_displacements(ens, pairs),
                               mdtraj.compute_displacements(ref, pairs), atol=1e-5)


def test_angles_and_dihedrals(ens, ref):
    rng = np.random.default_rng(1)
    trip = np.array([rng.choice(ens.n_atoms, 3, replace=False) for _ in range(100)])
    quad = np.array([rng.choice(ens.n_atoms, 4, replace=False) for _ in range(100)])
    np.testing.assert_allclose(dn.compute_angles(ens, trip),
                               mdtraj.compute_angles(ref, trip), atol=2e-4)
    a, b = dn.compute_dihedrals(ens, quad), mdtraj.compute_dihedrals(ref, quad)
    assert np.abs(np.angle(np.exp(1j * (a - b)))).max() < 2e-4


@pytest.mark.parametrize("name", ["compute_phi", "compute_psi", "compute_omega"])
def test_backbone_torsions(ens, ref, name):
    idx, val = getattr(dn, name)(ens)
    ridx, rval = getattr(mdtraj, name)(ref)
    np.testing.assert_array_equal(idx, ridx)
    assert np.abs(np.angle(np.exp(1j * (val - rval)))).max() < 2e-4


def test_rmsd(ens, ref):
    ca = ens.topology.select("name CA")
    for frame in (0, 7):
        np.testing.assert_allclose(dn.rmsd(ens, ens, frame), mdtraj.rmsd(ref, ref, frame), atol=2e-5)
        np.testing.assert_allclose(dn.rmsd(ens, ens, frame, atom_indices=ca),
                                   mdtraj.rmsd(ref, ref, frame, atom_indices=ca), atol=2e-5)


def test_rmsd_is_zero_to_self_and_rotation_invariant(ens):
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    moved = dn.Ensemble(ens.xyz @ rot + 3.0, ens.topology)
    assert dn.rmsd(ens, ens, 0)[0] < 1e-4
    np.testing.assert_allclose(np.diag([dn.rmsd(moved[i], ens, i)[0] for i in range(3)]), 0, atol=1e-4)


def test_rmsd_does_not_use_reflections():
    top = dn.Topology(["C"] * 4, ["C"] * 4, [0] * 4, ["MOL"], [1], [0])
    a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    mirror = a * np.array([1, 1, -1.0])
    assert dn.rmsd(dn.Ensemble(mirror, top), dn.Ensemble(a, top))[0] > 0.1


def test_rmsf(ens, ref):
    ca = ens.topology.select("name CA")
    np.testing.assert_allclose(dn.rmsf(ens, ens, 0), mdtraj.rmsf(ref, ref, 0), atol=5e-5)
    np.testing.assert_allclose(dn.rmsf(ens), mdtraj.rmsf(ref, None), atol=5e-5)


def test_rmsf_on_atom_subset(ens, ref):
    # Known difference: mdtraj.rmsf(..., atom_indices=...) does not agree with MDTraj's own
    # result on the same atoms sliced out first. Dynome matches the sliced result.
    ca = ens.topology.select("name CA")
    sliced = ref.atom_slice(ca)
    np.testing.assert_allclose(dn.rmsf(ens, ens, 0, atom_indices=ca),
                               mdtraj.rmsf(sliced, sliced, 0), atol=5e-5)


def test_rmsf_uses_ensemble_weights(ens):
    w = np.zeros(20)
    w[[2, 3]] = 1.0
    weighted = dn.rmsf(dn.Ensemble(ens.xyz, ens.topology, weights=w))
    np.testing.assert_allclose(weighted, dn.rmsf(ens[[2, 3]]), atol=1e-6)


def test_rg_and_center_of_mass(ens, ref):
    np.testing.assert_allclose(dn.compute_rg(ens), mdtraj.compute_rg(ref), rtol=1e-5)
    np.testing.assert_allclose(dn.compute_center_of_mass(ens),
                               mdtraj.compute_center_of_mass(ref), atol=1e-5)
    np.testing.assert_allclose(dn.compute_center_of_geometry(ens),
                               mdtraj.compute_center_of_geometry(ref), atol=1e-5)


@pytest.mark.parametrize("scheme", ["ca", "closest", "closest-heavy", "sidechain", "sidechain-heavy"])
def test_contacts(ens, ref, scheme):
    d, p = dn.compute_contacts(ens, scheme=scheme)
    rd, rp = mdtraj.compute_contacts(ref, scheme=scheme)
    np.testing.assert_array_equal(p, rp)
    np.testing.assert_allclose(d, rd, atol=1e-5)


def test_contacts_explicit_pairs_and_errors(ens, ref):
    want = [[0, 5], [3, 20]]
    d, p = dn.compute_contacts(ens, want, scheme="ca")
    np.testing.assert_allclose(d, mdtraj.compute_contacts(ref, want, scheme="ca")[0], atol=1e-5)
    with pytest.raises(ValueError):
        dn.compute_contacts(ens, scheme="nope")
    with pytest.raises(ValueError):
        dn.compute_contacts(ens, [[0, 999]])


def test_neighbors(ens, ref):
    query = ens.topology.select("resid 3")
    hay = ens.topology.select("not element H")
    for kwargs in ({}, {"haystack_indices": hay}):
        ours = dn.compute_neighbors(ens, 0.4, query, **kwargs)
        theirs = mdtraj.compute_neighbors(ref, 0.4, query, **kwargs)
        assert len(ours) == len(theirs) == 20
        for a, b in zip(ours, theirs):
            np.testing.assert_array_equal(a, np.sort(b))


def test_sasa(ens, ref):
    # Known difference: MDTraj's value for a frame can change slightly with the frames batched
    # alongside it. Dynome treats frames independently, so compare one frame at a time.
    ours = dn.shrake_rupley(ens[:3])
    theirs = np.concatenate([mdtraj.shrake_rupley(ref[i]) for i in range(3)])
    # One sphere point is 4*pi*r^2/960, about 0.0013 nm^2; float32 vs float64 rounding can flip
    # single points, so agreement is to a couple of points per atom and 0.05% in total.
    np.testing.assert_allclose(ours, theirs, atol=3e-3)
    np.testing.assert_allclose(ours.sum(1), theirs.sum(1), rtol=5e-4)
    np.testing.assert_allclose(dn.shrake_rupley(ens[:1], mode="residue"),
                               mdtraj.shrake_rupley(ref[:1], mode="residue"), atol=5e-3)
    np.testing.assert_array_equal(ours[1], dn.shrake_rupley(ens[1])[0])


def test_sasa_of_isolated_atom_is_full_sphere():
    top = dn.Topology(["C"], ["C"], [0], ["MOL"], [1], [0])
    area = dn.shrake_rupley(dn.Ensemble(np.zeros((1, 1, 3)), top))
    assert area[0, 0] == pytest.approx(4 * np.pi * (0.17 + 0.14) ** 2, rel=1e-6)


# -- periodic boundaries --------------------------------------------------------------------
def _periodic(ens, ref, lengths, angles):
    n = ens.n_frames
    e = dn.Ensemble(ens.xyz, ens.topology, unitcell_lengths=[lengths] * n, unitcell_angles=[angles] * n)
    t = mdtraj.Trajectory(ref.xyz, ref.topology, unitcell_lengths=[lengths] * n,
                          unitcell_angles=[angles] * n)
    return e, t


@pytest.mark.parametrize("lengths,angles", [
    ([1.5, 1.7, 1.9], [90.0, 90.0, 90.0]),
    ([1.6, 1.8, 2.0], [75.0, 100.0, 115.0]),
    ([1.5, 1.5, 1.5], [60.0, 60.0, 90.0]),
])
def test_minimum_image_matches_mdtraj(ens, ref, pairs, lengths, angles):
    e, t = _periodic(ens[:4], ref[:4], lengths, angles)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    np.testing.assert_allclose(dn.compute_distances(e, pairs),
                               mdtraj.compute_distances(t, pairs), atol=2e-5)
    np.testing.assert_allclose(dn.compute_distances(e, pairs, periodic=False),
                               mdtraj.compute_distances(t, pairs, periodic=False), atol=1e-5)


def test_empty_index_arrays(ens):
    assert dn.compute_distances(ens, []).shape == (20, 0)
    assert dn.compute_angles(ens, []).shape == (20, 0)
    assert dn.compute_dihedrals(ens, []).shape == (20, 0)


# -- fast paths ----------------------------------------------------------------------------
def test_rmsd_far_from_origin_keeps_precision(ens, ref):
    shift = np.array([250.0, -180.0, 90.0], dtype=np.float32)
    moved = dn.Ensemble(ens.xyz + shift, ens.topology)
    np.testing.assert_allclose(dn.rmsd(moved, moved, 0), mdtraj.rmsd(ref, ref, 0), atol=2e-4)


def test_rmsd_matches_superposed_deviation(ens):
    from dynome.kernels.rmsd import superpose
    fitted = superpose(ens.xyz, ens.xyz[5]).astype(np.float64)
    direct = np.sqrt(((fitted - ens.xyz[5]) ** 2).sum(-1).mean(-1))
    np.testing.assert_allclose(dn.rmsd(ens, ens, 5), direct, atol=2e-5)


def test_sasa_chunking_does_not_change_result(ens):
    from dynome.kernels.sasa import _exposed_points, sphere_points
    from dynome.core.elements import radius
    x = ens.xyz[0].astype(np.float64)
    radii = np.array([radius(str(e)) for e in ens.topology.atom_elements]) + 0.14
    pts = sphere_points(240)
    whole = _exposed_points(x, radii, pts, budget=10 ** 9)
    for budget in (240, 5_000, 50_000):
        np.testing.assert_array_equal(_exposed_points(x, radii, pts, budget=budget), whole)


def test_atom_chunks_cover_every_pair_once():
    from dynome.kernels.sasa import atom_chunks
    counts = np.array([0, 3, 0, 0, 7, 2, 0, 9, 1, 0])
    for limit in (1, 4, 8, 100):
        chunks = list(atom_chunks(counts, limit))
        assert chunks[0][2] == 0 and chunks[-1][3] == counts.sum()
        assert all(a[3] == b[2] for a, b in zip(chunks, chunks[1:]))
        assert all(lo < hi for lo, hi, _, _ in chunks)


def test_distances_fast_path_chunks(ens):
    pairs = np.array([[i, j] for i in range(0, 60) for j in range(i + 1, 60)])
    big = ens.join([ens] * 3)
    d = dn.compute_distances(big, pairs)
    direct = np.linalg.norm(big.xyz[:, pairs[:, 1]] - big.xyz[:, pairs[:, 0]], axis=2)
    np.testing.assert_allclose(d, direct, atol=1e-6)
    assert d.flags["C_CONTIGUOUS"] and d.dtype == np.float32
