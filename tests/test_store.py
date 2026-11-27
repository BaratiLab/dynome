import json
import os

import numpy as np
import pytest

import dynome as dn
import dynome.compat as dmd


@pytest.fixture
def store(ens, tmp_path):
    path = tmp_path / "run.dynome"
    dn.save(ens, path, chunk_frames=6)          # 20 frames -> chunks of 6, 6, 6, 2
    return dn.open_store(path)


def test_round_trip_and_layout(ens, store):
    assert (store.n_frames, store.n_atoms, store.n_chunks, store.chunk_frames) == (20, 423, 4, 6)
    assert sorted(os.listdir(os.path.join(store.path, "xyz"))) == [f"{i:06d}.npy" for i in range(4)]
    back = store.load()
    np.testing.assert_array_equal(back.xyz, ens.xyz)
    np.testing.assert_array_equal(back.time, ens.time)
    assert back.topology == ens.topology and back.provenance == ens.provenance
    np.testing.assert_array_equal(dn.load(store.path).xyz, ens.xyz)


@pytest.mark.parametrize("key", [slice(None), slice(3, 15), slice(None, None, 3), slice(18, 2, -4),
                                 [0, 19, 7, 7, 5], np.array([-1, -20]), 13, -1])
def test_indexing_matches_memory(ens, store, key):
    np.testing.assert_array_equal(store[key].xyz, ens[key].xyz)
    np.testing.assert_array_equal(store[key].time, ens[key].time)


def test_lazy_xyz(ens, store):
    assert store.xyz.shape == (20, 423, 3) and len(store.xyz) == 20
    np.testing.assert_array_equal(store.xyz[7], ens.xyz[7])
    np.testing.assert_array_equal(store.xyz[4:9, :10], ens.xyz[4:9, :10])
    np.testing.assert_array_equal(np.asarray(store.xyz), ens.xyz)
    with pytest.raises(IndexError):
        store[25]
    with pytest.raises(IndexError):
        store[[0, 40]]


def test_iter_chunks(ens, store):
    sizes = [c.n_frames for c in store.iter_chunks()]
    assert sizes == [6, 6, 6, 2]
    assert [c.n_frames for c in store.iter_chunks(chunk_frames=8)] == [8, 8, 4]
    ca = ens.topology.select("name CA")
    got = np.concatenate([c.xyz for c in store.iter_chunks(5, atom_indices=ca, stride=3)])
    np.testing.assert_array_equal(got, ens.xyz[::3][:, ca])


def test_every_kernel_streams(ens, store):
    ca = ens.topology.select("name CA")
    pairs = ens.topology.select_pairs("name CA", "name CA")[:40]
    quads = np.arange(40).reshape(10, 4)
    checks = [
        lambda e: dn.rmsd(e, ens, 0),
        lambda e: dn.rmsd(e, e, 4, atom_indices=ca),          # reference frame read from disk
        lambda e: dn.compute_distances(e, pairs),
        lambda e: dn.compute_displacements(e, pairs),
        lambda e: dn.compute_angles(e, quads[:, :3]),
        lambda e: dn.compute_dihedrals(e, quads),
        lambda e: dn.compute_rg(e),
        lambda e: dn.compute_center_of_mass(e),
        lambda e: dn.compute_center_of_geometry(e),
        lambda e: dn.rmsf(e),
        lambda e: dn.rmsf(e, ens, 0, atom_indices=ca),
    ]
    for fn in checks:
        np.testing.assert_allclose(fn(store), fn(ens), atol=1e-6)
    for name in ("compute_phi", "compute_psi", "compute_omega"):
        (i1, v1), (i2, v2) = getattr(dn, name)(store), getattr(dn, name)(ens)
        np.testing.assert_array_equal(i1, i2)
        np.testing.assert_allclose(v1, v2, atol=1e-6)
    (d1, p1), (d2, p2) = dn.compute_contacts(store, scheme="ca"), dn.compute_contacts(ens, scheme="ca")
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose(d1, d2, atol=1e-6)
    n1, n2 = dn.compute_neighbors(store, 0.4, ca[:3]), dn.compute_neighbors(ens, 0.4, ca[:3])
    assert len(n1) == 20 and all(np.array_equal(a, b) for a, b in zip(n1, n2))


def test_sasa_streams(ens, tmp_path):
    dn.save(ens[:3], tmp_path / "s.dynome", chunk_frames=2)
    np.testing.assert_array_equal(dn.shrake_rupley(dn.open_store(tmp_path / "s.dynome")),
                                  dn.shrake_rupley(ens[:3]))


def test_map_and_average(ens, store):
    rg = store.map(dn.compute_rg)
    np.testing.assert_allclose(rg, dn.compute_rg(ens))
    assert store.average(rg) == pytest.approx(ens.average(rg))


def test_incremental_append(ens, tmp_path):
    path = tmp_path / "sim.dynome"
    store = dn.create_store(path, ens.topology, chunk_frames=7, provenance={"source": "md"})
    assert store.n_frames == 0 and store.n_chunks == 0
    for s in range(0, 20, 3):                       # blocks that straddle chunk borders
        store.append(ens.xyz[s:s + 3], time=ens.time[s:s + 3])
    assert store.n_frames == 20 and store.n_chunks == 3
    fresh = dn.open_store(path)
    np.testing.assert_array_equal(fresh.load().xyz, ens.xyz)
    np.testing.assert_array_equal(fresh.time, ens.time)
    assert set(fresh.members) == {0} and fresh.provenance == {"source": "md"}
    assert not [f for f in os.listdir(path) if f.endswith(".tmp")]


def test_append_rules(ens, tmp_path):
    store = dn.create_store(tmp_path / "a.dynome", ens.topology, chunk_frames=4)
    store.append(ens.xyz[:5], time=ens.time[:5])
    with pytest.raises(ValueError, match="has time"):
        store.append(ens.xyz[5:6])
    with pytest.raises(ValueError, match="has no weights"):
        store.append(ens.xyz[5:6], time=[5.0], weights=[2.0])
    with pytest.raises(ValueError, match="shape"):
        store.append(ens.xyz[:2, :10], time=[0, 1])
    with pytest.raises(ValueError, match="NaN"):
        store.append(np.full((1, 423, 3), np.nan), time=[9.0])
    with pytest.raises(ValueError, match="topology"):
        store.append(ens.atom_slice(np.arange(10)))
    assert dn.open_store(store.path).n_frames == 5          # failed appends changed nothing
    with pytest.raises(PermissionError):
        dn.open_store(store.path).append(ens.xyz[:1], time=[0.0])
    assert store.append(ens.xyz[:0], time=[]).n_frames == 5


def test_weights_cell_members_annotations(ens, tmp_path):
    e = dn.Ensemble(ens.xyz, ens.topology, weights=np.arange(1, 21),
                    unitcell_lengths=[3, 4, 5], unitcell_angles=[90, 90, 90],
                    annotations={"plddt": np.arange(28.0)}, members=np.repeat([0, 1], 10),
                    provenance={"source": "emulator"})
    dn.save(e, tmp_path / "w.dynome", chunk_frames=8)
    s = dn.open_store(tmp_path / "w.dynome")
    assert s.time is None and not s.has_time
    np.testing.assert_allclose(s.weights, e.weights)
    assert s.effective_sample_size == pytest.approx(e.effective_sample_size)
    np.testing.assert_array_equal(s.members, e.members)
    np.testing.assert_allclose(s.unitcell_vectors, e.unitcell_vectors)
    np.testing.assert_array_equal(s.annotations["plddt"], np.arange(28.0))
    np.testing.assert_allclose(s[5:9].weights, e[5:9].weights)
    np.testing.assert_allclose(dn.rmsf(s), dn.rmsf(e), atol=1e-6)        # weighted, two passes
    pairs = np.array([[0, 400], [10, 300]])
    np.testing.assert_allclose(dn.compute_distances(s, pairs), dn.compute_distances(e, pairs))
    s2 = dn.open_store(tmp_path / "w.dynome", mode="a")
    s2.append(ens.xyz[:2], unitcell_lengths=[3, 4, 5], unitcell_angles=[90, 90, 90])
    assert list(s2._weights[-2:]) == [1.0, 1.0] and list(s2.members[-2:]) == [1, 1]


def test_overwrite_protection(ens, tmp_path):
    path = tmp_path / "x.dynome"
    dn.save(ens[:2], path)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        dn.create_store(path, ens.topology)
    dn.save(ens[:5], path)                                   # save replaces a store, like a file
    assert dn.open_store(path).n_frames == 5
    other = tmp_path / "notastore.dynome"
    other.mkdir()
    (other / "precious.txt").write_text("keep me")
    with pytest.raises(FileExistsError, match="not a dynome store"):
        dn.save(ens[:2], other)
    assert (other / "precious.txt").read_text() == "keep me"
    with pytest.raises(ValueError, match="not a dynome store"):
        dn.open_store(other)
    with pytest.raises(ValueError, match="not a dynome store"):
        dn.load(other)


def test_interrupted_append_keeps_old_length(ens, tmp_path):
    path = tmp_path / "c.dynome"
    dn.save(ens[:6], path, chunk_frames=4)
    # Simulate a crash after chunk data was written but before meta.json was replaced.
    meta_path = path / "meta.json"
    before = meta_path.read_text()
    s = dn.open_store(path, mode="a")
    s.append(ens.xyz[6:12], time=ens.time[6:12])
    meta_path.write_text(before)
    reopened = dn.open_store(path)
    assert reopened.n_frames == 6
    np.testing.assert_array_equal(reopened.load().xyz, ens.xyz[:6])
    np.testing.assert_array_equal(reopened.time, ens.time[:6])


def test_newer_format_version_is_refused(ens, tmp_path):
    path = tmp_path / "v.dynome"
    dn.save(ens[:1], path)
    meta = json.loads((path / "meta.json").read_text())
    meta["version"] = 99
    (path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Upgrade dynome"):
        dn.open_store(path)


def test_store_to_store_and_other_formats(ens, store, tmp_path):
    dn.save(store, tmp_path / "copy.dynome", chunk_frames=9)
    np.testing.assert_array_equal(dn.open_store(tmp_path / "copy.dynome").load().xyz, ens.xyz)
    dn.save(store, tmp_path / "out.pdb")
    np.testing.assert_allclose(dn.load(tmp_path / "out.pdb").xyz, ens.xyz, atol=1e-4)


def test_convert_streams_through_mdtraj(ens, tmp_path):
    pytest.importorskip("mdtraj")
    ens.save(tmp_path / "traj.dcd")
    s = dn.convert_to_store(tmp_path / "traj.dcd", tmp_path / "from_dcd.dynome", top=ens,
                            chunk_frames=7)
    assert s.n_frames == 20 and s.n_chunks == 3
    np.testing.assert_allclose(s.load().xyz, ens.xyz, atol=1e-5)
    with pytest.raises(FileExistsError):
        dn.convert_to_store(tmp_path / "traj.dcd", tmp_path / "from_dcd.dynome", top=ens)


def test_empty_store_through_kernels(ens, tmp_path):
    s = dn.create_store(tmp_path / "e.dynome", ens.topology)
    assert dn.compute_rg(s).shape == (0,) and s.map(dn.compute_rg).shape == (0,)
    assert dn.compute_distances(s, [[0, 1]]).shape == (0, 1)
    assert s.load().n_frames == 0 and list(s.iter_chunks()) == []


def test_superpose_explains_itself(store):
    with pytest.raises(NotImplementedError, match="load"):
        store.superpose()


def test_compat_iterload(ens, store, tmp_path, pdb_path):
    pieces = list(dmd.iterload(store.path, chunk=8))
    assert [p.n_frames for p in pieces] == [8, 8, 4] and isinstance(pieces[0], dmd.Trajectory)
    assert [p.n_frames for p in dmd.iterload(pdb_path, chunk=15)] == [15, 5]
    pytest.importorskip("mdtraj")
    ens.save(tmp_path / "t.dcd")
    got = np.concatenate([p.xyz for p in dmd.iterload(tmp_path / "t.dcd", chunk=6, top=pdb_path)])
    np.testing.assert_allclose(got, ens.xyz, atol=1e-5)


def test_larger_than_one_chunk_memory_use(tmp_path):
    # 4,000 frames x 2,000 atoms = 96 MB on disk, analysed one 2.4 MB chunk at a time. Loading
    # it whole would need 96 MB plus working copies; streaming must stay far below that.
    import tracemalloc
    top = dn.Topology(["C"] * 2000, ["C"] * 2000, np.arange(2000) // 10, ["MOL"] * 200,
                      np.arange(200), [0] * 200)
    rng = np.random.default_rng(0)
    s = dn.create_store(tmp_path / "big.dynome", top, chunk_frames=100)
    expected = []
    for _ in range(16):
        block = rng.normal(size=(250, 2000, 3)).astype(np.float32)
        expected.append(np.sqrt(((block - block.mean(1, keepdims=True)) ** 2).sum(-1).mean(-1)))
        s.append(block)
    del block
    lazy = dn.open_store(tmp_path / "big.dynome")
    tracemalloc.start()
    rg = dn.compute_rg(lazy)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_allclose(rg, np.concatenate(expected), rtol=1e-4)
    assert lazy.nbytes_on_disk > 90e6
    assert peak < 25e6, f"peak {peak / 1e6:.0f} MB"
