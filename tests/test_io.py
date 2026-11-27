import numpy as np
import pytest

import dynome as dn


def test_pdb_coordinates_match_mdtraj(ens, ref):
    np.testing.assert_allclose(ens.xyz, ref.xyz, atol=1e-6)
    assert ens.unitcell_lengths is None and ref.unitcell_lengths is None


def test_pdb_round_trip(ens, tmp_path):
    path = tmp_path / "out.pdb"
    ens[:3].save(path)
    back = dn.load(path)
    assert back.topology == ens.topology and back.n_frames == 3
    np.testing.assert_allclose(back.xyz, ens.xyz[:3], atol=1e-4)


def test_dynome_pdb_is_readable_by_mdtraj(ens, tmp_path):
    mdtraj = pytest.importorskip("mdtraj")
    path = tmp_path / "out.pdb"
    ens[:2].save(path)
    t = mdtraj.load(str(path))
    assert t.n_atoms == ens.n_atoms and t.n_residues == ens.n_residues
    np.testing.assert_allclose(t.xyz, ens.xyz[:2], atol=1e-4)


def test_pdb_cell_round_trip(ens, tmp_path):
    e = dn.Ensemble(ens.xyz[:1], ens.topology, unitcell_lengths=[3.0, 4.0, 5.0],
                    unitcell_angles=[90.0, 90.0, 120.0])
    path = tmp_path / "cell.pdb"
    e.save(path)
    back = dn.load(path)
    np.testing.assert_allclose(back.unitcell_lengths, [[3, 4, 5]], atol=1e-4)
    np.testing.assert_allclose(back.unitcell_angles, [[90, 90, 120]], atol=1e-3)


def test_missing_element_column_is_inferred(tmp_path):
    path = tmp_path / "noelem.pdb"
    path.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000\n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000\n"
        "ATOM      3 HB1  ALA A   1       2.000   1.000   0.000\n"
        "HETATM    4 CA    CA A   2       5.000   5.000   5.000\n"
        "END\n")
    e = dn.load(path)
    assert list(e.topology.atom_elements) == ["N", "C", "H", "Ca"]
    assert e.n_residues == 2


def test_inconsistent_models_raise(tmp_path):
    path = tmp_path / "bad.pdb"
    atom = "ATOM      1  N   ALA A   1       0.000   0.000   0.000           N\n"
    path.write_text("MODEL 1\n" + atom + "ENDMDL\nMODEL 2\n" + atom + atom + "ENDMDL\n")
    with pytest.raises(ValueError, match="model 2"):
        dn.load(path)


def test_xyz_round_trip(ens, tmp_path):
    path = tmp_path / "out.xyz"
    ens[:2].save(path)
    back = dn.load(path, top=ens)
    assert back.topology == ens.topology
    np.testing.assert_allclose(back.xyz, ens.xyz[:2], atol=1e-6)
    assert dn.load(path).n_atoms == ens.n_atoms          # without a topology


def test_native_archive_keeps_everything(ens, tmp_path):
    e = dn.Ensemble(ens.xyz, ens.topology, weights=np.arange(1, 21),
                    annotations={"plddt": np.linspace(0, 100, ens.n_residues)},
                    provenance={"source": "emulator", "model": "test"},
                    members=np.repeat([0, 1], 10))
    path = tmp_path / "run.dyn.npz"
    e.save(path)
    back = dn.load(path)
    assert back.topology == e.topology and back.time is None
    np.testing.assert_array_equal(back.xyz, e.xyz)
    np.testing.assert_allclose(back.weights, e.weights)
    np.testing.assert_allclose(back.annotations["plddt"], e.annotations["plddt"])
    assert back.provenance == e.provenance
    np.testing.assert_array_equal(back.members, e.members)


def test_other_formats_go_through_mdtraj(ens, ref, pdb_path, tmp_path):
    pytest.importorskip("mdtraj")
    path = tmp_path / "traj.xtc"
    ens.save(path)
    back = dn.load(path, top=ens)
    np.testing.assert_allclose(back.xyz, ens.xyz, atol=2e-3)       # XTC is lossy
    assert back.provenance["reader"] == "mdtraj"
    dcd = tmp_path / "traj.dcd"
    ref.save(str(dcd))
    np.testing.assert_allclose(dn.load(dcd, top=ens).xyz, ref.xyz, atol=1e-5)
    np.testing.assert_allclose(dn.load(dcd, top=pdb_path).xyz, ref.xyz, atol=1e-5)


def test_stride_and_atom_indices(ens, pdb_path):
    ca = ens.topology.select("name CA")
    e = dn.load(pdb_path, stride=5, atom_indices=ca)
    assert e.n_frames == 4 and e.n_atoms == len(ca)
    np.testing.assert_array_equal(e.xyz, ens.xyz[::5][:, ca])


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        dn.load(tmp_path / "nope.pdb")


def test_pdb_bfactors(ens, tmp_path):
    mdtraj = pytest.importorskip("mdtraj")
    values = np.linspace(0, 99, ens.n_atoms)
    ens[:2].save(tmp_path / "b.pdb", bfactors=values)
    back = mdtraj.load(str(tmp_path / "b.pdb"), standard_names=False)
    np.testing.assert_allclose(back.xyz, ens.xyz[:2], atol=1e-4)
    lines = [l for l in open(tmp_path / "b.pdb") if l.startswith("ATOM")]
    np.testing.assert_allclose([float(l[60:66]) for l in lines[:ens.n_atoms]], values, atol=0.005)
    assert lines[0][54:60] == "  1.00" and lines[0][76:78].strip() == "N"
    for bad in (np.zeros(3), np.full(ens.n_atoms, np.nan), np.full(ens.n_atoms, 5000.0)):
        with pytest.raises(ValueError, match="bfactors"):
            ens[:1].save(tmp_path / "bad.pdb", bfactors=bad)
