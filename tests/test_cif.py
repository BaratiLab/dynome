import os

import numpy as np
import pytest

import dynome as dn

PDB = os.path.join(os.path.dirname(__file__), "data", "2EQQ.pdb")

SMALL = """data_test
_cell.length_a 30.0
_cell.length_b 40.0
_cell.length_c 50.0
_cell.angle_alpha 90
_cell.angle_beta 90
_cell.angle_gamma 90
#
loop_
_entity.id
_entity.pdbx_description
1 'a protein'
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . GLY A 1 1.0 2.0 3.0 1
ATOM 2 C CA A GLY A 1 2.0 2.0 3.0 1
ATOM 3 C CA B GLY A 1 2.5 2.0 3.0 1
ATOM 4 N N . ALA A 2 4.0 2.0 3.0 1
HETATM 5 O "O5'" . A B 1 9.0 9.0 9.0 1
HETATM 6 MG MG . MG C . 5.0 5.0 5.0 1
ATOM 1 N N . GLY A 1 1.1 2.0 3.0 2
ATOM 2 C CA A GLY A 1 2.1 2.0 3.0 2
ATOM 3 C CA B GLY A 1 2.6 2.0 3.0 2
ATOM 4 N N . ALA A 2 4.1 2.0 3.0 2
HETATM 5 O "O5'" . A B 1 9.1 9.0 9.0 2
HETATM 6 MG MG . MG C . 5.1 5.0 5.0 2
#
loop_
_other.thing
x
"""


def test_small_file(tmp_path):
    path = tmp_path / "small.cif"
    path.write_text(SMALL)
    ens = dn.load(path)
    top = ens.topology
    assert (ens.n_frames, ens.n_atoms, top.n_residues, top.n_chains) == (2, 5, 4, 3)
    assert [a.name for a in top.atoms] == ["N", "CA", "N", "O5'", "MG"]
    assert [a.element.symbol for a in top.atoms] == ["N", "C", "N", "O", "Mg"]
    assert list(top.chain_ids) == ["A", "B", "C"] and list(top.residue_seqs) == [1, 2, 1, 1]
    np.testing.assert_allclose(ens.xyz[0, 1], [0.2, 0.2, 0.3])        # altloc A kept, in nm
    np.testing.assert_allclose(ens.xyz[1, 4], [0.51, 0.5, 0.5])
    np.testing.assert_allclose(ens.unitcell_lengths[0], [3.0, 4.0, 5.0])
    assert ens.provenance["format"] == "mmcif"


def test_matches_the_pdb_reader_through_mdtraj(tmp_path):
    md = pytest.importorskip("mdtraj")
    path = str(tmp_path / "pep.cif")
    try:
        md.load(PDB).save(path)
    except Exception:
        pytest.skip("this MDTraj cannot write mmCIF")
    ref, got = dn.load(PDB), dn.load(path)
    assert got.n_frames == ref.n_frames and got.n_atoms == ref.n_atoms
    np.testing.assert_allclose(got.xyz, ref.xyz, atol=2e-4)
    assert [r.name for r in got.topology.residues] == [r.name for r in ref.topology.residues]
    # MDTraj renames some hydrogens on writing, so compare elements and the backbone names
    assert [a.element.symbol for a in got.topology.atoms] == [a.element.symbol for a in ref.topology.atoms]
    np.testing.assert_array_equal(got.topology.select('name CA'), ref.topology.select('name CA'))


def test_errors(tmp_path):
    empty = tmp_path / "empty.cif"
    empty.write_text("data_x\n_cell.length_a 1\n")
    with pytest.raises(ValueError, match="no atom records"):
        dn.load(empty)
    ragged = tmp_path / "ragged.cif"
    ragged.write_text(SMALL.replace("ATOM 4 N N . ALA A 2 4.1 2.0 3.0 2\n", ""))
    with pytest.raises(ValueError, match="model 2"):
        dn.load(ragged)
