import numpy as np
import pytest

import dynome as dn

QUERIES = [
    "all", "protein", "backbone", "sidechain", "water", "name CA", "name CA or name CB",
    "resname ALA", "resid 0 to 9", "resSeq 3", "resSeq >= 10 and resSeq < 20", "element H",
    "not element H", "protein and not backbone", "(name N or name C) and resid 2",
    "index < 50", "name =~ 'H.*'", "symbol == C", "chainid 0", "mass > 13",
    "resname GLY and name CA", "resid 1 3 5",
]


@pytest.mark.parametrize("query", QUERIES)
def test_selection_matches_mdtraj(ens, ref, query):
    ours = ens.topology.select(query)            # Dynome must always parse it
    try:
        theirs = ref.topology.select(query)
    except ValueError:                           # some MDTraj/pyparsing pairings reject valid queries
        pytest.skip("this MDTraj installation cannot parse the query")
    np.testing.assert_array_equal(ours, theirs)


def test_counts_match_mdtraj(ens, ref):
    top = ens.topology
    assert (top.n_atoms, top.n_residues, top.n_chains) == (
        ref.n_atoms, ref.n_residues, ref.n_chains)
    assert [a.name for a in top.atoms] == [a.name for a in ref.topology.atoms]
    assert [a.element.symbol for a in top.atoms] == [a.element.symbol for a in ref.topology.atoms]
    assert [(r.name, r.resSeq) for r in top.residues] == [
        (r.name, r.resSeq) for r in ref.topology.residues]


def test_masses_match_mdtraj(ens, ref):
    expected = np.array([a.element.mass for a in ref.topology.atoms])
    np.testing.assert_allclose(ens.topology.masses, expected, rtol=1e-5)


def test_empty_selection_returns_empty_array(ens):
    out = ens.topology.select("resname XYZ")
    assert out.dtype == np.int64 and out.shape == (0,)


@pytest.mark.parametrize("bad", ["", "name", "bogus CA", "(name CA", "resid abc", "name CA )"])
def test_bad_selection_raises_selection_error(ens, bad):
    with pytest.raises(dn.SelectionError):
        ens.topology.select(bad)


def test_in_list_and_double_quotes(ens):
    a = ens.topology.select("name in [CA, CB]")
    b = ens.topology.select('name "CA" or name "CB"')
    np.testing.assert_array_equal(a, b)
    assert len(a) > 0


def test_views(ens):
    top = ens.topology
    res = top.residue(2)
    assert res.atom("CA").residue == res
    assert res.chain.index == 0
    assert sum(r.n_atoms for r in top.residues) == top.n_atoms
    assert top.atom(-1).index == top.n_atoms - 1


def test_subset_renumbers_residues(ens):
    idx = ens.topology.select("resid 5 to 7")
    sub = ens.topology.subset(idx)
    assert sub.n_residues == 3 and sub.n_atoms == len(idx)
    assert list(sub.atom_residue[[0, -1]]) == [0, 2]
    with pytest.raises(ValueError):
        ens.topology.subset([3, 1])


def test_select_pairs_matches_mdtraj(ens, ref):
    a = ens.topology.select_pairs("name CA", "name CB")
    b = ref.topology.select_pairs("name CA", "name CB")
    np.testing.assert_array_equal(a, np.unique(np.sort(b, axis=1), axis=0))


def test_mdtraj_round_trip(ens):
    back = dn.Topology.from_mdtraj(ens.topology.to_mdtraj())
    assert back == ens.topology
