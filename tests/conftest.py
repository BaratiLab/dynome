import os
import pytest

import dynome as dn

DATA = os.path.join(os.path.dirname(__file__), "data")
PDB = os.path.join(DATA, "2EQQ.pdb")


@pytest.fixture(scope="session")
def pdb_path():
    return PDB


@pytest.fixture(scope="session")
def ens():
    return dn.load(PDB)


@pytest.fixture(scope="session")
def _ref_once():
    mdtraj = pytest.importorskip("mdtraj")
    # standard_names=False: like dynome, keep atom names exactly as written in the file.
    return mdtraj.load(PDB, standard_names=False)


@pytest.fixture
def ref(_ref_once):
    """A fresh MDTraj copy per test: several MDTraj functions modify coordinates in place."""
    import mdtraj
    return mdtraj.Trajectory(_ref_once.xyz.copy(), _ref_once.topology, time=_ref_once.time.copy())
