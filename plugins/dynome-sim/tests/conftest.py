import os

import numpy as np
import openmm
import pytest
from openmm import app, unit

import dynome as dn
import dynome_sim as ds

PDB = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tests", "data", "2EQQ.pdb")
FEATURES = [("dihedrals", [[0, 1, 2, 3]])]


def toy_system():
    """A four-carbon chain with one three-well torsion: fast enough to hop wells in a test."""
    top = app.Topology()
    chain = top.addChain("A")
    res = top.addResidue("LIG", chain)
    carbon = app.Element.getBySymbol("C")
    atoms = [top.addAtom(f"C{i + 1}", carbon, res) for i in range(4)]
    system = openmm.System()
    for _ in atoms:
        system.addParticle(12.011)
    bonds, angles, torsion = (openmm.HarmonicBondForce(), openmm.HarmonicAngleForce(),
                              openmm.PeriodicTorsionForce())
    for i in range(3):
        top.addBond(atoms[i], atoms[i + 1])
        bonds.addBond(i, i + 1, 0.153, 2.0e5)
    for i in range(2):
        angles.addAngle(i, i + 1, i + 2, np.deg2rad(111.0), 500.0)
    torsion.addTorsion(0, 1, 2, 3, 3, 0.0, 3.0)
    for force in (bonds, angles, torsion):
        system.addForce(force)
    xyz = np.array([[[-0.055, 0.143, 0.0], [0.0, 0.0, 0.0], [0.153, 0.0, 0.0],
                     [0.208, -0.143, 0.0]]])
    sim_system = ds.SimSystem.from_openmm(top, system, {"forcefield": "toy torsion"})
    return sim_system, dn.Ensemble(xyz, sim_system.topology)


@pytest.fixture(scope="session")
def toy():
    return toy_system()


@pytest.fixture(scope="session")
def peptide():
    return dn.load(PDB)


TOY_RUN = dict(temperature=400.0, timestep_fs=1.0, platform="Reference")
