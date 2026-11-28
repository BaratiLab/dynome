"""Molecular dynamics for dynome ensembles, run with OpenMM.

    import dynome as dn
    import dynome_sim as ds

    system, start = ds.prepare(dn.load("protein.pdb"), solvent="implicit")
    traj = ds.run(system, start, n_steps=500_000, report_interval=5_000,
                  minimize=True, store="run.dynome")
"""
from .adaptive import adaptive_sampling
from .run import available_platforms, run, run_many
from .system import SimSystem, SimulationError, prepare, topology_from_openmm

__version__ = "0.1.0"
__all__ = ["SimSystem", "SimulationError", "adaptive_sampling", "available_platforms", "prepare", "run", "run_many",
           "topology_from_openmm"]
