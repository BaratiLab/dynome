"""Dynome: analysis and simulation of molecular ensembles.

    import dynome as dn
    ens = dn.load("protein.pdb")
    ca = ens.topology.select("name CA")
    dn.rmsd(ens, ens, frame=0, atom_indices=ca)

Existing MDTraj scripts run with ``import dynome.compat as md``.
"""
from . import backend, plugins
from .backend import get_backend, set_backend, use_backend
from .core.elements import Element
from .core.ensemble import Ensemble
from .core.selection import SelectionError
from .core.topology import Topology
from .io import load, save
from .store import StoredEnsemble, convert_to_store, create_store, open_store
from .kernels import *  # noqa: F401,F403
from .kernels import __all__ as _kernel_names

__version__ = "0.4.0"
__all__ = ["Element", "Ensemble", "SelectionError", "Topology", "load", "save", "plugins",
           "backend", "get_backend", "set_backend", "use_backend",
           "StoredEnsemble", "convert_to_store", "create_store", "open_store",
           "__version__", *_kernel_names]
