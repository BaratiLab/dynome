"""Generative emulators as sources of dynome ensembles.

    import dynome_emulate as de
    ens = de.emulate_bioemu("NLYIQWLKDGGPSSGRPPPS", n_samples=64)
    ens.time is None                  # independent equilibrium samples, not a trajectory
"""
from .bioemu import EmulateError, emulate_bioemu, read_bioemu_output, write_system

__version__ = "0.1.0"
__all__ = ["EmulateError", "emulate_bioemu", "read_bioemu_output", "write_system"]
