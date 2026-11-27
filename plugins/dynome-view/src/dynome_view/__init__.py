"""See dynome ensembles.

    import dynome as dn
    import dynome_view as dv

    ens = dn.load("traj.dynome")
    dv.view(ens, values=dn.rmsd(ens, ens, 0), value_label="RMSD (nm)")   # shows in a notebook
    dv.view(ens, color=dn.rmsf(ens, ens, 0)).save("flexibility.html")    # or a standalone page
    dv.export(ens, "for_pymol", "pymol")
"""
from .export import export
from .plots import (plot_contact_map, plot_free_energy, plot_implied_timescales,
                    plot_ramachandran, plot_timeseries)
from .viewer import View, ViewError, view

__version__ = "0.1.0"
__all__ = ["View", "ViewError", "export", "plot_contact_map", "plot_free_energy",
           "plot_implied_timescales", "plot_ramachandran", "plot_timeseries", "view"]
