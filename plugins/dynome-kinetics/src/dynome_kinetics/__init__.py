"""Kinetics for dynome ensembles.

    import dynome as dn
    import dynome_kinetics as dk

    ens = dn.open_store("sim.dynome")
    model = dk.build_msm(ens, lag=50)
    print(model.summary())
    model.implied_timescales([10, 25, 50, 100])
    model.ck_test(n_sets=3)["max_error"]
"""
from .features import FeatureSet, KineticsError, featurize, time_step, trajectory_runs
from .model import KineticModel, build_msm, fit_clusters, fit_msm, fit_tica

__version__ = "0.1.0"
__all__ = ["FeatureSet", "KineticModel", "KineticsError", "build_msm", "featurize",
           "fit_clusters", "fit_msm", "fit_tica", "time_step", "trajectory_runs"]
