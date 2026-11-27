"""Registers the kinetics analyses with dynome's plugin registry."""
from .features import featurize
from .model import build_msm


def register(registry):
    registry.register_analysis("kinetics.featurize", featurize, replace=True)
    registry.register_analysis("kinetics.build_msm", build_msm, replace=True)
