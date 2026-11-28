"""Registers structure predictors with dynome's plugin registry as ensemble sources."""
from .boltz import predict_boltz


def register(registry):
    registry.register_source("predict.boltz", predict_boltz, replace=True)
