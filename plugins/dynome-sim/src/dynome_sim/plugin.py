"""Registers the simulation runners with dynome's plugin registry as ensemble sources."""
from .adaptive import adaptive_sampling
from .run import run, run_many


def register(registry):
    registry.register_source("sim.run", run, replace=True)
    registry.register_source("sim.run_many", run_many, replace=True)
    registry.register_source("sim.adaptive_sampling", adaptive_sampling, replace=True)
