"""Registers emulators with dynome's plugin registry as ensemble sources."""
from .bioemu import emulate_bioemu


def register(registry):
    registry.register_source("emulate.bioemu", emulate_bioemu, replace=True)
