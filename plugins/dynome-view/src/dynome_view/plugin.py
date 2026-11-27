"""Registers the viewer and the exporters with dynome's plugin registry as sinks."""
import functools

from .export import export
from .viewer import view


def register(registry):
    registry.register_sink("view", view, replace=True)
    for program in ("pymol", "vmd", "chimerax"):
        registry.register_sink(f"export.{program}",
                               functools.partial(_export_to, program), replace=True)


def _export_to(program, ens, prefix, **options):
    return export(ens, prefix, program, **options)
