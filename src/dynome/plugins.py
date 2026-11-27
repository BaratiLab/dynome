"""The plugin contract (version 1).

A plugin provides any of three kinds of things:

* a **source** makes ensembles (a structure predictor, an emulator, a simulation runner):
  ``fn(**options) -> Ensemble``
* an **analysis** turns an ensemble into arrays or a model: ``fn(ensemble, **options) -> object``
* a **sink** consumes an ensemble (a viewer, an exporter): ``fn(ensemble, **options) -> object``

Third-party packages register through the ``dynome.plugins`` entry-point group. The entry point
names a function that receives this module and calls ``register_*``::

    # pyproject.toml of the plugin package
    [project.entry-points."dynome.plugins"]
    my_plugin = "my_package.dynome_plugin:register"

    # my_package/dynome_plugin.py
    def register(registry):
        registry.register_source("my-model", sample_my_model)
"""
from __future__ import annotations

from importlib import metadata
from typing import Callable

CONTRACT_VERSION = 1
KINDS = ("source", "analysis", "sink")
ENTRY_POINT_GROUP = "dynome.plugins"

_registry: dict[str, dict[str, Callable]] = {k: {} for k in KINDS}
_load_errors: dict[str, str] = {}
_discovered = False


def _register(kind: str, name: str, fn: Callable, replace: bool = False) -> Callable:
    if not callable(fn):
        raise TypeError(f"{kind} {name!r} must be callable")
    if name in _registry[kind] and not replace:
        raise ValueError(f"a {kind} named {name!r} is already registered")
    _registry[kind][name] = fn
    return fn


def register_source(name: str, fn: Callable, replace: bool = False) -> Callable:
    return _register("source", name, fn, replace)


def register_analysis(name: str, fn: Callable, replace: bool = False) -> Callable:
    return _register("analysis", name, fn, replace)


def register_sink(name: str, fn: Callable, replace: bool = False) -> Callable:
    return _register("sink", name, fn, replace)


def discover(force: bool = False) -> dict[str, str]:
    """Load every installed plugin once. Returns {plugin name: error} for any that failed."""
    global _discovered
    if _discovered and not force:
        return dict(_load_errors)
    _discovered = True
    import sys
    this = sys.modules[__name__]
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            ep.load()(this)
        except Exception as exc:        # a broken plugin must not break dynome
            _load_errors[ep.name] = f"{type(exc).__name__}: {exc}"
    return dict(_load_errors)


def available(kind: str | None = None) -> dict:
    """Names of registered plugins, by kind."""
    discover()
    if kind is None:
        return {k: sorted(v) for k, v in _registry.items()}
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    return sorted(_registry[kind])


def get(kind: str, name: str) -> Callable:
    discover()
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    try:
        return _registry[kind][name]
    except KeyError:
        known = ", ".join(sorted(_registry[kind])) or "none installed"
        raise KeyError(f"no {kind} named {name!r} (available: {known})") from None
