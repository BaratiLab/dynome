import pytest

import dynome as dn
from dynome import plugins


def test_register_and_get(ens):
    plugins.register_source("fixture", lambda: ens, replace=True)
    plugins.register_analysis("rg", dn.compute_rg, replace=True)
    assert "fixture" in plugins.available("source")
    made = plugins.get("source", "fixture")()
    assert plugins.get("analysis", "rg")(made).shape == (20,)


def test_duplicates_and_unknown_names():
    plugins.register_sink("null", lambda e: None, replace=True)
    with pytest.raises(ValueError):
        plugins.register_sink("null", lambda e: None)
    with pytest.raises(KeyError, match="available"):
        plugins.get("sink", "missing")
    with pytest.raises(TypeError):
        plugins.register_source("bad", 3)
    with pytest.raises(ValueError):
        plugins.available("nonsense")
