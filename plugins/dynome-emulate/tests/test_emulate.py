import json
import os

import numpy as np
import pytest

import dynome as dn
import dynome_emulate as de

FAKE = os.path.join(os.path.dirname(__file__), "fake_bioemu2.py")
SEQ = "GSAELKAGSA"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("FAKE_BIOEMU_FAIL", "FAKE_BIOEMU_EMPTY", "FAKE_BIOEMU_REJECT"):
        monkeypatch.delenv(var, raising=False)


def test_emulate_returns_an_untimed_ensemble(tmp_path):
    ens = de.emulate_bioemu(SEQ, n_samples=6, seed=4, out_dir=tmp_path, bioemu_command=FAKE)
    assert (ens.n_frames, ens.n_residues, ens.n_atoms, ens.n_chains) == (6, 10, 40, 1)
    assert ens.time is None
    np.testing.assert_allclose(ens.weights, 1 / 6)
    assert [r.name for r in ens.topology.residues][:3] == ["GLY", "SER", "ALA"]
    assert list(ens.annotations["physicality"]) == ["passed"] * 6
    np.testing.assert_allclose(ens.xyz[:, 1].mean(axis=0), [0.09, 0.07, 0.01], atol=0.03)   # nm
    p = ens.provenance
    assert (p["source"], p["model"], p["seed"], p["n_requested"], p["n_rejected"]) == ("emulator", "bioemu2", 4, 6, 0)
    args = json.load(open(tmp_path / "samples" / "args.json"))
    assert args[:2] == ["sample-equilibrium", "--system"] and "--num-samples" in args and "--seed" in args
    assert np.isfinite(dn.compute_rg(ens)).all()


def test_rejected_samples_are_dropped_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_BIOEMU_REJECT", "1,4")
    kept = de.emulate_bioemu(SEQ, n_samples=6, out_dir=tmp_path / "a", bioemu_command=FAKE)
    assert kept.n_frames == 4 and kept.provenance["n_rejected"] == 2 and kept.provenance["rejected_dropped"]
    everything = de.read_bioemu_output(tmp_path / "a" / "samples", drop_rejected=False)
    assert everything.n_frames == 6 and list(everything.annotations["physicality"]).count("rejected") == 2
    monkeypatch.setenv("FAKE_BIOEMU_REJECT", "0,1")
    with pytest.raises(de.EmulateError, match="rejected all"):
        de.emulate_bioemu(SEQ, n_samples=2, out_dir=tmp_path / "b", bioemu_command=FAKE)


def test_complexes_share_an_entity_and_ligands_are_written(tmp_path):
    ens = de.emulate_bioemu({"A": SEQ, "B": SEQ, "C": "GGSKK"}, n_samples=2, ligands=["CCO"],
                            out_dir=tmp_path, bioemu_command=FAKE)
    assert ens.n_chains == 3 and ens.n_residues == 25
    text = open(tmp_path / "dynome_system.yaml").read()
    assert "asym_ids: [A, B]" in text and "smiles: 'CCO'" in text and text.count("entity_type: protein") == 2


def test_temporary_directory_is_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    import tempfile
    tempfile.tempdir = None
    ens = de.emulate_bioemu(SEQ, n_samples=1, bioemu_command=FAKE)
    assert ens.n_frames == 1 and not list(tmp_path.glob("dynome-bioemu-*"))
    tempfile.tempdir = None


def test_errors_say_what_to_do(tmp_path, monkeypatch):
    with pytest.raises(de.EmulateError, match="not found"):
        de.emulate_bioemu(SEQ, bioemu_command="no-such-bioemu")
    for bad in ("", "GSA1", ["GSA", ""]):
        with pytest.raises(de.EmulateError):
            de.emulate_bioemu(bad, bioemu_command=FAKE)
    with pytest.raises(de.EmulateError, match="n_samples"):
        de.emulate_bioemu(SEQ, n_samples=0, bioemu_command=FAKE)
    with pytest.raises(de.EmulateError, match="system file"):
        de.emulate_bioemu(None, system=str(tmp_path / "nope.yaml"), bioemu_command=FAKE)
    monkeypatch.setenv("FAKE_BIOEMU_FAIL", "1")
    with pytest.raises(de.EmulateError, match="out of memory"):
        de.emulate_bioemu(SEQ, bioemu_command=FAKE, out_dir=tmp_path / "f")
    monkeypatch.delenv("FAKE_BIOEMU_FAIL")
    monkeypatch.setenv("FAKE_BIOEMU_EMPTY", "1")
    with pytest.raises(de.EmulateError, match="topology.cif is missing"):
        de.emulate_bioemu(SEQ, bioemu_command=FAKE, out_dir=tmp_path / "e")


def test_registered_as_a_source():
    assert dn.plugins.get("source", "emulate.bioemu") is de.emulate_bioemu
