import json
import os
import sys

import numpy as np
import pytest

import dynome as dn
import dynome_predict as dp

FAKE = os.path.join(os.path.dirname(__file__), "fake_boltz.py")
SEQ = "GSAELKAGSA"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("FAKE_BOLTZ_FAIL", "FAKE_BOLTZ_EMPTY", "FAKE_BOLTZ_CIF", "FAKE_BOLTZ_NO_CUEQ"):
        monkeypatch.delenv(var, raising=False)


def test_predict_returns_an_ensemble(tmp_path):
    ens = dp.predict_boltz(SEQ, n_samples=4, msa="none", seed=3, out_dir=tmp_path,
                           boltz_command=FAKE, step_scale=1.5)
    assert (ens.n_frames, ens.n_residues, ens.n_atoms, ens.n_chains) == (4, 10, 40, 1)
    assert ens.time is None and [r.name for r in ens.topology.residues][:3] == ["GLY", "SER", "ALA"]
    np.testing.assert_allclose(ens.annotations["plddt"], np.linspace(50, 90, 10) - 1.5, atol=1e-6)
    assert ens.annotations["plddt_per_sample"].shape == (4, 10)
    np.testing.assert_allclose(ens.annotations["confidence_score"], [0.9, 0.85, 0.8, 0.75])
    p = ens.provenance
    assert (p["source"], p["model"], p["msa"], p["seed"], p["n_samples"]) == (
        "predictor", "boltz2", "none", 3, 4)
    assert p["sequences"] == {"A": SEQ} and p["step_scale"] == 1.5
    args = json.load(open(tmp_path / "fake_boltz_args.json"))
    assert args[0] == "predict" and "--use_msa_server" not in args
    for flag, value in (("--diffusion_samples", "4"), ("--output_format", "pdb"), ("--model", "boltz2"),
                        ("--seed", "3"), ("--step_scale", "1.5"), ("--accelerator", "gpu")):
        assert args[args.index(flag) + 1] == value
    assert "msa: empty" in open(tmp_path / "dynome_input.yaml").read()
    again = dp.read_boltz_output(tmp_path)
    np.testing.assert_array_equal(again.xyz, ens.xyz)
    assert np.isfinite(dn.compute_rg(ens)).all()


def test_complex_ligand_and_msa_modes(tmp_path):
    ens = dp.predict_boltz({"A": SEQ, "B": "gsae l"}, n_samples=2, ligands=["CCO"],
                           out_dir=tmp_path, boltz_command=FAKE)
    assert ens.n_chains == 2 and ens.n_residues == 15 and ens.provenance["n_ligands"] == 1
    assert ens.provenance["sequences"]["B"] == "GSAEL" and "iptm" in ens.annotations
    text = open(tmp_path / "dynome_input.yaml").read()
    assert "smiles: 'CCO'" in text and "msa:" not in text
    assert "--use_msa_server" in json.load(open(tmp_path / "fake_boltz_args.json"))
    a3m = tmp_path / "a.a3m"
    a3m.write_text(">q\n" + SEQ + "\n")
    dp.write_input(tmp_path / "own.yaml", [SEQ], msa={"A": str(a3m)})
    assert f"msa: {a3m}" in open(tmp_path / "own.yaml").read()


def test_temporary_directory_is_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    import tempfile
    tempfile.tempdir = None
    ens = dp.predict_boltz(SEQ, n_samples=1, msa="none", boltz_command=FAKE)
    tempfile.tempdir = None
    assert ens.n_frames == 1 and not [p for p in os.listdir(tmp_path) if p.startswith("dynome-boltz-")]


def test_errors_say_what_to_do(tmp_path, monkeypatch):
    with pytest.raises(dp.PredictError, match="pip install boltz"):
        dp.predict_boltz(SEQ, boltz_command="no-such-boltz")
    for bad, message in (("GSA1", "unexpected characters 1"), ("", "empty"), ({}, "no sequences")):
        with pytest.raises(dp.PredictError, match=message):
            dp.predict_boltz(bad, boltz_command=FAKE)
    for kwargs, message in ((dict(n_samples=0), "positive whole number"), (dict(model="af3"), "boltz1"),
                            (dict(msa="maybe"), "msa must be"), (dict(msa={"B": "x"}), "no MSA file given"),
                            (dict(msa={"A": "missing.a3m"}), "not found"),
                            (dict(ligands=["C'C"]), "not a SMILES"), (dict(sequences={"bad id!": SEQ}), "chain id")):
        with pytest.raises(dp.PredictError, match=message):
            dp.predict_boltz(**{"sequences": SEQ, "boltz_command": FAKE, "out_dir": tmp_path, **kwargs})
    monkeypatch.setenv("FAKE_BOLTZ_FAIL", "1")
    with pytest.raises(dp.PredictError, match=r"exit 1[\s\S]*CUDA out of memory"):
        dp.predict_boltz(SEQ, msa="none", boltz_command=FAKE, out_dir=tmp_path / "f")
    monkeypatch.delenv("FAKE_BOLTZ_FAIL")
    monkeypatch.setenv("FAKE_BOLTZ_EMPTY", "1")
    with pytest.raises(dp.PredictError, match=r"no model files[\s\S]*last output"):
        dp.predict_boltz(SEQ, msa="none", boltz_command=FAKE, out_dir=tmp_path / "e")
    monkeypatch.delenv("FAKE_BOLTZ_EMPTY")
    monkeypatch.setenv("FAKE_BOLTZ_CIF", "1")
    with pytest.raises(dp.PredictError, match="output_format pdb"):
        dp.predict_boltz(SEQ, msa="none", boltz_command=FAKE, out_dir=tmp_path / "c")
    with pytest.raises(dp.PredictError, match="no Boltz predictions found"):
        dp.read_boltz_output(tmp_path / "nothing")


def test_reading_picks_one_prediction(tmp_path):
    dp.predict_boltz(SEQ, n_samples=1, msa="none", boltz_command=FAKE, out_dir=tmp_path)
    other = tmp_path / "boltz_results_x" / "predictions" / "x"
    other.mkdir(parents=True)
    with pytest.raises(dp.PredictError, match="pass name="):
        dp.read_boltz_output(tmp_path)
    assert dp.read_boltz_output(tmp_path, "dynome_input").n_frames == 1


def test_registered_with_dynome():
    assert "predict.boltz" in dn.plugins.available("source")
    assert dn.plugins.get("source", "predict.boltz") is dp.predict_boltz


def test_retries_without_kernels_when_cuequivariance_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_BOLTZ_NO_CUEQ", "1")
    ens = dp.predict_boltz(SEQ, n_samples=2, msa="none", boltz_command=FAKE, out_dir=tmp_path)
    assert ens.n_frames == 2 and ens.provenance["kernels"] is False
