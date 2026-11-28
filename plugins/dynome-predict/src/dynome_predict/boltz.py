"""Boltz-2 (and Boltz-1) as a source of ensembles, through the ``boltz`` command line.

Boltz runs in its own process, so it can live in a separate Python environment from dynome:
pass ``boltz_command="/path/to/env/bin/boltz"``.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

import dynome as dn

PROTEIN_LETTERS = set("ACDEFGHIKLMNPQRSTVWYUOXBZ")


class PredictError(RuntimeError):
    """A prediction could not be run or read; the message says what to do."""


def _chains(sequences) -> dict:
    if isinstance(sequences, str):
        sequences = {"A": sequences}
    elif not isinstance(sequences, dict):
        sequences = {chr(ord("A") + i): s for i, s in enumerate(sequences)}
    if not sequences:
        raise PredictError("no sequences given")
    out = {}
    for chain, seq in sequences.items():
        seq = re.sub(r"\s+", "", str(seq)).upper()
        if not re.fullmatch(r"[A-Za-z0-9]{1,5}", str(chain)):
            raise PredictError(f"chain id {chain!r} must be 1 to 5 letters or digits")
        bad = sorted(set(seq) - PROTEIN_LETTERS)
        if not seq or bad:
            raise PredictError(f"chain {chain}: not a protein sequence"
                               + (f" (unexpected characters {''.join(bad)})" if bad else " (empty)"))
        out[str(chain)] = seq
    return out


def write_input(path, sequences, ligands=None, msa="server") -> None:
    """Write a Boltz YAML input. ``msa`` is ``"server"``, ``"none"`` or {chain: path to .a3m}."""
    chains = _chains(sequences)
    lines = ["version: 1", "sequences:"]
    for chain, seq in chains.items():
        lines += ["  - protein:", f"      id: {chain}", f"      sequence: {seq}"]
        if msa == "none":
            lines.append("      msa: empty")
        elif isinstance(msa, dict):
            if chain not in msa:
                raise PredictError(f"no MSA file given for chain {chain}")
            if not os.path.isfile(msa[chain]):
                raise PredictError(f"MSA file for chain {chain} not found: {msa[chain]}")
            lines.append(f"      msa: {os.path.abspath(msa[chain])}")
        elif msa != "server":
            raise PredictError("msa must be 'server', 'none' or a dict of chain -> .a3m path")
    for i, smiles in enumerate(ligands or []):
        if not isinstance(smiles, str) or not smiles.strip() or any(c in smiles for c in "'\n"):
            raise PredictError(f"ligand {i} is not a SMILES string")
        lines += ["  - ligand:", f"      id: L{i + 1}", f"      smiles: '{smiles.strip()}'"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def read_boltz_output(out_dir, name: str | None = None) -> dn.Ensemble:
    """Read the structures and confidences a ``boltz predict`` run wrote under ``out_dir``.

    Returns an ensemble with one frame per diffusion sample, best-ranked first, no time axis,
    and these annotations: ``plddt`` (per residue, 0 to 100, averaged over samples),
    ``plddt_per_sample`` (samples x residues) and ``confidence_score``, ``ptm``, ``iptm``
    (per sample, where Boltz reported them).
    """
    pattern = os.path.join(os.fspath(out_dir), "boltz_results_*", "predictions", name or "*")
    folders = sorted(p for p in glob.glob(pattern) if os.path.isdir(p))
    if not folders:
        raise PredictError(f"no Boltz predictions found under {out_dir} (looked for {pattern})")
    if len(folders) > 1:
        raise PredictError(f"several predictions under {out_dir}: "
                           f"{[os.path.basename(f) for f in folders]}; pass name= to pick one")
    folder = folders[0]
    name = os.path.basename(folder)

    def rank(path):
        m = re.search(r"_model_(\d+)\.", os.path.basename(path))
        return int(m.group(1)) if m else 0
    models = sorted(glob.glob(os.path.join(folder, f"{name}_model_*.pdb")), key=rank)
    if not models:
        if glob.glob(os.path.join(folder, f"{name}_model_*.cif")):
            raise PredictError("this run wrote mmCIF files; rerun with --output_format pdb "
                               "(dynome reads Boltz output as PDB for now)")
        raise PredictError(f"no model files in {folder}")
    frames = [dn.load(m) for m in models]
    top = frames[0].topology
    for m, f in zip(models, frames):
        if f.topology != top:
            raise PredictError(f"{os.path.basename(m)} has different atoms than the first model")
    xyz = np.concatenate([f.xyz[:1] for f in frames])

    per_sample, scores = [], {"confidence_score": [], "ptm": [], "iptm": []}
    for m in models:
        k = rank(m)
        npz = os.path.join(folder, f"plddt_{name}_model_{k}.npz")
        if os.path.exists(npz):
            with np.load(npz) as z:
                per_sample.append(np.asarray(z[z.files[0]], dtype=np.float64).ravel())
        conf = os.path.join(folder, f"confidence_{name}_model_{k}.json")
        data = json.load(open(conf)) if os.path.exists(conf) else {}
        for key in scores:
            scores[key].append(data.get(key, np.nan))
    annotations = {k: np.asarray(v, dtype=np.float64) for k, v in scores.items()
                   if not np.all(np.isnan(v))}
    if len(per_sample) == len(models) and all(len(p) == top.n_residues for p in per_sample):
        plddt = np.asarray(per_sample)
        if plddt.max() <= 1.0:                       # Boltz stores 0 to 1
            plddt = plddt * 100.0
        annotations["plddt"] = plddt.mean(axis=0)
        annotations["plddt_per_sample"] = plddt
    return dn.Ensemble(xyz, top, annotations=annotations, provenance={
        "source": "predictor", "model": "boltz", "prediction": name, "n_samples": len(models)})


def predict_boltz(sequences, n_samples: int = 5, msa="server", ligands=None,
                  model: str = "boltz2", recycling_steps: int = 3, sampling_steps: int = 200,
                  step_scale: float | None = None, seed: int | None = None, out_dir=None,
                  boltz_command: str = "boltz", device: str = "gpu", extra_args=(),
                  timeout_s: float | None = None) -> dn.Ensemble:
    """Predict structures with Boltz and return them as an ensemble.

    ``sequences`` is one protein sequence, a list of them, or {chain id: sequence}.
    ``n_samples`` diffusion samples become the frames. ``msa="server"`` sends the sequences to
    the public ColabFold MSA server; use ``"none"`` for single-sequence mode (faster, less
    accurate, nothing leaves the machine) or give your own .a3m files. A lower ``step_scale``
    (about 1.0 to 2.0; Boltz's default is higher) gives more diverse samples.

    Results are written under ``out_dir`` and kept; without it a temporary directory is used
    and removed. The first run downloads the Boltz weights.
    """
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise PredictError("n_samples must be a positive whole number")
    if model not in ("boltz1", "boltz2"):
        raise PredictError("model must be 'boltz1' or 'boltz2'")
    exe = shutil.which(boltz_command) or (boltz_command if os.path.isfile(boltz_command) else None)
    if exe is None:
        raise PredictError(
            f"the Boltz command {boltz_command!r} was not found. Install it with "
            "'pip install boltz' (a separate environment is fine) and pass "
            "boltz_command='/path/to/bin/boltz' if it is not on PATH.")
    work = os.fspath(out_dir) if out_dir is not None else tempfile.mkdtemp(prefix="dynome-boltz-")
    os.makedirs(work, exist_ok=True)
    try:
        chains = _chains(sequences)
        yaml_path = os.path.join(work, "dynome_input.yaml")
        write_input(yaml_path, chains, ligands, msa)
        cmd = [exe, "predict", yaml_path, "--out_dir", work, "--diffusion_samples", str(n_samples),
               "--output_format", "pdb", "--override", "--model", model,
               "--recycling_steps", str(recycling_steps), "--sampling_steps", str(sampling_steps),
               "--accelerator", device]
        if msa == "server":
            cmd.append("--use_msa_server")
        if step_scale is not None:
            cmd += ["--step_scale", str(step_scale)]
        if seed is not None:
            cmd += ["--seed", str(int(seed))]
        cmd += [str(a) for a in extra_args]
        def attempt(command):
            try:
                done = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                raise PredictError(f"Boltz did not finish within {timeout_s} s") from exc
            return done, (done.stdout or "") + (done.stderr or "")

        done, log = attempt(cmd)
        if done.returncode != 0 and "cuequivariance" in log and "--no_kernels" not in cmd:
            # Boltz-2's optional accelerated kernels are not installed; it runs without them.
            cmd.append("--no_kernels")
            done, log = attempt(cmd)
        if done.returncode != 0:
            raise PredictError(f"Boltz failed (exit {done.returncode}). Last output:\n"
                               + "\n".join(log.strip().splitlines()[-12:]))
        try:
            ens = read_boltz_output(work, "dynome_input")
        except PredictError as exc:
            raise PredictError(f"{exc}. Boltz's last output:\n"
                               + "\n".join(log.strip().splitlines()[-12:])) from exc
        ens.provenance.update(model=model, msa=msa if isinstance(msa, str) else "custom",
                              sequences=chains, recycling_steps=recycling_steps,
                              sampling_steps=sampling_steps, step_scale=step_scale, seed=seed,
                              kernels="--no_kernels" not in cmd,
                              n_ligands=len(ligands or []))
        return ens
    finally:
        if out_dir is None:
            shutil.rmtree(work, ignore_errors=True)
