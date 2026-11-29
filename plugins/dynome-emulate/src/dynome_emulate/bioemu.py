"""BioEmu-2 (Microsoft Research) through its ``bioemu2`` command line.

BioEmu-2 samples equilibrium ensembles of all-atom structures. It is run as a separate
program, so it can live in its own Python environment; dynome writes the system file, calls
``bioemu2 sample-equilibrium`` and reads ``topology.cif`` + ``samples.xtc`` back.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

import dynome as dn

_AMINO = set("ACDEFGHIKLMNPQRSTVWYX")


class EmulateError(RuntimeError):
    """An emulator could not be run or its output could not be read."""


def _chains(sequences) -> dict:
    if isinstance(sequences, str):
        sequences = [sequences]
    if not isinstance(sequences, dict):
        sequences = {chr(ord("A") + i): s for i, s in enumerate(sequences)}
    if not sequences:
        raise EmulateError("no sequences given")
    out = {}
    for chain, seq in sequences.items():
        seq = "".join(str(seq).split()).upper()
        if not re.fullmatch(r"[A-Za-z0-9]{1,4}", str(chain)):
            raise EmulateError(f"chain id {chain!r} must be 1 to 4 letters or digits")
        if not seq or set(seq) - _AMINO:
            raise EmulateError(f"chain {chain}: not a protein sequence"
                               f" (unexpected {sorted(set(seq) - _AMINO)})")
        out[str(chain)] = seq
    return out


def write_system(path, sequences, ligands=None) -> None:
    """Write a BioEmu-2 system file. ``sequences`` is one sequence, a list, or
    ``{chain: sequence}``; identical chains share one entity. ``ligands`` are SMILES strings."""
    chains = _chains(sequences)
    by_seq: dict = {}
    for chain, seq in chains.items():
        by_seq.setdefault(seq, []).append(chain)
    lines = ["entities:"]
    for seq, ids in by_seq.items():
        lines += ["  - entity_type: protein", f"    asym_ids: [{', '.join(ids)}]",
                  f"    sequence: {seq}", "    mods: []"]
    for i, smiles in enumerate(ligands or []):
        if not isinstance(smiles, str) or not smiles.strip() or any(c.isspace() for c in smiles.strip()):
            raise EmulateError(f"ligand {i} is not a SMILES string")
        lines += ["  - entity_type: ligand", f"    smiles: '{smiles.strip()}'",
                  f"    asym_ids: [L{i + 1}]"]
    lines.append("bonds: []")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _read_xtc(path) -> np.ndarray:
    try:
        from mdtraj.formats import XTCTrajectoryFile
    except ImportError as exc:
        raise EmulateError("reading BioEmu's samples.xtc needs MDTraj: "
                           "pip install 'dynome[formats]'") from exc
    with XTCTrajectoryFile(os.fspath(path)) as fh:
        return np.asarray(fh.read()[0], dtype=np.float64)          # already in nm


def read_bioemu_output(out_dir, drop_rejected: bool = True) -> dn.Ensemble:
    """Read a ``bioemu2 sample-equilibrium`` output directory.

    Returns an ensemble with one frame per sample and no time axis: the samples are
    independent draws from the modelled equilibrium distribution, so they carry equal
    weights. Frames that BioEmu's physicality check rejected are dropped unless
    ``drop_rejected=False``; the annotation ``physicality`` holds each kept frame's status
    (``passed``, ``rejected`` or ``not_checked``).
    """
    out_dir = os.fspath(out_dir)
    top_path, xtc_path = os.path.join(out_dir, "topology.cif"), os.path.join(out_dir, "samples.xtc")
    for needed in (top_path, xtc_path):
        if not os.path.exists(needed):
            raise EmulateError(f"no BioEmu output in {out_dir}: {os.path.basename(needed)} is missing")
    top = dn.load(top_path).topology
    xyz = _read_xtc(xtc_path)
    if xyz.ndim != 3 or xyz.shape[1] != top.n_atoms:
        raise EmulateError(f"samples.xtc has {xyz.shape[1] if xyz.ndim == 3 else '?'} atoms; "
                           f"topology.cif has {top.n_atoms}")
    status = np.array(["not_checked"] * len(xyz), dtype=object)
    phys = os.path.join(out_dir, "physicality.json")
    if os.path.exists(phys):
        data = json.load(open(phys))
        entries = data.get("frames", data.get("entries", [])) if isinstance(data, dict) else data
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("frame"), int) and 0 <= entry["frame"] < len(xyz):
                status[entry["frame"]] = str(entry.get("status", "not_checked"))
    n_total = len(xyz)
    n_rejected = int(np.sum(status == "rejected"))
    if drop_rejected and n_rejected:
        keep = status != "rejected"
        if not keep.any():
            raise EmulateError(f"BioEmu's physicality check rejected all {n_total} samples; "
                               "read them anyway with drop_rejected=False")
        xyz, status = xyz[keep], status[keep]
    return dn.Ensemble(xyz, top, annotations={"physicality": status}, provenance={
        "source": "emulator", "model": "bioemu2", "n_sampled": n_total,
        "n_rejected": n_rejected, "rejected_dropped": bool(drop_rejected and n_rejected)})


def emulate_bioemu(sequences, n_samples: int = 64, ligands=None, seed: int | None = None,
                   checkpoint: str | None = None, system: str | None = None,
                   drop_rejected: bool = True, out_dir=None, bioemu_command: str = "bioemu2",
                   extra_args=(), timeout_s: float | None = None) -> dn.Ensemble:
    """Sample an equilibrium ensemble with BioEmu-2 and return it as an Ensemble.

    ``sequences`` is one protein sequence, a list of them, or ``{chain: sequence}``; pass
    ``system`` instead to use a BioEmu system file you already have. ``bioemu_command`` is the
    ``bioemu2`` program (a full path if it lives in another environment).

    BioEmu looks up a multiple sequence alignment for the sequences on first use, which sends
    them to a public server, and downloads its checkpoint. It needs an NVIDIA GPU.
    """
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise EmulateError("n_samples must be a positive whole number")
    exe = shutil.which(bioemu_command) or (bioemu_command if os.path.exists(bioemu_command) else None)
    if exe is None:
        raise EmulateError(
            f"the BioEmu command {bioemu_command!r} was not found. Install BioEmu-2 from "
            "github.com/microsoft/bioemu2 (in its own environment if you like) and pass "
            "bioemu_command='/path/to/bin/bioemu2'")
    chains = None if system is not None else _chains(sequences)
    work = tempfile.mkdtemp(prefix="dynome-bioemu-") if out_dir is None else os.fspath(out_dir)
    os.makedirs(work, exist_ok=True)
    try:
        if system is None:
            system = os.path.join(work, "dynome_system.yaml")
            write_system(system, chains, ligands)
        elif not os.path.exists(system):
            raise EmulateError(f"system file not found: {system}")
        samples_dir = os.path.join(work, "samples")
        cmd = [exe, "sample-equilibrium", "--system", os.fspath(system),
               "--num-samples", str(int(n_samples)), "--out", samples_dir]
        if seed is not None:
            cmd += ["--seed", str(int(seed))]
        if checkpoint is not None:
            cmd += ["--checkpoint", str(checkpoint)]
        cmd += [str(a) for a in extra_args]
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise EmulateError(f"BioEmu did not finish within {timeout_s} s") from exc
        log = (done.stdout or "") + (done.stderr or "")
        tail = "\n".join(log.strip().splitlines()[-12:])
        if done.returncode != 0:
            raise EmulateError(f"BioEmu failed (exit {done.returncode}). Last output:\n{tail}")
        try:
            ens = read_bioemu_output(samples_dir, drop_rejected)
        except EmulateError as exc:
            raise EmulateError(f"{exc}. BioEmu's last output:\n{tail}") from exc
        ens.provenance.update(sequences=chains, seed=seed, checkpoint=checkpoint or "default",
                              n_requested=int(n_samples))
        return ens
    finally:
        if out_dir is None:
            shutil.rmtree(work, ignore_errors=True)
