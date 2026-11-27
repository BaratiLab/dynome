"""The tools agents can call. Each takes JSON arguments and returns a JSON-safe summary.

Arrays are saved under ``results/`` in the workspace and described in the reply (shape,
statistics, first values), so a reply stays small however long the trajectory is.
"""
from __future__ import annotations

import os

import numpy as np

import dynome as dn

from .registry import Registry, Tool
from .workspace import ToolError, Workspace

PATH = {"type": "string", "description": "Trajectory, structure or store, relative to the workspace."}
TOP = {"type": "string", "description": "Structure file giving the topology, for coordinate-only formats such as XTC or DCD."}
SELECTION = {"type": "string", "description": "Atom selection, e.g. 'protein and name CA', 'resid 0 to 9', 'not element H'. Omit for all atoms."}


def _schema(required=(), **properties):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


def _indices(ens, selection):
    if selection is None:
        return None
    idx = ens.topology.select(selection)
    if len(idx) == 0:
        raise ToolError(f"the selection {selection!r} matches no atoms")
    return idx


def _per_frame(ens, fn):
    """Apply ``fn(in-memory ensemble) -> array`` to a stored or in-memory ensemble."""
    return ens.map(fn) if getattr(ens, "is_lazy", False) else np.asarray(fn(ens))


def _sliced(fn, idx):
    return fn if idx is None else (lambda e: fn(e.atom_slice(idx)))


def _need(ens, minimum=1):
    if ens.n_frames < minimum:
        raise ToolError(f"this needs at least {minimum} frame(s); the ensemble has {ens.n_frames}")


# -- looking around ---------------------------------------------------------------------------
def list_files(ws: Workspace, directory="."):
    full = ws.resolve(directory, must_exist=True)
    if not os.path.isdir(full):
        raise ToolError(f"{directory!r} is not a directory")
    entries = []
    for name in sorted(os.listdir(full)):
        path = os.path.join(full, name)
        if os.path.isdir(path):
            kind = "dynome store" if dn.store.is_store(path) else "directory"
            entries.append({"path": ws.relative(path), "kind": kind})
        else:
            entries.append({"path": ws.relative(path), "kind": "file",
                            "bytes": os.path.getsize(path)})
    return {"directory": ws.relative(full), "entries": entries}


def describe(ws: Workspace, path, top=None):
    ens = ws.open(path, top)
    t = ens.topology
    protein = np.unique(t.atom_residue[t.is_protein]) if t.n_atoms else []
    sequence = "".join(t.residue(int(r)).code or "X" for r in protein)
    out = {
        "path": path, "stored_on_disk": bool(getattr(ens, "is_lazy", False)),
        "n_frames": ens.n_frames, "n_atoms": ens.n_atoms, "n_residues": ens.n_residues,
        "n_chains": ens.n_chains, "n_protein_residues": int(len(protein)),
        "n_water_atoms": int(t.is_water.sum()), "n_hydrogens": int(t.is_hydrogen.sum()),
        "protein_sequence": sequence if len(sequence) <= 400 else sequence[:400] + "...",
        "has_time": ens.time is not None, "has_unit_cell": ens.unitcell_lengths is not None,
        "n_members": int(len(np.unique(ens.members))) if ens.n_frames else 0,
        "weighted": bool(ens.n_frames and not np.allclose(ens.weights, ens.weights[0])),
        "provenance": ens.provenance,
    }
    if ens.time is not None and ens.n_frames:
        out["time_ps"] = {"first": float(ens.time[0]), "last": float(ens.time[-1])}
        if ens.n_frames > 1:
            out["time_ps"]["step"] = float(ens.time[1] - ens.time[0])
    if ens.unitcell_lengths is not None and ens.n_frames:
        out["unit_cell_nm"] = [round(float(v), 4) for v in ens.unitcell_lengths[0]]
    return out


def select(ws: Workspace, path, selection, top=None):
    ens = ws.open(path, top)
    idx = ens.topology.select(selection)
    residues = np.unique(ens.topology.atom_residue[idx])
    out = {"selection": selection, "n_atoms": int(len(idx)), "n_residues": int(len(residues)),
           "first_atoms": [str(ens.topology.atom(int(i))) for i in idx[:12]]}
    if len(idx):
        out["indices"] = ws.save_array("selection", idx)
    return out


def convert(ws: Workspace, source, destination, top=None, selection=None, stride=1,
            overwrite=False):
    ens = ws.open(source, top)
    dest = ws.output(destination, overwrite)
    idx = _indices(ens, selection)
    if getattr(ens, "is_lazy", False) and dest.endswith(".dynome"):
        if overwrite and os.path.exists(dest) and not dn.store.is_store(dest):
            raise ToolError(f"{destination!r} exists and is not a dynome store; not replacing it")
        out = dn.create_store(dest, ens.topology if idx is None else ens.topology.subset(idx),
                              provenance=ens.provenance, overwrite=overwrite)
        for chunk in ens.iter_chunks(atom_indices=idx, stride=stride):
            out.append(chunk)
        n_frames, n_atoms = out.n_frames, out.n_atoms
    else:
        mem = ens.load() if getattr(ens, "is_lazy", False) else ens
        mem = mem[::stride]
        if idx is not None:
            mem = mem.atom_slice(idx)
        if os.path.isdir(dest) and not dn.store.is_store(dest):
            raise ToolError(f"{destination!r} is an existing directory; not replacing it")
        mem.save(dest)
        n_frames, n_atoms = mem.n_frames, mem.n_atoms
    return {"written": ws.relative(dest), "n_frames": int(n_frames), "n_atoms": int(n_atoms)}


# -- analysis ---------------------------------------------------------------------------------
def rmsd(ws: Workspace, path, top=None, reference=None, reference_top=None, frame=0,
         selection=None):
    ens = ws.open(path, top)
    ref = ens if reference is None else ws.open(reference, reference_top)
    _need(ens)
    if not -ref.n_frames <= frame < ref.n_frames:
        raise ToolError(f"reference frame {frame} is out of range (0 to {ref.n_frames - 1})")
    idx = _indices(ens, selection)
    ref_idx = None
    if ref is not ens:
        ref_idx = _indices(ref, selection) if selection else np.arange(ref.n_atoms)
        own = idx if idx is not None else np.arange(ens.n_atoms)
        if len(ref_idx) != len(own):
            raise ToolError(f"the selection picks {len(own)} atoms in {path!r} but "
                            f"{len(ref_idx)} in the reference; they must correspond one to one")
        idx = own
    values = dn.rmsd(ens, ref, frame, atom_indices=idx, ref_atom_indices=ref_idx)
    return {"quantity": "RMSD to the reference frame after optimal fitting", "unit": "nm",
            "n_atoms_used": int(ens.n_atoms if idx is None else len(idx)),
            "frame_of_max": int(np.argmax(values)), "values": ws.save_array("rmsd", values)}


def rmsf(ws: Workspace, path, top=None, selection=None, remove_rotation=True):
    ens = ws.open(path, top)
    _need(ens, 2)
    idx = _indices(ens, selection)
    values = dn.rmsf(ens, ens if remove_rotation else None, 0, atom_indices=idx)
    atoms = np.arange(ens.n_atoms) if idx is None else idx
    order = np.argsort(-values)[:5]
    return {"quantity": "RMSF per atom about the mean position", "unit": "nm",
            "most_mobile_atoms": [{"atom": str(ens.topology.atom(int(atoms[i]))),
                                   "rmsf_nm": round(float(values[i]), 4)} for i in order],
            "values": ws.save_array("rmsf", values)}


def radius_of_gyration(ws: Workspace, path, top=None, selection=None):
    ens = ws.open(path, top)
    _need(ens)
    values = _per_frame(ens, _sliced(dn.compute_rg, _indices(ens, selection)))
    return {"quantity": "radius of gyration", "unit": "nm",
            "ensemble_average": float(ens.average(values)), "values": ws.save_array("rg", values)}


def distances(ws: Workspace, path, pairs, top=None):
    ens = ws.open(path, top)
    _need(ens)
    arr = np.asarray(pairs)
    if arr.ndim != 2 or arr.shape[1] != 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ToolError("pairs must be a list of [atom_index, atom_index] pairs")
    if arr.min() < 0 or arr.max() >= ens.n_atoms:
        raise ToolError(f"atom indices must be between 0 and {ens.n_atoms - 1}")
    values = dn.compute_distances(ens, arr)
    mean = ens.average(values)
    return {"quantity": "distance per frame for each atom pair", "unit": "nm",
            "pairs": [{"atoms": [str(ens.topology.atom(int(i))), str(ens.topology.atom(int(j)))],
                       "ensemble_average_nm": round(float(m), 4)}
                      for (i, j), m in list(zip(arr, mean))[:20]],
            "values": ws.save_array("distances", values)}


def backbone_torsions(ws: Workspace, path, top=None):
    ens = ws.open(path, top)
    _need(ens)
    out = {"unit": "radians"}
    for name, fn in (("phi", dn.compute_phi), ("psi", dn.compute_psi)):
        idx, values = fn(ens)
        if len(idx) == 0:
            raise ToolError("no backbone torsions found; this needs a protein with N, CA and C atoms")
        out[name] = ws.save_array(name, values)
        out[name]["residues"] = [str(ens.topology.atom(int(q[1])).residue) for q in idx][:60]
    return out


def contacts(ws: Workspace, path, top=None, scheme="closest-heavy", cutoff_nm=0.45):
    ens = ws.open(path, top)
    _need(ens)
    dist, pairs = dn.compute_contacts(ens, scheme=scheme)
    if len(pairs) == 0:
        raise ToolError("no residue pairs to compare; contacts need at least four protein residues")
    freq = ens.average(dist < cutoff_nm)
    order = np.argsort(-freq)[:15]
    return {"quantity": f"fraction of the ensemble with each residue pair within {cutoff_nm} nm",
            "scheme": scheme, "n_residue_pairs": int(len(pairs)),
            "n_pairs_in_contact_over_half_the_time": int((freq > 0.5).sum()),
            "most_frequent": [{"residues": [str(ens.topology.residue(int(pairs[i][0]))),
                                            str(ens.topology.residue(int(pairs[i][1])))],
                               "fraction": round(float(freq[i]), 3)} for i in order],
            "distances": ws.save_array("contact-distances", dist),
            "residue_pairs": ws.save_array("contact-pairs", pairs)}


def surface_area(ws: Workspace, path, top=None, mode="residue", stride=1):
    ens = ws.open(path, top)
    _need(ens)
    sub = ens[::stride] if stride > 1 else ens
    values = dn.shrake_rupley(sub, mode=mode)
    total = values.sum(axis=1)
    return {"quantity": f"solvent-accessible surface area per {mode}", "unit": "nm^2",
            "n_frames_used": int(sub.n_frames),
            "total_per_frame": {"mean": float(total.mean()), "min": float(total.min()),
                                "max": float(total.max())},
            "values": ws.save_array("sasa", values)}


# -- kinetics (dynome-kinetics) ------------------------------------------------------------------
def _features(spec):
    out = []
    for item in spec:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and item.get("kind") == "dihedrals" and "indices" in item:
            out.append(("dihedrals", item["indices"]))
        elif isinstance(item, dict) and item.get("kind") == "distances" and "pairs" in item:
            out.append(("distances", item["pairs"]))
        else:
            raise ToolError("each feature is 'backbone_torsions', 'ca_distances', 'contacts', "
                            "{'kind': 'dihedrals', 'indices': [[i,j,k,l], ...]} or "
                            "{'kind': 'distances', 'pairs': [[i,j], ...]}")
    return out


def build_msm(ws: Workspace, path, lag, top=None, features=("backbone_torsions",),
              n_clusters=None, tica_dim=None, n_metastable=None, validate=True):
    import dynome_kinetics as dk
    ens = ws.open(path, top)
    model = dk.build_msm(ens, lag, _features(features), tica_dim=tica_dim, n_clusters=n_clusters)
    out = {
        "lag_frames": model.lag, "lag_time_ps": model.lag_time_ps,
        "frame_spacing_ps": model.dt_ps,
        "n_trajectories": model.features.n_trajectories, "n_frames": model.features.n_frames,
        "n_features": model.features.n_features,
        "tica_dimensions": int(model.tica.output_dimension),
        "n_states": model.n_states, "n_clusters": model.n_clusters,
        "fraction_of_frames_in_model": round(model.active_fraction, 4),
        "slowest_timescales_ps": [round(float(t), 4) for t in model.timescales(min(5, model.n_states - 1))],
        "frame_weights": ws.save_array("msm-frame-weights", model.frame_weights()),
    }
    if model.active_fraction < 0.9:
        out["warning"] = ("more than 10% of frames are in states disconnected from the model; "
                          "the data may be too short, or try fewer clusters or a shorter lag")
    if n_metastable:
        meta = model.metastable(n_metastable)
        out["metastable_populations"] = [round(float(p), 4) for p in meta["populations"]]
    if validate and model.n_states > 2:
        longest = max(len(d) for d in model.features.data)
        lags = sorted({max(1, model.lag // 2), model.lag, model.lag * 2} - {0})
        lags = [l for l in lags if l < longest]
        its = model.implied_timescales(lags, k=min(2, model.n_states - 1))
        out["implied_timescales_ps"] = {str(l): [None if np.isnan(v) else round(float(v), 4) for v in row]
                                        for l, row in zip(lags, its)}
        multiples = [m for m in (1, 2, 3) if model.lag * m < longest]
        if len(multiples) > 1:
            sets = min(n_metastable or 2, model.n_states)
            out["chapman_kolmogorov_max_error"] = round(model.ck_test(sets, multiples)["max_error"], 4)
        out["how_to_read_validation"] = ("timescales that stay level as the lag grows, and a "
                                         "Chapman-Kolmogorov error near zero, support the model")
    return out


# -- simulation (dynome-sim) --------------------------------------------------------------------
def _budget(ws, total, what):
    if total > ws.max_steps:
        raise ToolError(f"{what} asks for {total:,} steps in total; this workspace allows at most "
                        f"{ws.max_steps:,} per call. Ask for less, or have the operator raise "
                        "the limit (--max-steps).")


def _store_summary(ws, store, extra=None):
    out = {"store": ws.relative(store.path), "n_frames": store.n_frames, "n_atoms": store.n_atoms,
           "n_members": int(len(np.unique(store.members))),
           "simulated_time_ps_per_member": float(store.time[-1]) if store.n_frames else 0.0}
    out.update(extra or {})
    return out


def simulate(ws: Workspace, path, store, n_steps, report_interval, top=None, frame=0,
             solvent="implicit", temperature=300.0, timestep_fs=2.0, minimize=True, seed=None,
             platform=None, add_hydrogens="auto"):
    import dynome_sim as ds
    _budget(ws, n_steps, "simulate")
    ens = ws.open(path, top)
    if not -ens.n_frames <= frame < ens.n_frames:
        raise ToolError(f"frame {frame} is out of range (0 to {ens.n_frames - 1})")
    dest = ws.resolve(store)
    if os.path.exists(dest) and not dn.store.is_store(dest):
        raise ToolError(f"{store!r} exists and is not a dynome store")
    source = ens[frame] if getattr(ens, "is_lazy", False) else ens
    f = 0 if getattr(ens, "is_lazy", False) else frame
    hydrogens = {"auto": "auto", "yes": True, "no": False}[add_hydrogens]
    system, start = ds.prepare(source, frames=f, solvent=solvent, add_hydrogens=hydrogens)
    out = ds.run(system, start, n_steps, report_interval, temperature=temperature,
                 timestep_fs=timestep_fs, minimize=minimize, seed=seed, platform=platform,
                 store=dest)
    return _store_summary(ws, out, {"system_atoms": system.n_atoms, "solvent": solvent,
                                    "platform": out.provenance.get("platform")})


def adaptive_sampling(ws: Workspace, path, store, rounds, runs_per_round, n_steps,
                      report_interval, top=None, frames=None, solvent="implicit",
                      features=("backbone_torsions",), temperature=300.0, timestep_fs=2.0,
                      seed=0, platform=None, add_hydrogens="auto"):
    import dynome_sim as ds
    _budget(ws, rounds * runs_per_round * n_steps, "adaptive_sampling")
    ens = ws.open(path, top)
    dest = ws.resolve(store)
    if os.path.exists(dest):
        raise ToolError(f"{store!r} already exists; adaptive sampling starts a new store")
    chosen = list(range(min(ens.n_frames, runs_per_round))) if frames is None else list(frames)
    if any(not -ens.n_frames <= f < ens.n_frames for f in chosen):
        raise ToolError(f"seed frames must be between 0 and {ens.n_frames - 1}")
    source = ens[chosen] if getattr(ens, "is_lazy", False) else ens
    picks = list(range(len(chosen))) if getattr(ens, "is_lazy", False) else chosen
    hydrogens = {"auto": "auto", "yes": True, "no": False}[add_hydrogens]
    system, starts = ds.prepare(source, frames=picks, solvent=solvent, add_hydrogens=hydrogens)
    data, history = ds.adaptive_sampling(
        system, starts, rounds, runs_per_round, n_steps, report_interval, _features(features),
        store=dest, seed=seed, temperature=temperature, timestep_fs=timestep_fs,
        platform=platform)
    return _store_summary(ws, data, {"rounds": history, "solvent": solvent})


# -- registry ---------------------------------------------------------------------------------
def _plugin_installed(module: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(module) is not None


def build_registry() -> Registry:
    reg = Registry()
    add = lambda *a, **k: reg.add(Tool(*a, **k))
    add("list_files", "List files and dynome stores in a workspace directory.",
        _schema(directory={"type": "string", "default": ".", "description": "Directory relative to the workspace."}),
        list_files)
    add("describe", "Summarise a trajectory, structure or store: sizes, sequence, time axis, unit cell, weights and where it came from. Call this first on anything unfamiliar.",
        _schema(["path"], path=PATH, top=TOP), describe)
    add("select", "Count and name the atoms an atom selection matches, and save their indices.",
        _schema(["path", "selection"], path=PATH, selection={**SELECTION, "description": "Atom selection, e.g. 'protein and name CA', 'resid 0 to 9', 'resname ALA GLY', 'not element H'."}, top=TOP),
        select)
    add("convert", "Write an ensemble to another format (.pdb, .xyz, .dyn.npz, a .dynome store, or MDTraj formats such as .xtc), optionally keeping a selection or every n-th frame. Use a .dynome store for anything large.",
        _schema(["source", "destination"], source=PATH,
                destination={"type": "string", "description": "Output path; the extension sets the format."},
                top=TOP, selection=SELECTION,
                stride={"type": "integer", "minimum": 1, "default": 1, "description": "Keep every n-th frame."},
                overwrite={"type": "boolean", "default": False}),
        convert, changes_files=True)
    add("rmsd", "RMSD of every frame to a reference frame after optimal superposition (nm).",
        _schema(["path"], path=PATH, top=TOP,
                reference={"type": "string", "description": "Another file or store to take the reference frame from. Omit to use the trajectory itself."},
                reference_top=TOP,
                frame={"type": "integer", "default": 0, "description": "Index of the reference frame."},
                selection=SELECTION), rmsd)
    add("rmsf", "Per-atom root-mean-square fluctuation about the mean position (nm), weighted by the ensemble's weights.",
        _schema(["path"], path=PATH, top=TOP, selection=SELECTION,
                remove_rotation={"type": "boolean", "default": True, "description": "Fit every frame onto the first before measuring."}),
        rmsf)
    add("radius_of_gyration", "Radius of gyration per frame (nm) and its ensemble average.",
        _schema(["path"], path=PATH, top=TOP, selection=SELECTION), radius_of_gyration)
    add("distances", "Distance per frame between given pairs of atoms (nm). Find atom indices with 'select'.",
        _schema(["path", "pairs"], path=PATH, top=TOP,
                pairs={"type": "array", "minItems": 1, "items": {"type": "array"}, "description": "List of [atom_index, atom_index]."}),
        distances)
    add("backbone_torsions", "Backbone phi and psi angles per residue and frame (radians).",
        _schema(["path"], path=PATH, top=TOP), backbone_torsions)
    add("contacts", "Residue-residue distances and how often each pair is in contact.",
        _schema(["path"], path=PATH, top=TOP,
                scheme={"type": "string", "enum": ["ca", "closest", "closest-heavy", "sidechain", "sidechain-heavy"], "default": "closest-heavy"},
                cutoff_nm={"type": "number", "exclusiveMinimum": 0, "default": 0.45}), contacts)
    add("surface_area", "Solvent-accessible surface area (Shrake-Rupley, nm^2) per residue or atom. Slow on long trajectories: use 'stride'.",
        _schema(["path"], path=PATH, top=TOP,
                mode={"type": "string", "enum": ["residue", "atom"], "default": "residue"},
                stride={"type": "integer", "minimum": 1, "default": 1}), surface_area)
    feature_schema = {"type": "array", "minItems": 1, "default": ["backbone_torsions"],
                      "description": "Features describing each frame: 'backbone_torsions', 'ca_distances', 'contacts', {'kind':'dihedrals','indices':[[i,j,k,l]]} or {'kind':'distances','pairs':[[i,j]]}."}
    if _plugin_installed("dynome_kinetics"):
        add("build_msm", "Build and validate a Markov state model from time-ordered simulation data: timescales, state populations, equilibrium frame weights, implied-timescale and Chapman-Kolmogorov checks. Needs a time axis; independent runs must be separate members.",
            _schema(["path", "lag"], path=PATH, top=TOP,
                    lag={"type": "integer", "minimum": 1, "description": "Lag time in frames."},
                    features=feature_schema,
                    n_clusters={"type": "integer", "minimum": 2},
                    tica_dim={"type": "integer", "minimum": 1},
                    n_metastable={"type": "integer", "minimum": 2, "description": "Also coarse-grain into this many metastable sets."},
                    validate={"type": "boolean", "default": True}),
            build_msm, needs="dynome-kinetics")
    if _plugin_installed("dynome_sim"):
        common = dict(
            top=TOP,
            solvent={"type": "string", "enum": ["implicit", "vacuum"], "default": "implicit"},
            temperature={"type": "number", "exclusiveMinimum": 0, "default": 300.0, "description": "Kelvin."},
            timestep_fs={"type": "number", "exclusiveMinimum": 0, "default": 2.0},
            platform={"type": "string", "description": "OpenMM platform (CUDA, OpenCL, CPU, Reference). Omit for the fastest available."},
            add_hydrogens={"type": "string", "enum": ["auto", "yes", "no"], "default": "auto"},
            n_steps={"type": "integer", "minimum": 1},
            report_interval={"type": "integer", "minimum": 1, "description": "Save a frame every this many steps."})
        add("simulate", "Run molecular dynamics with OpenMM (Amber14) from one frame and write the frames to a dynome store. Appends as a new member if the store exists.",
            _schema(["path", "store", "n_steps", "report_interval"], path=PATH,
                    store={"type": "string", "description": "Path of the .dynome store to write."},
                    frame={"type": "integer", "default": 0},
                    minimize={"type": "boolean", "default": True},
                    seed={"type": "integer"}, **common),
            simulate, needs="dynome-sim", changes_files=True)
        if _plugin_installed("dynome_kinetics"):
            add("adaptive_sampling", "Rounds of short simulations, each round restarted from the least-visited conformations so far. Writes a new store with one member per run. Total cost is rounds x runs_per_round x n_steps.",
                _schema(["path", "store", "rounds", "runs_per_round", "n_steps", "report_interval"],
                        path=PATH, store={"type": "string", "description": "Path of a new .dynome store."},
                        rounds={"type": "integer", "minimum": 1},
                        runs_per_round={"type": "integer", "minimum": 1},
                        frames={"type": "array", "items": {"type": "integer"}, "description": "Seed frames to start round 1 from. Default: the first runs_per_round frames."},
                        features=feature_schema, seed={"type": "integer", "default": 0}, **common),
                adaptive_sampling, needs="dynome-sim", changes_files=True)
    return reg
