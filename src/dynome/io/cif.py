"""Native mmCIF reader: the atom records (``_atom_site``) and the unit cell.

Enough for structures written by the PDB, AlphaFold 3, Boltz and BioEmu-2. Bonds are not read.
"""
from __future__ import annotations

import gzip
import shlex

import numpy as np

from ..core.elements import guess_symbol, normalize_symbol
from ..core.ensemble import Ensemble
from ..core.topology import Topology


def _tokens(line: str) -> list:
    if "'" not in line and '"' not in line:
        return line.split()
    try:
        return shlex.split(line, posix=True)
    except ValueError:                       # an apostrophe inside a value, e.g. O5'
        return line.split()


def _parse(path):
    """Return ``(columns, rows, cell)`` for the first ``_atom_site`` loop of the file."""
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    columns, rows, cell = [], [], {}
    state, in_text = "scan", False
    with opener(path, "rt") as fh:
        for raw in fh:
            if raw.startswith(";"):          # multi-line text field: skip its body
                in_text = not in_text
                continue
            if in_text:
                continue
            line = raw.strip()
            if not line or line.startswith("#"):     # some writers put "#" between models
                continue
            if line.startswith("_cell."):
                parts = _tokens(line)
                if len(parts) == 2:
                    cell[parts[0][6:]] = parts[1]
                continue
            if state == "done":
                continue
            if line == "loop_":
                if state == "rows":
                    state = "done"
                elif state != "done":
                    state, columns = "header", []
                continue
            if state == "header":
                if line.startswith("_atom_site."):
                    columns.append(line.split()[0][11:])
                    continue
                if columns and not line.startswith("_"):
                    state = "rows"
                else:
                    state, columns = "scan", []
                    continue
            if state == "rows":
                if line.startswith(("_", "data_", "loop_")):
                    state = "done"
                    continue
                rows.append(_tokens(line))
    return columns, rows, cell


def read_cif(path, atom_indices=None, stride=None) -> Ensemble:
    """Read an mmCIF file. Each model becomes a frame; alternate locations other than the
    first are dropped. Chains follow ``label_asym_id``; residue numbers follow ``auth_seq_id``
    where present."""
    columns, rows, cell = _parse(path)
    if not rows:
        raise ValueError(f"no atom records (_atom_site) found in {path}")
    col = {name: i for i, name in enumerate(columns)}
    for needed in ("Cartn_x", "Cartn_y", "Cartn_z"):
        if needed not in col:
            raise ValueError(f"{path}: _atom_site has no {needed} column")
    width = len(columns)

    def pick(*names):
        return next((col[n] for n in names if n in col), None)
    c_name, c_res = pick("label_atom_id", "auth_atom_id"), pick("label_comp_id", "auth_comp_id")
    c_chain, c_seq = pick("label_asym_id", "auth_asym_id"), pick("auth_seq_id", "label_seq_id")
    c_elem, c_alt, c_model = pick("type_symbol"), pick("label_alt_id"), pick("pdbx_PDB_model_num")
    c_ins = pick("pdbx_PDB_ins_code")
    cx, cy, cz = col["Cartn_x"], col["Cartn_y"], col["Cartn_z"]

    names, elements, atom_res = [], [], []
    res_names, res_seqs, res_chain, chain_ids = [], [], [], []
    frames, current, model_now, first_done = [], [], None, False
    last_res, last_chain, first_alt = None, None, None
    for row in rows:
        if len(row) != width:
            raise ValueError(f"{path}: an atom record has {len(row)} fields, expected {width}")
        if c_alt is not None and row[c_alt] not in (".", "?"):
            first_alt = first_alt or row[c_alt]
            if row[c_alt] != first_alt:
                continue
        model = row[c_model] if c_model is not None else "1"
        if model_now is None:
            model_now = model
        elif model != model_now:
            frames.append(current)
            current, model_now, first_done = [], model, True
        current.append((float(row[cx]), float(row[cy]), float(row[cz])))
        if first_done:
            continue
        chain = row[c_chain] if c_chain is not None else "A"
        resname = row[c_res] if c_res is not None else "UNK"
        seq_text = row[c_seq] if c_seq is not None else "."
        try:
            seq = int(seq_text)
        except ValueError:
            seq = 0
        if chain != last_chain:
            chain_ids.append(chain)
            last_chain, last_res = chain, None
        key = (seq_text, row[c_ins] if c_ins is not None else "", resname)
        if key != last_res:
            if seq_text in (".", "?"):
                seq = (res_seqs[-1] + 1) if res_chain and res_chain[-1] == len(chain_ids) - 1 else 1
            res_names.append(resname)
            res_seqs.append(seq)
            res_chain.append(len(chain_ids) - 1)
            last_res = key
        name = row[c_name] if c_name is not None else "X"
        symbol = normalize_symbol(row[c_elem]) if c_elem is not None else ""
        if not symbol or not symbol.isalpha():
            symbol = guess_symbol(name, resname)
        names.append(name)
        elements.append(symbol)
        atom_res.append(len(res_names) - 1)
    frames.append(current)
    n_atoms = len(names)
    for k, frame in enumerate(frames):
        if len(frame) != n_atoms:
            raise ValueError(f"{path}: model {k + 1} has {len(frame)} atoms; the first has {n_atoms}")
    lengths = angles = None
    try:
        lengths = np.array([float(cell[k]) for k in ("length_a", "length_b", "length_c")]) / 10.0
        angles = np.array([float(cell[k]) for k in ("angle_alpha", "angle_beta", "angle_gamma")])
        if np.allclose(lengths, 0.1):                # 1 x 1 x 1 A means "no unit cell"
            lengths = angles = None
    except (KeyError, ValueError):
        lengths = angles = None
    top = Topology(names, elements, atom_res, res_names, res_seqs, res_chain, chain_ids)
    ens = Ensemble(np.asarray(frames, dtype=np.float64) / 10.0, top,
                   time=np.arange(len(frames), dtype=np.float64),
                   unitcell_lengths=lengths, unitcell_angles=angles,
                   provenance={"source": "file", "format": "mmcif", "path": str(path)})
    if stride:
        ens = ens[::stride]
    if atom_indices is not None:
        ens = ens.atom_slice(atom_indices)
    return ens
