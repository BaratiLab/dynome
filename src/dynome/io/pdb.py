"""Native PDB reader and writer."""
from __future__ import annotations

import numpy as np

from ..core.elements import guess_symbol, normalize_symbol
from ..core.ensemble import Ensemble
from ..core.topology import Topology


def read_pdb(path, atom_indices=None, stride=None) -> Ensemble:
    names, elements, atom_res = [], [], []
    res_names, res_seqs, res_chain, chain_ids = [], [], [], []
    serial_to_index, bonds = {}, []
    frames, current = [], []
    cell = None
    first_model_done = False
    last_res_key, last_chain_id, new_chain = None, None, True

    with open(path) as fh:
        for line in fh:
            rec = line[:6]
            if rec in ("ATOM  ", "HETATM"):
                alt = line[16:17]
                if alt not in (" ", "A", "1", ""):
                    continue
                current.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                if first_model_done:
                    continue
                name = line[12:16].strip()
                resname = line[17:21].strip()
                chain_id = line[21:22]
                seq_field = line[22:26].strip()
                try:
                    resseq = int(seq_field)
                except ValueError:
                    resseq = int(seq_field, 16) if seq_field else 0
                icode = line[26:27]
                if new_chain or chain_id != last_chain_id:
                    chain_ids.append(chain_id.strip() or chr(ord("A") + len(chain_ids) % 26))
                    new_chain, last_chain_id, last_res_key = False, chain_id, None
                res_key = (resseq, icode, resname)
                if res_key != last_res_key:
                    res_names.append(resname)
                    res_seqs.append(resseq)
                    res_chain.append(len(chain_ids) - 1)
                    last_res_key = res_key
                symbol = normalize_symbol(line[76:78]) if len(line) >= 78 else ""
                if not symbol or not symbol.isalpha():
                    symbol = guess_symbol(line[12:16], resname)
                serial = line[6:11].strip()
                if serial:
                    serial_to_index[serial] = len(names)
                names.append(name)
                elements.append(symbol)
                atom_res.append(len(res_names) - 1)
            elif rec.startswith("TER"):
                new_chain = True
            elif rec == "ENDMDL":
                if current:
                    frames.append(current)
                    current = []
                    first_model_done = True
                new_chain = True
            elif rec == "CRYST1":
                try:
                    vals = [float(line[6:15]), float(line[15:24]), float(line[24:33]),
                            float(line[33:40]), float(line[40:47]), float(line[47:54])]
                    # CRYST1 of 1 x 1 x 1 is the PDB convention for "no unit cell" (e.g. NMR).
                    if not np.allclose(vals[:3], 1.0):
                        cell = vals
                except ValueError:
                    pass
            elif rec == "CONECT":
                fields = [line[i:i + 5].strip() for i in range(6, min(len(line.rstrip()), 31), 5)]
                fields = [f for f in fields if f]
                if fields and fields[0] in serial_to_index:
                    i = serial_to_index[fields[0]]
                    for f in fields[1:]:
                        j = serial_to_index.get(f)
                        if j is not None and i < j:
                            bonds.append((i, j))
    if current:
        frames.append(current)
    if not frames:
        raise ValueError(f"no atoms found in {path}")
    n_atoms = len(names)
    for k, fr in enumerate(frames):
        if len(fr) != n_atoms:
            raise ValueError(f"model {k + 1} has {len(fr)} atoms; the first model has {n_atoms}")
    xyz = np.asarray(frames, dtype=np.float64) / 10.0
    top = Topology(names, elements, atom_res, res_names, res_seqs, res_chain, chain_ids,
                   sorted(set(bonds)))
    n = len(frames)
    ens = Ensemble(xyz, top, time=np.arange(n, dtype=np.float64),
                   unitcell_lengths=None if cell is None else np.array(cell[:3]) / 10.0,
                   unitcell_angles=None if cell is None else np.array(cell[3:]),
                   provenance={"source": "file", "format": "pdb", "path": str(path)})
    if stride:
        ens = ens[::stride]
    if atom_indices is not None:
        ens = ens.atom_slice(atom_indices)
    return ens


def _format_name(name: str, element: str) -> str:
    if len(name) >= 4 or len(element) == 2:
        return name[:4].ljust(4)
    return (" " + name).ljust(4)


def write_pdb(ens: Ensemble, path, bfactors=None) -> None:
    """Write a PDB file. ``bfactors`` (one value per atom, or per frame and atom) fills the
    temperature-factor column, which viewers can colour by; values must fit -99.99 to 999.99.
    """
    top = ens.topology
    if bfactors is None:
        bf = np.zeros((1, top.n_atoms))
    else:
        bf = np.asarray(bfactors, dtype=np.float64)
        bf = bf[None] if bf.ndim == 1 else bf
        if bf.shape[1:] != (top.n_atoms,) or bf.shape[0] not in (1, ens.n_frames):
            raise ValueError(f"bfactors must have shape ({top.n_atoms},) or "
                             f"({ens.n_frames}, {top.n_atoms}), got {np.shape(bfactors)}")
        if not np.isfinite(bf).all() or bf.min() < -99.99 or bf.max() > 999.99:
            raise ValueError("bfactors must be finite and between -99.99 and 999.99")
    xyz = ens.xyz.astype(np.float64) * 10.0
    chain_of_atom = top.atom_chain
    with open(path, "w") as fh:
        fh.write("REMARK   1 CREATED WITH DYNOME\n")
        if ens.unitcell_lengths is not None:
            a, b, c = ens.unitcell_lengths[0] * 10.0
            al, be, ga = ens.unitcell_angles[0]
            fh.write(f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}{al:7.2f}{be:7.2f}{ga:7.2f} P 1           1\n")
        for f in range(ens.n_frames):
            if ens.n_frames > 1:
                fh.write(f"MODEL     {f + 1:4d}\n")
            serial = 0
            for i in range(top.n_atoms):
                serial += 1
                r = top.atom_residue[i]
                el = str(top.atom_elements[i])
                cid = str(top.chain_ids[chain_of_atom[i]])[:1] or "A"
                x, y, z = xyz[f, i]
                fh.write(f"ATOM  {serial % 100000:5d} {_format_name(str(top.atom_names[i]), el)} "
                         f"{str(top.residue_names[r])[:4]:<4s}{cid}{top.residue_seqs[r] % 10000:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bf[f if len(bf) > 1 else 0, i]:6.2f}"
                         f"          {el.upper():>2s}  \n")
                last = i + 1 == top.n_atoms
                if last or chain_of_atom[i + 1] != chain_of_atom[i]:
                    serial += 1
                    fh.write(f"TER   {serial % 100000:5d}      {str(top.residue_names[r])[:4]:<4s}"
                             f"{cid}{top.residue_seqs[r] % 10000:4d}\n")
            if ens.n_frames > 1:
                fh.write("ENDMDL\n")
        fh.write("END\n")
