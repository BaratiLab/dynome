"""Dynome's own archive (.dyn.npz): every Ensemble field, including weights and provenance.

A single-file NumPy archive. The chunked on-disk store planned for larger-than-memory data
will replace it as the default; this format stays readable.
"""
from __future__ import annotations

import json
import numpy as np

from ..core.ensemble import Ensemble
from ..core.topology import Topology

FORMAT_VERSION = 1


def write_native(ens: Ensemble, path) -> None:
    top = ens.topology
    data = {
        "format_version": np.array(FORMAT_VERSION),
        "xyz": ens.xyz, "members": ens.members,
        "atom_names": top.atom_names.astype(str), "atom_elements": top.atom_elements.astype(str),
        "atom_residue": top.atom_residue, "residue_names": top.residue_names.astype(str),
        "residue_seqs": top.residue_seqs, "residue_chain": top.residue_chain,
        "chain_ids": top.chain_ids.astype(str), "bonds": top.bonds,
        "provenance": np.array(json.dumps(ens.provenance, default=str)),
    }
    for key in ("time", "unitcell_lengths", "unitcell_angles", "_weights"):
        value = getattr(ens, key)
        if value is not None:
            data[key.lstrip("_")] = value
    for name, value in ens.annotations.items():
        data[f"annotation/{name}"] = np.asarray(value)
    with open(path, "wb") as fh:
        np.savez_compressed(fh, **data)


def read_native(path) -> Ensemble:
    with np.load(path, allow_pickle=False) as z:
        version = int(z["format_version"])
        if version > FORMAT_VERSION:
            raise ValueError(f"{path} uses archive version {version}; this dynome reads up to "
                             f"{FORMAT_VERSION}. Upgrade dynome to open it.")
        top = Topology(z["atom_names"], z["atom_elements"], z["atom_residue"], z["residue_names"],
                       z["residue_seqs"], z["residue_chain"], z["chain_ids"], z["bonds"])
        get = lambda k: z[k] if k in z.files else None
        ann = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("annotation/")}
        return Ensemble(z["xyz"], top, get("time"), get("unitcell_lengths"),
                        get("unitcell_angles"), get("weights"), ann,
                        json.loads(str(z["provenance"])), z["members"])
