"""Reading and writing ensembles.

Native: PDB, mmCIF (read only), XYZ, dynome's single-file archive (``.dyn.npz``) and the chunked on-disk store
(a ``.dynome`` directory; see ``dynome.store``). Every other trajectory format is
read and written through MDTraj when it is installed (``pip install dynome[formats]``).
"""
from __future__ import annotations

import os

from ..core.ensemble import Ensemble
from ..core.topology import Topology
from .cif import read_cif
from .native import read_native, write_native
from .pdb import read_pdb, write_pdb
from .xyz import read_xyz, write_xyz


def _kind(path) -> str:
    name = os.fspath(path).lower()
    if name.endswith(".gz"):
        name = name[:-3]
    if name.endswith(".dyn.npz"):
        return "native"
    ext = os.path.splitext(name)[1]
    return {".pdb": "pdb", ".ent": "pdb", ".xyz": "xyz", ".cif": "cif", ".mmcif": "cif"}.get(ext, ext.lstrip(".") or "unknown")


def _mdtraj(path):
    try:
        import mdtraj
    except ImportError as exc:
        raise ImportError(
            f"dynome has no native reader or writer for {os.path.basename(os.fspath(path))!r} yet. "
            "Install the MDTraj backend with: pip install 'dynome[formats]'") from exc
    return mdtraj


def load(path, top=None, stride=None, atom_indices=None) -> Ensemble:
    """Load an ensemble from a file.

    ``top`` is a Topology, an Ensemble, or the path of a structure file; it is needed for
    coordinate-only formats such as XTC or DCD.
    """
    if isinstance(path, (list, tuple)):
        first = load(path[0], top, stride, atom_indices)
        return first.join([load(p, top, stride, atom_indices) for p in path[1:]]) if len(path) > 1 else first
    if not os.path.exists(path):
        raise FileNotFoundError(f"no such file: {path}")
    if os.path.isdir(path):
        from ..store import is_store, open_store
        if not is_store(path):
            raise ValueError(f"{os.fspath(path)!r} is a directory but not a dynome store")
        ens = open_store(path).load()
        ens = ens[::stride] if stride else ens
        return ens if atom_indices is None else ens.atom_slice(atom_indices)
    kind = _kind(path)
    if isinstance(top, Ensemble):
        top = top.topology
    elif isinstance(top, (str, os.PathLike)):
        top = load(top).topology
    if kind == "native":
        ens = read_native(path)
    elif kind == "pdb" and not os.fspath(path).lower().endswith(".gz"):
        return read_pdb(path, atom_indices=atom_indices, stride=stride)
    elif kind == "cif":
        return read_cif(path, atom_indices=atom_indices, stride=stride)
    elif kind == "xyz":
        ens = read_xyz(path, top)
    else:
        md = _mdtraj(path)
        kwargs = {} if top is None else {"top": top.to_mdtraj()}
        ens = Ensemble.from_mdtraj(md.load(os.fspath(path), **kwargs), provenance={
            "source": "file", "format": kind, "path": str(path), "reader": "mdtraj"})
    if stride:
        ens = ens[::stride]
    if atom_indices is not None:
        ens = ens.atom_slice(atom_indices)
    return ens


def save(ens: Ensemble, path, **kwargs) -> None:
    """Write an ensemble; the format follows the file extension."""
    kind = _kind(path)
    if kind == "dynome":
        from ..store import write_store
        write_store(ens, path, kwargs.pop("chunk_frames", None))
        return
    if getattr(ens, "is_lazy", False):
        ens = ens.load()
    if kind == "native":
        write_native(ens, path)
    elif kind == "pdb":
        write_pdb(ens, path, **kwargs)
    elif kind == "xyz":
        write_xyz(ens, path)
    else:
        _mdtraj(path)
        ens.to_mdtraj().save(os.fspath(path), **kwargs)


__all__ = ["load", "save", "read_cif", "read_pdb", "write_pdb", "read_xyz", "write_xyz", "read_native",
           "write_native", "Topology", "Ensemble"]
