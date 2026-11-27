"""On-disk ensembles: a directory of fixed-size frame chunks that is read lazily.

    dn.save(ens, "run.dynome")                    # write a store
    lazy = dn.open_store("run.dynome")            # nothing is read into memory yet
    dn.compute_rg(lazy)                           # kernels stream chunk by chunk
    for chunk in lazy.iter_chunks():              # or stream by hand
        ...
    lazy[1000:2000]                               # an in-memory Ensemble of just those frames

    store = dn.create_store("sim.dynome", topology)      # incremental writing
    store.append(xyz_block, time=t_block)

Layout (format version 1), all plain NumPy files::

    run.dynome/
      meta.json            sizes, chunk length, which per-frame fields exist, provenance
      topology.npz
      annotations.npz
      xyz/000000.npy ...   float32 (frames_in_chunk, n_atoms, 3); memory-mapped on read
      frames/000000.npz    time, weights, members and unit cell for the same frames

Every chunk but the last holds exactly ``chunk_frames`` frames. ``meta.json`` is replaced
atomically after the data is on disk, so an interrupted append leaves the store at its
previous length.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from .core.ensemble import Ensemble, cell_vectors
from .core.topology import Topology

FORMAT = "dynome-store"
FORMAT_VERSION = 1
_FIELDS = ("time", "weights", "unitcell_lengths", "unitcell_angles")


def is_store(path) -> bool:
    meta = os.path.join(os.fspath(path), "meta.json")
    if not os.path.isfile(meta):
        return False
    try:
        with open(meta) as fh:
            return json.load(fh).get("format") == FORMAT
    except (OSError, ValueError):
        return False


def default_chunk_frames(n_atoms: int, target_bytes: int = 64_000_000) -> int:
    return int(min(max(target_bytes // max(n_atoms * 12, 1), 1), 65536))


def _replace(path, write):
    tmp = f"{path}.tmp"
    write(tmp)
    os.replace(tmp, path)


def _save_npz(path, **arrays):
    def write(tmp):
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
    _replace(path, write)


class _LazyXYZ:
    """Coordinates on disk. Index with frames first; ``np.asarray`` reads everything."""

    def __init__(self, owner):
        self._owner = owner

    @property
    def shape(self):
        return (self._owner.n_frames, self._owner.n_atoms, 3)

    dtype = np.dtype(np.float32)
    ndim = 3

    def __len__(self):
        return self._owner.n_frames

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if isinstance(key, (int, np.integer)):
            out = self._owner._read(np.array([range(self._owner.n_frames)[key]]))[0]
        else:
            out = self._owner._read(self._owner._frame_indices(key))
            rest = (slice(None),) + rest if rest else rest
        return out[rest] if rest else out

    def __array__(self, dtype=None, copy=None):
        out = self._owner._read(np.arange(self._owner.n_frames))
        return out if dtype is None else out.astype(dtype)


class StoredEnsemble:
    """An ensemble kept on disk. Reads are lazy; ``append`` adds frames."""

    is_lazy = True

    def __init__(self, path, mode: str = "r"):
        if mode not in ("r", "a"):
            raise ValueError("mode must be 'r' (read) or 'a' (read and append)")
        self.path = os.fspath(path)
        self.mode = mode
        if not is_store(self.path):
            raise ValueError(f"{self.path!r} is not a dynome store")
        with open(os.path.join(self.path, "meta.json")) as fh:
            meta = json.load(fh)
        if meta["version"] > FORMAT_VERSION:
            raise ValueError(f"{self.path!r} uses store version {meta['version']}; this dynome "
                             f"reads up to {FORMAT_VERSION}. Upgrade dynome to open it.")
        self._meta = meta
        with np.load(os.path.join(self.path, "topology.npz"), allow_pickle=False) as z:
            self.topology = Topology(z["atom_names"], z["atom_elements"], z["atom_residue"],
                                     z["residue_names"], z["residue_seqs"], z["residue_chain"],
                                     z["chain_ids"], z["bonds"])
        ann_path = os.path.join(self.path, "annotations.npz")
        self.annotations = {}
        if os.path.exists(ann_path):
            with np.load(ann_path, allow_pickle=False) as z:
                self.annotations = {k: z[k] for k in z.files}
        self.provenance = dict(meta.get("provenance") or {})
        self._load_frame_fields()

    # -- metadata --------------------------------------------------------------------------
    def _load_frame_fields(self):
        n = self._meta["n_frames"]
        cols = {k: [] for k in (*_FIELDS, "members")}
        for c in range(self.n_chunks):
            with np.load(self._frames_file(c), allow_pickle=False) as z:
                for k in cols:
                    if k in z.files:
                        cols[k].append(z[k])
        get = lambda k, dt: (np.concatenate(cols[k])[:n].astype(dt) if cols[k] else None)
        self.time = get("time", np.float64) if self._meta["has_time"] else None
        self._weights = get("weights", np.float64) if self._meta["has_weights"] else None
        self.unitcell_lengths = get("unitcell_lengths", np.float32) if self._meta["has_cell"] else None
        self.unitcell_angles = get("unitcell_angles", np.float32) if self._meta["has_cell"] else None
        members = get("members", np.int64)
        self.members = np.zeros(n, dtype=np.int64) if members is None else members

    def _xyz_file(self, chunk: int) -> str:
        return os.path.join(self.path, "xyz", f"{chunk:06d}.npy")

    def _frames_file(self, chunk: int) -> str:
        return os.path.join(self.path, "frames", f"{chunk:06d}.npz")

    def _write_meta(self):
        def write(tmp):
            with open(tmp, "w") as fh:
                json.dump(self._meta, fh, indent=1, default=str)
        _replace(os.path.join(self.path, "meta.json"), write)

    @property
    def top(self) -> Topology:
        return self.topology

    @property
    def n_frames(self) -> int:
        return self._meta["n_frames"]

    @property
    def n_atoms(self) -> int:
        return self._meta["n_atoms"]

    @property
    def n_residues(self) -> int:
        return self.topology.n_residues

    @property
    def n_chains(self) -> int:
        return self.topology.n_chains

    @property
    def chunk_frames(self) -> int:
        return self._meta["chunk_frames"]

    @property
    def n_chunks(self) -> int:
        return -(-self.n_frames // self.chunk_frames)

    @property
    def has_time(self) -> bool:
        return self.time is not None

    @property
    def xyz(self) -> _LazyXYZ:
        return _LazyXYZ(self)

    @property
    def unitcell_vectors(self):
        if self.unitcell_lengths is None:
            return None
        return cell_vectors(self.unitcell_lengths, self.unitcell_angles).astype(np.float32)

    @property
    def weights(self) -> np.ndarray:
        """Normalised per-frame weights over the whole store."""
        if self._weights is None:
            return np.full(self.n_frames, 1.0 / max(self.n_frames, 1))
        return self._weights / self._weights.sum()

    @property
    def effective_sample_size(self) -> float:
        w = self.weights
        return float(1.0 / np.sum(w * w)) if len(w) else 0.0

    @property
    def nbytes_on_disk(self) -> int:
        total = 0
        for root, _, files in os.walk(self.path):
            total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
        return total

    def __len__(self) -> int:
        return self.n_frames

    def __repr__(self) -> str:
        return (f"<dynome.StoredEnsemble at {self.path!r} with {self.n_frames} frames, "
                f"{self.n_atoms} atoms, {self.n_chunks} chunks of {self.chunk_frames}>")

    # -- reading ---------------------------------------------------------------------------
    def _frame_indices(self, key) -> np.ndarray:
        if isinstance(key, slice):
            return np.arange(self.n_frames)[key]
        idx = np.asarray(key)
        if idx.dtype == bool:
            if idx.shape != (self.n_frames,):
                raise IndexError("boolean frame mask has the wrong length")
            return np.flatnonzero(idx)
        idx = idx.astype(np.int64).reshape(-1)
        if len(idx) and (idx.min() < -self.n_frames or idx.max() >= self.n_frames):
            raise IndexError(f"frame index out of range for {self.n_frames} frames")
        return np.where(idx < 0, idx + self.n_frames, idx)

    def _read(self, frames: np.ndarray, atom_indices=None) -> np.ndarray:
        n_atoms = self.n_atoms if atom_indices is None else len(atom_indices)
        out = np.empty((len(frames), n_atoms, 3), dtype=np.float32)
        chunk_of = frames // self.chunk_frames
        for c in np.unique(chunk_of):
            where = np.flatnonzero(chunk_of == c)
            local = frames[where] - c * self.chunk_frames
            block = np.load(self._xyz_file(int(c)), mmap_mode="r")
            if len(local) > 1 and np.all(np.diff(local) == 1):
                rows = block[local[0]:local[-1] + 1]          # contiguous: no fancy-index copy
            else:
                rows = block[local]
            out[where] = rows if atom_indices is None else np.asarray(rows)[:, atom_indices]
        return out

    def _ensemble(self, frames: np.ndarray, atom_indices=None) -> Ensemble:
        pick = lambda a: None if a is None else a[frames]
        ens = Ensemble(self._read(frames), self.topology, pick(self.time),
                       pick(self.unitcell_lengths), pick(self.unitcell_angles),
                       pick(self._weights), self.annotations, self.provenance,
                       self.members[frames])
        return ens if atom_indices is None else ens.atom_slice(atom_indices)

    def __getitem__(self, key) -> Ensemble:
        """Frames as an in-memory Ensemble. Only the chunks that hold them are read."""
        if isinstance(key, (int, np.integer)):
            key = [range(self.n_frames)[key]]
        return self._ensemble(self._frame_indices(key))

    def load(self, atom_indices=None) -> Ensemble:
        """The whole store as an in-memory Ensemble."""
        return self._ensemble(np.arange(self.n_frames), atom_indices)

    def iter_chunks(self, chunk_frames: int | None = None, atom_indices=None, stride: int = 1):
        """Yield consecutive in-memory Ensembles of at most ``chunk_frames`` frames."""
        size = chunk_frames or self.chunk_frames
        if size < 1 or stride < 1:
            raise ValueError("chunk_frames and stride must be at least 1")
        frames = np.arange(0, self.n_frames, stride)
        for s in range(0, len(frames), size):
            yield self._ensemble(frames[s:s + size], atom_indices)

    def map(self, fn, *args, chunk_frames: int | None = None, **kwargs) -> np.ndarray:
        """Apply ``fn(chunk, *args, **kwargs)`` to every chunk and join the results by frame."""
        parts = [np.asarray(fn(chunk, *args, **kwargs)) for chunk in self.iter_chunks(chunk_frames)]
        if not parts:
            return np.asarray(fn(self[0:0], *args, **kwargs))
        return np.concatenate(parts)

    def average(self, values) -> np.ndarray:
        """Weighted ensemble average of a per-frame observable (first axis = frames)."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape[0] != self.n_frames:
            raise ValueError(f"values has {values.shape[0]} rows for {self.n_frames} frames")
        return np.tensordot(self.weights, values, axes=(0, 0))

    def superpose(self, *args, **kwargs):
        raise NotImplementedError(
            "a stored ensemble is not modified in place. Fit chunk by chunk and write a new "
            "store, or call .load() to work in memory.")

    # -- writing ---------------------------------------------------------------------------
    def append(self, xyz, time=None, unitcell_lengths=None, unitcell_angles=None, weights=None,
               members=None) -> "StoredEnsemble":
        """Add frames. ``xyz`` is an array (F, n_atoms, 3) in nm, or an Ensemble.

        The first append fixes which optional fields the store has (time, unit cell, weights);
        later appends must supply the same ones. Weights may be omitted on a weighted store and
        then count 1 per frame.
        """
        if self.mode != "a":
            raise PermissionError("store opened read-only; use dn.open_store(path, mode='a')")
        if isinstance(xyz, (Ensemble, StoredEnsemble)):
            src = xyz
            if src.topology != self.topology:
                raise ValueError("cannot append frames with a different topology")
            if getattr(src, "is_lazy", False):
                for chunk in src.iter_chunks():
                    self.append(chunk)
                return self
            xyz, time, weights, members = src.xyz, src.time, src._weights, src.members
            unitcell_lengths, unitcell_angles = src.unitcell_lengths, src.unitcell_angles
        xyz = np.asarray(xyz, dtype=np.float32)
        if xyz.ndim == 2:
            xyz = xyz[None]
        if xyz.ndim != 3 or xyz.shape[1:] != (self.n_atoms, 3):
            raise ValueError(f"xyz must have shape (n_frames, {self.n_atoms}, 3), got {xyz.shape}")
        n_new = xyz.shape[0]
        if n_new == 0:
            return self
        if not np.isfinite(xyz).all():
            raise ValueError("xyz contains NaN or infinite values")

        def column(values, name, width=None, dtype=np.float64):
            arr = np.asarray(values, dtype=dtype)
            if width is None:
                arr = arr.reshape(-1)
                want = (n_new,)
            else:
                if arr.shape == (width,):
                    arr = np.tile(arr, (n_new, 1))
                want = (n_new, width)
            if arr.shape != want:
                raise ValueError(f"{name} must have shape {want}, got {arr.shape}")
            return arr

        new = {
            "time": None if time is None else column(time, "time"),
            "weights": None if weights is None else column(weights, "weights"),
            "unitcell_lengths": None if unitcell_lengths is None else column(
                unitcell_lengths, "unitcell_lengths", 3, np.float32),
            "unitcell_angles": None if unitcell_angles is None else column(
                unitcell_angles, "unitcell_angles", 3, np.float32),
        }
        if (new["unitcell_lengths"] is None) != (new["unitcell_angles"] is None):
            raise ValueError("give both unitcell_lengths and unitcell_angles, or neither")
        if new["weights"] is not None and (np.any(new["weights"] < 0)):
            raise ValueError("weights must be non-negative")
        has = {"has_time": new["time"] is not None, "has_cell": new["unitcell_lengths"] is not None,
               "has_weights": new["weights"] is not None}
        if self.n_frames == 0:
            self._meta.update(has)
        else:
            if self._meta["has_weights"] and new["weights"] is None:
                new["weights"] = np.ones(n_new)
                has["has_weights"] = True
            for key, label in (("has_time", "time"), ("has_cell", "a unit cell"),
                               ("has_weights", "weights")):
                if has[key] != self._meta[key]:
                    state = "has" if self._meta[key] else "has no"
                    raise ValueError(f"this store {state} {label}; appended frames must match")
        # Without explicit members, appended frames continue the store's last member, so a
        # simulation written block by block stays one member.
        last = int(self.members[-1]) if self.n_frames else 0
        new["members"] = (np.full(n_new, last, dtype=np.int64) if members is None
                          else column(members, "members", dtype=np.int64))

        os.makedirs(os.path.join(self.path, "xyz"), exist_ok=True)
        os.makedirs(os.path.join(self.path, "frames"), exist_ok=True)
        written, total, size = 0, self.n_frames, self.chunk_frames
        while written < n_new:
            c, fill = divmod(total, size)
            take = min(size - fill, n_new - written)
            block = xyz[written:written + take]
            cols = {k: v[written:written + take] for k, v in new.items() if v is not None}
            if fill:                                    # top up the partial last chunk
                old = np.load(self._xyz_file(c))[:fill]
                block = np.concatenate([old, block])
                with np.load(self._frames_file(c), allow_pickle=False) as z:
                    cols = {k: np.concatenate([z[k][:fill], v]) for k, v in cols.items()}
            _replace(self._xyz_file(c), lambda tmp, b=block: _save_array(tmp, b))
            _save_npz(self._frames_file(c), **cols)
            written += take
            total += take
        self._meta["n_frames"] = total
        self._write_meta()
        self._load_frame_fields()
        return self


def _save_array(path, array):
    with open(path, "wb") as fh:
        np.save(fh, np.ascontiguousarray(array, dtype=np.float32))


def create_store(path, topology: Topology, chunk_frames: int | None = None, annotations=None,
                 provenance=None, overwrite: bool = False) -> StoredEnsemble:
    """Create an empty store, opened for appending.

    An existing dynome store at ``path`` is replaced only with ``overwrite=True``; any other
    existing file or directory is never touched.
    """
    path = os.fspath(path)
    if os.path.exists(path):
        if not is_store(path):
            raise FileExistsError(f"{path!r} exists and is not a dynome store; not overwriting it")
        if not overwrite:
            raise FileExistsError(f"{path!r} already exists; pass overwrite=True to replace it")
        shutil.rmtree(path)
    if chunk_frames is not None and chunk_frames < 1:
        raise ValueError("chunk_frames must be at least 1")
    os.makedirs(os.path.join(path, "xyz"))
    os.makedirs(os.path.join(path, "frames"))
    _save_npz(os.path.join(path, "topology.npz"),
              atom_names=topology.atom_names.astype(str),
              atom_elements=topology.atom_elements.astype(str),
              atom_residue=topology.atom_residue, residue_names=topology.residue_names.astype(str),
              residue_seqs=topology.residue_seqs, residue_chain=topology.residue_chain,
              chain_ids=topology.chain_ids.astype(str), bonds=topology.bonds)
    if annotations:
        _save_npz(os.path.join(path, "annotations.npz"),
                  **{k: np.asarray(v) for k, v in annotations.items()})
    meta = {"format": FORMAT, "version": FORMAT_VERSION, "n_frames": 0,
            "n_atoms": topology.n_atoms,
            "chunk_frames": int(chunk_frames or default_chunk_frames(topology.n_atoms)),
            "dtype": "float32", "units": {"length": "nm", "time": "ps", "angle": "degree"},
            "has_time": False, "has_cell": False, "has_weights": False,
            "provenance": dict(provenance or {})}
    with open(os.path.join(path, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    return StoredEnsemble(path, mode="a")


def open_store(path, mode: str = "r") -> StoredEnsemble:
    """Open a store lazily. ``mode="a"`` also allows ``append``."""
    return StoredEnsemble(path, mode)


def write_store(ens, path, chunk_frames: int | None = None, overwrite: bool = True) -> StoredEnsemble:
    """Write an in-memory or stored ensemble to a new store."""
    store = create_store(path, ens.topology, chunk_frames, ens.annotations, ens.provenance,
                         overwrite=overwrite)
    store.append(ens)
    return store


def convert_to_store(source, path, top=None, chunk_frames: int | None = None,
                     overwrite: bool = False) -> StoredEnsemble:
    """Copy a trajectory file into a store without loading it whole.

    PDB, XYZ and dynome archives are read natively; other formats are streamed through
    MDTraj's ``iterload`` (``pip install 'dynome[formats]'``).
    """
    from .io import _kind, _mdtraj, load
    kind = _kind(source)
    if kind in ("pdb", "xyz", "native"):
        return write_store(load(source, top=top), path, chunk_frames, overwrite)
    md = _mdtraj(source)
    if isinstance(top, (str, os.PathLike)):
        top = load(top).topology
    elif isinstance(top, (Ensemble, StoredEnsemble)):
        top = top.topology
    kwargs = {} if top is None else {"top": top.to_mdtraj()}
    store = None
    for piece in md.iterload(os.fspath(source), chunk=chunk_frames or 1000, **kwargs):
        ens = Ensemble.from_mdtraj(piece, provenance={
            "source": "file", "format": kind, "path": str(source), "reader": "mdtraj"})
        if store is None:
            store = create_store(path, ens.topology, chunk_frames, provenance=ens.provenance,
                                 overwrite=overwrite)
        store.append(ens)
    if store is None:
        raise ValueError(f"no frames found in {source}")
    return store
