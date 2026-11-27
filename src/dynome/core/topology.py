"""Array-backed molecular topology with MDTraj-style atom, residue and chain views."""
from __future__ import annotations

import itertools
import numpy as np

from .elements import Element, mass as _mass

PROTEIN_RESIDUES = frozenset("""
ACE AIB ALA ARG ASH ASN ASP ASX BMT CSD CYM CYS CYX FOR GLH GLN GLU GLX GLY HID HIE HIP HIS HSD
HSE HSP HYP ILE IVA LEU LYN LYS MET MLE MSE NH2 NLE NME NVA PHE PPN PRO PVL SAR SER THR TRP TYR
VAL SEC PYL UNK
""".split())
WATER_RESIDUES = frozenset("H2O HHO OHH HOH OH2 SOL WAT TIP TIP2 TIP3 TIP4".split())
NUCLEIC_RESIDUES = frozenset("A G C U T DA DG DC DT DU RA RG RC RU I DI".split())
BACKBONE_NAMES = frozenset(["N", "CA", "C", "O"])
# Protein atoms that are not side chain: the backbone plus its amide and alpha hydrogens.
NOT_SIDECHAIN_NAMES = frozenset(["N", "CA", "C", "O", "H", "HA"])
ONE_LETTER = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "HID": "H",
    "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H", "CYX": "C", "ASH": "D",
    "GLH": "E", "LYN": "K", "MSE": "M", "SEC": "U", "PYL": "O",
}


class Atom:
    __slots__ = ("_top", "index")

    def __init__(self, top: "Topology", index: int):
        self._top, self.index = top, int(index)

    @property
    def name(self) -> str:
        return str(self._top.atom_names[self.index])

    @property
    def element(self) -> Element:
        return Element.get(str(self._top.atom_elements[self.index]))

    @property
    def residue(self) -> "Residue":
        return Residue(self._top, self._top.atom_residue[self.index])

    @property
    def is_backbone(self) -> bool:
        return bool(self._top.is_backbone[self.index])

    @property
    def is_sidechain(self) -> bool:
        return bool(self._top.is_sidechain[self.index])

    @property
    def n_bonds(self) -> int:
        return int(self._top.n_bonds_per_atom[self.index])

    def __repr__(self) -> str:
        return f"{self.residue}-{self.name}"

    def __eq__(self, other) -> bool:
        return isinstance(other, Atom) and other._top is self._top and other.index == self.index

    def __hash__(self) -> int:
        return hash((id(self._top), "a", self.index))


class Residue:
    __slots__ = ("_top", "index")

    def __init__(self, top: "Topology", index: int):
        self._top, self.index = top, int(index)

    @property
    def name(self) -> str:
        return str(self._top.residue_names[self.index])

    @property
    def resSeq(self) -> int:
        return int(self._top.residue_seqs[self.index])

    @property
    def code(self) -> str | None:
        return ONE_LETTER.get(self.name)

    @property
    def chain(self) -> "Chain":
        return Chain(self._top, self._top.residue_chain[self.index])

    @property
    def atom_indices(self) -> np.ndarray:
        s = self._top.residue_starts
        return np.arange(s[self.index], s[self.index + 1])

    @property
    def atoms(self):
        return (Atom(self._top, i) for i in self.atom_indices)

    @property
    def n_atoms(self) -> int:
        s = self._top.residue_starts
        return int(s[self.index + 1] - s[self.index])

    def atom(self, name_or_index) -> Atom:
        idx = self.atom_indices
        if isinstance(name_or_index, str):
            hits = idx[self._top.atom_names[idx] == name_or_index]
            if len(hits) != 1:
                raise KeyError(f"{len(hits)} atoms named {name_or_index!r} in {self}")
            return Atom(self._top, hits[0])
        return Atom(self._top, idx[name_or_index])

    @property
    def is_protein(self) -> bool:
        return self.name in PROTEIN_RESIDUES

    @property
    def is_water(self) -> bool:
        return self.name in WATER_RESIDUES

    @property
    def is_nucleic(self) -> bool:
        return self.name in NUCLEIC_RESIDUES

    def __repr__(self) -> str:
        return f"{self.name}{self.resSeq}"

    def __eq__(self, other) -> bool:
        return isinstance(other, Residue) and other._top is self._top and other.index == self.index

    def __hash__(self) -> int:
        return hash((id(self._top), "r", self.index))


class Chain:
    __slots__ = ("_top", "index")

    def __init__(self, top: "Topology", index: int):
        self._top, self.index = top, int(index)

    @property
    def chain_id(self) -> str:
        return str(self._top.chain_ids[self.index])

    @property
    def residues(self):
        return (Residue(self._top, i) for i in np.flatnonzero(self._top.residue_chain == self.index))

    @property
    def n_residues(self) -> int:
        return int(np.count_nonzero(self._top.residue_chain == self.index))

    @property
    def atoms(self):
        return itertools.chain.from_iterable(r.atoms for r in self.residues)

    @property
    def n_atoms(self) -> int:
        return int(np.count_nonzero(self._top.residue_chain[self._top.atom_residue] == self.index))

    def residue(self, i: int) -> Residue:
        return Residue(self._top, np.flatnonzero(self._top.residue_chain == self.index)[i])

    def __repr__(self) -> str:
        return f"Chain({self.index})"


class Topology:
    """Atoms grouped into residues grouped into chains, stored as flat NumPy arrays.

    Atoms of one residue are contiguous, and residues of one chain are contiguous.
    """

    def __init__(self, atom_names, atom_elements, atom_residue, residue_names, residue_seqs,
                 residue_chain, chain_ids=None, bonds=None):
        self.atom_names = np.asarray(atom_names, dtype=object)
        self.atom_elements = np.asarray(atom_elements, dtype=object)
        self.atom_residue = np.asarray(atom_residue, dtype=np.int64)
        self.residue_names = np.asarray(residue_names, dtype=object)
        self.residue_seqs = np.asarray(residue_seqs, dtype=np.int64)
        self.residue_chain = np.asarray(residue_chain, dtype=np.int64)
        n_chains = int(self.residue_chain.max()) + 1 if len(self.residue_chain) else 0
        if chain_ids is None:
            chain_ids = [chr(ord("A") + i % 26) for i in range(n_chains)]
        self.chain_ids = np.asarray(chain_ids, dtype=object)
        self.bonds = (np.zeros((0, 2), dtype=np.int64) if bonds is None
                      else np.asarray(bonds, dtype=np.int64).reshape(-1, 2))
        if len(self.atom_residue) and np.any(np.diff(self.atom_residue) < 0):
            raise ValueError("atoms of a residue must be contiguous and residues in order")
        self._cache: dict = {}

    # -- sizes ------------------------------------------------------------------------------
    @property
    def n_atoms(self) -> int:
        return len(self.atom_names)

    @property
    def n_residues(self) -> int:
        return len(self.residue_names)

    @property
    def n_chains(self) -> int:
        return len(self.chain_ids)

    @property
    def n_bonds(self) -> int:
        return len(self.bonds)

    # -- derived per-atom arrays (cached) ------------------------------------------------------
    def _cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def residue_starts(self) -> np.ndarray:
        return self._cached("starts", lambda: np.searchsorted(
            self.atom_residue, np.arange(self.n_residues + 1)))

    @property
    def atom_resnames(self) -> np.ndarray:
        return self.residue_names[self.atom_residue]

    @property
    def atom_chain(self) -> np.ndarray:
        return self.residue_chain[self.atom_residue]

    @property
    def masses(self) -> np.ndarray:
        return self._cached("masses", lambda: np.array(
            [_mass(str(e)) for e in self.atom_elements], dtype=np.float64))

    def _res_flag(self, names) -> np.ndarray:
        return np.array([n in names for n in self.residue_names], dtype=bool)[self.atom_residue] \
            if self.n_atoms else np.zeros(0, dtype=bool)

    @property
    def is_protein(self) -> np.ndarray:
        return self._cached("protein", lambda: self._res_flag(PROTEIN_RESIDUES))

    @property
    def is_water(self) -> np.ndarray:
        return self._cached("water", lambda: self._res_flag(WATER_RESIDUES))

    @property
    def is_nucleic(self) -> np.ndarray:
        return self._cached("nucleic", lambda: self._res_flag(NUCLEIC_RESIDUES))

    @property
    def is_backbone(self) -> np.ndarray:
        return self._cached("backbone", lambda: self.is_protein & np.array(
            [n in BACKBONE_NAMES for n in self.atom_names], dtype=bool))

    @property
    def is_sidechain(self) -> np.ndarray:
        return self._cached("sidechain", lambda: self.is_protein & ~np.array(
            [n in NOT_SIDECHAIN_NAMES for n in self.atom_names], dtype=bool))

    @property
    def is_hydrogen(self) -> np.ndarray:
        return self._cached("hydrogen", lambda: np.array(
            [e in ("H", "D") for e in self.atom_elements], dtype=bool))

    @property
    def n_bonds_per_atom(self) -> np.ndarray:
        return self._cached("nbonds", lambda: np.bincount(
            self.bonds.ravel(), minlength=self.n_atoms))

    # -- views ---------------------------------------------------------------------------------
    @property
    def atoms(self):
        return (Atom(self, i) for i in range(self.n_atoms))

    @property
    def residues(self):
        return (Residue(self, i) for i in range(self.n_residues))

    @property
    def chains(self):
        return (Chain(self, i) for i in range(self.n_chains))

    def atom(self, i: int) -> Atom:
        return Atom(self, range(self.n_atoms)[i])

    def residue(self, i: int) -> Residue:
        return Residue(self, range(self.n_residues)[i])

    def chain(self, i: int) -> Chain:
        return Chain(self, range(self.n_chains)[i])

    # -- queries -------------------------------------------------------------------------------
    def select(self, selection: str) -> np.ndarray:
        """Atom indices matching an MDTraj-style selection string, e.g. ``"name CA and resid 0 to 9"``."""
        from .selection import select
        return select(self, selection)

    def select_pairs(self, selection1, selection2) -> np.ndarray:
        """Unique atom pairs (i < j) with one atom from each selection."""
        a = self.select(selection1) if isinstance(selection1, str) else np.asarray(selection1)
        b = self.select(selection2) if isinstance(selection2, str) else np.asarray(selection2)
        ii, jj = np.meshgrid(a, b, indexing="ij")
        pairs = np.stack([ii.ravel(), jj.ravel()], axis=1)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        return pairs.astype(np.int64).reshape(-1, 2)

    def subset(self, atom_indices) -> "Topology":
        """A new topology holding only the given atoms, in the order given (must be increasing)."""
        idx = np.asarray(atom_indices, dtype=np.int64)
        if len(idx) and np.any(np.diff(idx) <= 0):
            raise ValueError("atom_indices must be strictly increasing")
        old_res = self.atom_residue[idx]
        kept_res, new_res = np.unique(old_res, return_inverse=True)
        old_chain = self.residue_chain[kept_res]
        kept_chain, new_chain = np.unique(old_chain, return_inverse=True)
        remap = -np.ones(self.n_atoms, dtype=np.int64)
        remap[idx] = np.arange(len(idx))
        bonds = remap[self.bonds] if len(self.bonds) else self.bonds
        bonds = bonds[(bonds >= 0).all(axis=1)] if len(bonds) else bonds
        return Topology(self.atom_names[idx], self.atom_elements[idx], new_res,
                        self.residue_names[kept_res], self.residue_seqs[kept_res], new_chain,
                        self.chain_ids[kept_chain], bonds)

    def join(self, other: "Topology") -> "Topology":
        """This topology followed by ``other`` (atoms, residues and chains appended)."""
        return Topology(
            np.concatenate([self.atom_names, other.atom_names]),
            np.concatenate([self.atom_elements, other.atom_elements]),
            np.concatenate([self.atom_residue, other.atom_residue + self.n_residues]),
            np.concatenate([self.residue_names, other.residue_names]),
            np.concatenate([self.residue_seqs, other.residue_seqs]),
            np.concatenate([self.residue_chain, other.residue_chain + self.n_chains]),
            np.concatenate([self.chain_ids, other.chain_ids]),
            np.concatenate([self.bonds, other.bonds + self.n_atoms]),
        )

    def copy(self) -> "Topology":
        return Topology(self.atom_names.copy(), self.atom_elements.copy(), self.atom_residue.copy(),
                        self.residue_names.copy(), self.residue_seqs.copy(),
                        self.residue_chain.copy(), self.chain_ids.copy(), self.bonds.copy())

    def __eq__(self, other) -> bool:
        return (isinstance(other, Topology) and self.n_atoms == other.n_atoms
                and np.array_equal(self.atom_names, other.atom_names)
                and np.array_equal(self.atom_elements, other.atom_elements)
                and np.array_equal(self.atom_residue, other.atom_residue)
                and np.array_equal(self.residue_names, other.residue_names)
                and np.array_equal(self.residue_seqs, other.residue_seqs)
                and np.array_equal(self.residue_chain, other.residue_chain))

    __hash__ = None

    def __repr__(self) -> str:
        return (f"<dynome.Topology with {self.n_chains} chains, {self.n_residues} residues, "
                f"{self.n_atoms} atoms, {self.n_bonds} bonds>")

    # -- interop -------------------------------------------------------------------------------
    @classmethod
    def from_mdtraj(cls, top) -> "Topology":
        atoms = list(top.atoms)
        residues = list(top.residues)
        return cls(
            [a.name for a in atoms],
            [a.element.symbol if a.element is not None else "" for a in atoms],
            [a.residue.index for a in atoms],
            [r.name for r in residues], [r.resSeq for r in residues],
            [r.chain.index for r in residues],
            [getattr(c, "chain_id", None) or chr(ord("A") + c.index % 26) for c in top.chains],
            [(b[0].index, b[1].index) for b in top.bonds],
        )

    def to_mdtraj(self):
        import mdtraj
        from mdtraj.core import element as mel
        top = mdtraj.Topology()
        chains = [top.add_chain() for _ in range(self.n_chains)]
        residues = [top.add_residue(str(self.residue_names[i]), chains[self.residue_chain[i]],
                                    resSeq=int(self.residue_seqs[i]))
                    for i in range(self.n_residues)]
        atoms = []
        for i in range(self.n_atoms):
            sym = str(self.atom_elements[i])
            try:
                el = mel.Element.getBySymbol(sym)
            except KeyError:
                el = mel.virtual
            atoms.append(top.add_atom(str(self.atom_names[i]), el, residues[self.atom_residue[i]]))
        for i, j in self.bonds:
            top.add_bond(atoms[i], atoms[j])
        return top
