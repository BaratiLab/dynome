"""Build OpenMM systems from dynome ensembles."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
import openmm
from openmm import app, unit

import dynome as dn


class SimulationError(RuntimeError):
    """A simulation could not be set up or went wrong; the message says what to do."""


def topology_from_openmm(omm_top) -> dn.Topology:
    atoms = list(omm_top.atoms())
    residues = list(omm_top.residues())
    chains = list(omm_top.chains())
    res_index = {r: i for i, r in enumerate(residues)}
    chain_index = {c: i for i, c in enumerate(chains)}
    atom_index = {a: i for i, a in enumerate(atoms)}

    def seq(res, fallback):
        try:
            return int(res.id)
        except (TypeError, ValueError):
            return fallback
    return dn.Topology(
        [a.name for a in atoms],
        [a.element.symbol if a.element is not None else "" for a in atoms],
        [res_index[a.residue] for a in atoms],
        [r.name for r in residues], [seq(r, i + 1) for i, r in enumerate(residues)],
        [chain_index[r.chain] for r in residues],
        [c.id or chr(ord("A") + i % 26) for i, c in enumerate(chains)],
        [(atom_index[b[0]], atom_index[b[1]]) for b in omm_top.bonds()],
    )


def _to_openmm(ens, frame: int):
    """OpenMM topology (with standard bonds) and positions for one frame, via PDB."""
    handle, path = tempfile.mkstemp(suffix=".pdb")
    os.close(handle)
    try:
        dn.Ensemble(ens.xyz[frame], ens.topology, unitcell_lengths=(
            None if ens.unitcell_lengths is None else ens.unitcell_lengths[frame]),
            unitcell_angles=(None if ens.unitcell_angles is None else ens.unitcell_angles[frame]),
        ).save(path)
        pdb = app.PDBFile(path)
    finally:
        os.remove(path)
    return pdb.topology, pdb.positions


def _add_terminal_oxygens(top, positions):
    """Add the second carboxylate oxygen (OXT) where a chain's last amino acid lacks it.

    Structure predictors usually write chains without OXT, and a force field then refuses the
    last residue. OXT is placed in the CA-C-O plane, mirroring O across the CA-C axis.
    Returns ``(topology, positions_nm, n_added)``.
    """
    pos = np.asarray(positions.value_in_unit(unit.nanometer), dtype=np.float64)
    need = {}
    for chain in top.chains():
        amino = [r for r in chain.residues() if {"N", "CA", "C"} <= {a.name for a in r.atoms()}]
        if not amino:
            continue
        atoms = {a.name: a for a in amino[-1].atoms()}
        if "OXT" in atoms or "O" not in atoms:
            continue
        ca, c, o = (pos[atoms[n].index] for n in ("CA", "C", "O"))
        axis = (c - ca) / np.linalg.norm(c - ca)
        v = (o - c) / np.linalg.norm(o - c)
        need[amino[-1]] = (atoms["C"], c + 0.125 * (2.0 * np.dot(v, axis) * axis - v))
    if not need:
        return top, pos, 0
    new, mapping, out = app.Topology(), {}, []
    new.setPeriodicBoxVectors(top.getPeriodicBoxVectors())
    oxygen = app.element.oxygen
    for chain in top.chains():
        new_chain = new.addChain(chain.id)
        for res in chain.residues():
            new_res = new.addResidue(res.name, new_chain, res.id, res.insertionCode)
            for atom in res.atoms():
                mapping[atom] = new.addAtom(atom.name, atom.element, new_res)
                out.append(pos[atom.index])
            if res in need:
                carbon, where = need[res]
                new.addBond(mapping[carbon], new.addAtom("OXT", oxygen, new_res))
                out.append(where)
    for a, b in top.bonds():
        new.addBond(mapping[a], mapping[b])
    return new, np.asarray(out), len(need)


@dataclass
class SimSystem:
    """An OpenMM system with the dynome topology of its particles."""
    omm_topology: object
    system: object
    topology: dn.Topology
    description: dict = field(default_factory=dict)

    @classmethod
    def from_openmm(cls, omm_topology, system, description=None) -> "SimSystem":
        """Wrap a system built any other way (custom forces, another force field, an ML potential)."""
        if system.getNumParticles() != omm_topology.getNumAtoms():
            raise SimulationError("the OpenMM system and topology have different particle counts")
        return cls(omm_topology, system, topology_from_openmm(omm_topology),
                   dict(description or {"forcefield": "custom"}))

    @property
    def n_atoms(self) -> int:
        return self.system.getNumParticles()

    @property
    def periodic(self) -> bool:
        return bool(self.system.usesPeriodicBoundaryConditions())

    def __repr__(self) -> str:
        return (f"<SimSystem: {self.n_atoms} atoms, "
                f"{'periodic' if self.periodic else 'non-periodic'}, {self.description}>")


_CONSTRAINTS = {None: None, "none": None, "hbonds": app.HBonds, "allbonds": app.AllBonds}


def prepare(structure, frames=0, forcefield=("amber14-all.xml",), solvent: str = "implicit",
            implicit_model: str = "implicit/gbn2.xml", water_model: str = "amber14/tip3p.xml",
            padding_nm: float = 1.0, ionic_strength_molar: float = 0.15,
            add_hydrogens="auto", ph: float = 7.0, constraints: str | None = "hbonds",
            hydrogen_mass_amu: float | None = None, cutoff_nm: float = 1.0,
            complete_termini: bool = True):
    """Parameterise a structure and return ``(SimSystem, start)``.

    ``start`` is an Ensemble of the prepared starting frames; it has more atoms than the input
    when hydrogens or solvent were added, and its atoms match the returned system.

    ``solvent`` is ``"implicit"`` (generalised Born), ``"explicit"`` (a water box with ions) or
    ``"vacuum"``. ``frames`` is one frame index or a list of them (for example emulator samples
    to seed runs from); several frames are supported for implicit solvent and vacuum only,
    because separately solvated frames would have different atom counts.

    ``add_hydrogens="auto"`` adds hydrogens only if the structure has none.
    ``complete_termini`` adds the terminal oxygen (OXT) to chains that end without one, as
    predicted structures usually do. Other missing heavy atoms are not rebuilt: complete the
    structure first (for example with PDBFixer).
    """
    if solvent not in ("implicit", "explicit", "vacuum"):
        raise SimulationError("solvent must be 'implicit', 'explicit' or 'vacuum'")
    if constraints not in _CONSTRAINTS:
        raise SimulationError("constraints must be None, 'hbonds' or 'allbonds'")
    frame_list = [frames] if isinstance(frames, (int, np.integer)) else list(frames)
    if not frame_list:
        raise SimulationError("no frames given")
    if solvent == "explicit" and len(frame_list) > 1:
        raise SimulationError(
            "explicit solvent is prepared for one frame at a time: solvating several frames "
            "separately gives each a different number of waters")
    files = list(forcefield)
    if solvent == "implicit":
        files.append(implicit_model)
    elif solvent == "explicit":
        files.append(water_model)
    try:
        ff = app.ForceField(*files)
    except Exception as exc:
        raise SimulationError(f"could not load force field files {files}: {exc}") from exc
    if add_hydrogens == "auto":
        add_hydrogens = not bool(structure.topology.is_hydrogen.any())

    prepared, omm_top = [], None
    for f in frame_list:
        top, pos = _to_openmm(structure, range(structure.n_frames)[f])
        if complete_termini:
            top, pos_nm, added = _add_terminal_oxygens(top, pos)
            if added:
                pos = pos_nm * unit.nanometer
        modeller = app.Modeller(top, pos)
        try:
            if add_hydrogens:
                existing = [a for a in modeller.topology.atoms()
                            if a.element is not None and a.element.symbol == "H"]
                modeller.delete(existing)
                modeller.addHydrogens(ff, pH=ph)
            if solvent == "explicit":
                modeller.addSolvent(ff, padding=padding_nm * unit.nanometer,
                                    ionicStrength=ionic_strength_molar * unit.molar)
        except ValueError as exc:
            raise SimulationError(_template_help(exc)) from exc
        if omm_top is None:
            omm_top = modeller.topology
        elif topology_from_openmm(modeller.topology) != topology_from_openmm(omm_top):
            raise SimulationError(f"frame {f} prepared to a different set of atoms than frame "
                                  f"{frame_list[0]}; prepare them separately")
        prepared.append(np.asarray(modeller.positions.value_in_unit(unit.nanometer)))

    kwargs = {"constraints": _CONSTRAINTS[constraints]}
    if hydrogen_mass_amu:
        kwargs["hydrogenMass"] = hydrogen_mass_amu * unit.amu
    if solvent == "explicit":
        kwargs.update(nonbondedMethod=app.PME, nonbondedCutoff=cutoff_nm * unit.nanometer)
    else:
        kwargs.update(nonbondedMethod=app.NoCutoff)
    try:
        system = ff.createSystem(omm_top, **kwargs)
    except ValueError as exc:
        raise SimulationError(_template_help(exc)) from exc

    topology = topology_from_openmm(omm_top)
    cell = {}
    if solvent == "explicit":
        vectors = np.asarray(omm_top.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
        cell = {"unitcell_lengths": np.linalg.norm(vectors, axis=1),
                "unitcell_angles": [90.0, 90.0, 90.0]}
    description = {"engine": "openmm", "openmm_version": openmm.__version__,
                   "forcefield": files, "solvent": solvent, "constraints": constraints or "none"}
    start = dn.Ensemble(np.asarray(prepared), topology, provenance={
        "source": "prepared", **description}, **cell)
    return SimSystem(omm_top, system, topology, description), start


def _template_help(exc) -> str:
    text = str(exc)
    if "No template found" in text or "template" in text.lower():
        return (f"OpenMM could not match a residue to the force field: {text}. Common causes: "
                "missing heavy atoms (complete the structure first, for example with PDBFixer), "
                "a non-standard residue or ligand (needs its own parameters), or hydrogens "
                "with unusual names (try add_hydrogens=True to rebuild them).")
    return f"OpenMM could not prepare the structure: {text}"
