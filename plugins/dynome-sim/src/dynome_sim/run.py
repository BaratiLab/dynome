"""Run molecular dynamics and collect frames into an Ensemble or an on-disk store."""
from __future__ import annotations

import os

import numpy as np
import openmm
from openmm import app, unit

import dynome as dn

from .system import SimSystem, SimulationError


def _open_target(store, system: SimSystem, provenance):
    if store is None:
        return None
    if isinstance(store, dn.StoredEnsemble):
        if store.mode != "a":
            raise SimulationError("the store must be opened with mode='a' to receive frames")
        target = store
    elif os.path.exists(store):
        target = dn.open_store(store, mode="a")
    else:
        return dn.create_store(store, system.topology, provenance=provenance)
    if target.topology != system.topology:
        raise SimulationError("the store holds a different system than the one being simulated")
    return target


def combine(parts):
    """Concatenate ensembles frame-wise, keeping their member ids exactly as given."""
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    cat = lambda xs: None if any(x is None for x in xs) else np.concatenate(xs)
    return dn.Ensemble(np.concatenate([p.xyz for p in parts]), first.topology,
                       cat([p.time for p in parts]), cat([p.unitcell_lengths for p in parts]),
                       cat([p.unitcell_angles for p in parts]), None, first.annotations,
                       first.provenance, np.concatenate([p.members for p in parts]))


def _next_member(target, collected) -> int:
    if target is not None and target.n_frames:
        return int(target.members.max()) + 1
    return (max(int(c.members.max()) for c in collected) + 1) if collected else 0


def available_platforms() -> list:
    """Names of the OpenMM platforms usable here, fastest first (e.g. CUDA, OpenCL, CPU)."""
    platforms = [openmm.Platform.getPlatform(i) for i in range(openmm.Platform.getNumPlatforms())]
    return [p.getName() for p in sorted(platforms, key=lambda p: -p.getSpeed())]


def run(system: SimSystem, start, n_steps: int, report_interval: int = 1000, frame: int = 0,
        temperature: float = 300.0, timestep_fs: float = 2.0, friction_per_ps: float = 1.0,
        store=None, minimize: bool = False, equilibration_steps: int = 0, seed: int | None = None,
        platform: str | None = None, member: int | None = None, start_time_ps: float = 0.0,
        flush_frames: int = 100, pressure_bar: float | None = None):
    """Langevin dynamics from ``start[frame]``.

    A frame is saved every ``report_interval`` steps (the starting frame itself is not saved),
    so ``n_steps // report_interval`` frames are produced, with time in picoseconds counted
    from ``start_time_ps``. With ``store`` (a path or a store opened with ``mode="a"``) frames
    are appended to disk every ``flush_frames`` frames and the store is returned; otherwise an
    in-memory Ensemble is returned.

    ``minimize`` (``True`` for full convergence, or a maximum number of iterations) and
    ``equilibration_steps`` run before any frame is saved.
    ``pressure_bar`` adds a barostat (periodic systems only). ``seed`` fixes velocities and the
    thermostat's random numbers.
    """
    for name, value in (("n_steps", n_steps), ("report_interval", report_interval),
                        ("flush_frames", flush_frames)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise SimulationError(f"{name} must be a positive whole number, got {value!r}")
    if n_steps < report_interval:
        raise SimulationError(f"n_steps ({n_steps}) is shorter than report_interval "
                              f"({report_interval}); no frame would be saved")
    if temperature <= 0 or timestep_fs <= 0:
        raise SimulationError("temperature and timestep_fs must be positive")
    if start.n_atoms != system.n_atoms or start.topology != system.topology:
        raise SimulationError(
            f"the starting structure ({start.n_atoms} atoms) does not match the system "
            f"({system.n_atoms} atoms). Use the 'start' ensemble returned by prepare().")
    positions = np.asarray(start.xyz[frame], dtype=np.float64)
    if not np.isfinite(positions).all():
        raise SimulationError("the starting frame contains NaN or infinite coordinates")

    omm_system = system.system
    if pressure_bar is not None:
        if not system.periodic:
            raise SimulationError("a barostat needs a periodic system (explicit solvent)")
        omm_system = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(omm_system))
        omm_system.addForce(openmm.MonteCarloBarostat(pressure_bar * unit.bar,
                                                      temperature * unit.kelvin))
    integrator = openmm.LangevinMiddleIntegrator(
        temperature * unit.kelvin, friction_per_ps / unit.picosecond,
        timestep_fs * unit.femtosecond)
    if seed is not None:
        integrator.setRandomNumberSeed(int(seed))
    try:
        plat = None if platform is None else openmm.Platform.getPlatformByName(platform)
    except Exception as exc:
        names = [openmm.Platform.getPlatform(i).getName()
                 for i in range(openmm.Platform.getNumPlatforms())]
        raise SimulationError(f"OpenMM platform {platform!r} is not available here "
                              f"(available: {', '.join(names)})") from exc
    sim = (app.Simulation(system.omm_topology, omm_system, integrator) if plat is None
           else app.Simulation(system.omm_topology, omm_system, integrator, plat))
    if system.periodic and start.unitcell_lengths is not None:
        sim.context.setPeriodicBoxVectors(*(start.unitcell_vectors[frame].astype(np.float64)
                                            * unit.nanometer))
    sim.context.setPositions(positions * unit.nanometer)
    if minimize:
        sim.minimizeEnergy(maxIterations=0 if minimize is True else int(minimize))
    sim.context.setVelocitiesToTemperature(temperature * unit.kelvin,
                                           *(() if seed is None else (int(seed),)))
    if equilibration_steps:
        sim.step(int(equilibration_steps))

    provenance = {"source": "md", **system.description, "temperature_K": float(temperature),
                  "timestep_fs": float(timestep_fs), "friction_per_ps": float(friction_per_ps),
                  "report_interval": int(report_interval), "seed": seed,
                  "platform": sim.context.getPlatform().getName()}
    if pressure_bar is not None:
        provenance["pressure_bar"] = float(pressure_bar)
    target = _open_target(store, system, provenance)
    if member is None:
        member = _next_member(target, [])
    n_frames = n_steps // report_interval
    dt_ps = report_interval * timestep_fs / 1000.0
    kept = {"xyz": [], "time": [], "lengths": [], "angles": []}
    collected = []

    def flush():
        if not kept["xyz"]:
            return
        cell = ({"unitcell_lengths": np.array(kept["lengths"]),
                 "unitcell_angles": np.array(kept["angles"])} if system.periodic else {})
        block = dn.Ensemble(np.array(kept["xyz"]), system.topology, time=np.array(kept["time"]),
                            members=np.full(len(kept["xyz"]), member), provenance=provenance,
                            **cell)
        if target is None:
            collected.append(block)
        else:
            target.append(block.xyz, time=block.time, members=block.members, **cell)
        for values in kept.values():
            values.clear()

    for i in range(n_frames):
        sim.step(int(report_interval))
        state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
        xyz = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        if not np.isfinite(xyz).all():
            flush()
            raise SimulationError(
                f"the simulation became unstable (NaN coordinates) near step "
                f"{(i + 1) * report_interval}. Frames up to then were kept. Try minimize=True, "
                "a shorter timestep, or check the starting structure.")
        kept["xyz"].append(xyz)
        kept["time"].append(start_time_ps + (i + 1) * dt_ps)
        if system.periodic:
            box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
            lengths = np.linalg.norm(box, axis=1)
            cos = [box[1] @ box[2] / (lengths[1] * lengths[2]),
                   box[0] @ box[2] / (lengths[0] * lengths[2]),
                   box[0] @ box[1] / (lengths[0] * lengths[1])]
            kept["lengths"].append(lengths)
            kept["angles"].append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        if len(kept["xyz"]) >= flush_frames:
            flush()
    flush()
    if target is not None:
        return target
    return combine(collected)


def run_many(system: SimSystem, starts, n_steps: int, report_interval: int = 1000, frames=None,
             store=None, seed: int | None = 0, **run_options):
    """One independent run from each starting frame; each run becomes its own member.

    ``frames`` picks which frames of ``starts`` to use (default: all). Run ``k`` uses seed
    ``seed + k``. Returns the combined Ensemble, or the store when ``store`` is given.
    """
    frames = list(range(starts.n_frames)) if frames is None else [int(f) for f in frames]
    if not frames:
        raise SimulationError("no starting frames given")
    target = None
    if store is not None and (isinstance(store, dn.StoredEnsemble) or os.path.exists(store)):
        target = _open_target(store, system, None)
    parts = []
    first = _next_member(target, [])
    for k, f in enumerate(frames):
        out = run(system, starts, n_steps, report_interval, frame=f,
                  store=store if target is None else target,
                  seed=None if seed is None else seed + k, member=first + k, **run_options)
        if store is None:
            parts.append(out)
        else:
            target = out      # the first run creates the store, with the full run provenance
    if target is not None:
        return target
    return combine(parts)
