# dynome-sim

Molecular dynamics for [dynome](../../README.md) ensembles, run with
[OpenMM](https://openmm.org): system preparation, runners that write straight into a store,
and adaptive sampling seeded from any ensemble.

```bash
pip install dynome-sim               # add [adaptive] for adaptive sampling
pip install "openmm[cuda12]"         # on an NVIDIA GPU: without this OpenMM has no CUDA platform
```

A plain `pip install openmm` provides only the CPU and OpenCL platforms.
`dynome_sim.available_platforms()` lists what this machine has, and every run records the
platform it used in its provenance.

```python
import dynome as dn
import dynome_sim as ds

system, start = ds.prepare(dn.load("protein.pdb"), solvent="implicit")

# one run, written to disk as it goes
ds.run(system, start, n_steps=500_000, report_interval=5_000, minimize=True, store="run.dynome")

# one independent run per starting frame; each becomes its own member
ds.run_many(system, starts, n_steps=50_000, report_interval=500, store="swarm.dynome")

# rounds of short runs restarted from the least visited regions
data, history = ds.adaptive_sampling(system, starts, rounds=10, runs_per_round=8,
                                     n_steps=50_000, report_interval=500,
                                     features=["backbone_torsions"], store="adaptive.dynome")
```

The output is an ordinary dynome ensemble with time in picoseconds, one member per run and the
run settings in its provenance, so it goes directly into `dynome_kinetics.build_msm`.

- **Preparation.** `prepare` handles implicit solvent, explicit solvent (water box and ions)
  and vacuum with any OpenMM force field files, and can rebuild hydrogens. Several frames can
  be prepared at once for implicit solvent and vacuum, which is how emulator or predictor
  samples become starting points. Missing heavy atoms are not rebuilt.
- **Any system.** `SimSystem.from_openmm(topology, system)` wraps a system built another way:
  custom forces, a different force field, a machine-learned potential.
- **Seeds.** `seed` fixes velocities and thermostat noise. On OpenMM's Reference platform the
  same seed reproduces the same trajectory; faster platforms are not guaranteed to.
- **Failures.** A run that blows up raises an error naming the step and keeps the frames
  saved before it.

Adaptive sampling uses the "least counts" rule and needs `dynome-kinetics`.

## Predicted structures

`prepare` adds the terminal oxygen (OXT) that structure predictors leave out, and hydrogens,
so Boltz or AlphaFold models can be simulated directly. Other missing heavy atoms still need
completing first.

## Measured on a GPU

On an NVIDIA A40 (OpenMM 8.6.1, CUDA, 27 Nov 2026) the 28-residue peptide 2EQQ in GBn2 implicit
solvent (423 atoms) ran at about 2,170 ns/day: 8 runs of 2 ns each, written straight to a
store, took 638 s.
