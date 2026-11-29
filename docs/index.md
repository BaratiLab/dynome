# Dynome

Analysis and simulation of molecular ensembles. Dynome keeps MDTraj's interface, so existing
scripts keep working, and uses one object for conformations from molecular dynamics,
generative emulators and structure predictors.

```python
import dynome as dn

ens = dn.load("protein.pdb")
ca = ens.topology.select("protein and name CA")
r = dn.rmsd(ens, ens, frame=0, atom_indices=ca)      # nm
sasa = dn.shrake_rupley(ens, mode="residue")          # nm^2
```

## Where to start

- [Install](install.md)
- [Quick start](quickstart.md): load, select, measure, save
- [Moving from MDTraj](from-mdtraj.md): what is covered and what differs
- [Ensembles](ensembles.md): weights, annotations, stores larger than memory
- [Plugins](plugins.md): simulation, Markov models, prediction, emulation, viewing, agents
- [Performance](performance.md): measured numbers against MDTraj
- [API reference](api/core.md)

## Status

Pre-release 0.4.0, MIT licence, from the Barati Farimani Lab at Carnegie Mellon University.
Not yet covered from MDTraj: secondary structure (DSSP), hydrogen bonds, chi angles and NMR
observables.
