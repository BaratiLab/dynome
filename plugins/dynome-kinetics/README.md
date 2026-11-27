# dynome-kinetics

Kinetics for [dynome](../../README.md) ensembles: features, tICA, clustering, Markov state
models and their validation. The estimators come from
[deeptime](https://deeptime-ml.github.io); this package connects them to dynome's `Ensemble`.

```bash
pip install dynome-kinetics
```

```python
import dynome as dn
import dynome_kinetics as dk

ens = dn.open_store("sim.dynome")              # or any time-ordered Ensemble
model = dk.build_msm(ens, lag=50)              # lag in frames
print(model.summary())

model.timescales(3)                            # picoseconds, slowest first
model.implied_timescales([10, 25, 50, 100])    # should level off with lag
model.ck_test(n_sets=3)["max_error"]           # Chapman-Kolmogorov test
model.metastable(3)["populations"]             # PCCA+ coarse graining

weights = model.frame_weights()                # equilibrium weight of every frame
ens_eq = model.reweight(ens.load())            # an Ensemble whose averages are at equilibrium
```

What it takes care of:

- **Independent trajectories.** Frames with different `members` values are separate
  trajectories. No transition is counted across the boundary between two of them.
- **Time.** The ensemble must have a time axis with one fixed frame spacing. Emulator or
  predictor samples, which have no time order, are refused with an explanation.
- **Units.** Lags are given in frames; timescales come back in picoseconds.
- **Disconnected states.** The model is estimated on the connected set of states that holds
  the most data; `model.active_fraction` reports how much of the data that covers, and frames
  outside it get zero weight.

Features: `"backbone_torsions"` (default), `"ca_distances"`, `"contacts"`,
`("dihedrals", quartets)`, `("distances", pairs)` or any function of the ensemble.

The feature matrix is held in memory even when the coordinates are on disk.
