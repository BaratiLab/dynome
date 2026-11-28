# GPU verification, 27 November 2026

One RunPod pod, NVIDIA A40 (48 GB), PyTorch 2.8.0 + CUDA 12.9, OpenMM 8.6.1, Boltz-2.
Everything below was measured there; nothing is estimated.

## Kernels: NumPy vs PyTorch on the GPU vs MDTraj

| Case | Dynome NumPy | Dynome GPU | MDTraj (CPU) | GPU agrees with NumPy |
|---|---|---|---|---|
| RMSD, 20,000 frames x 423 atoms | 212.7 ms | 217.5 ms | 5.3 ms | yes (3e-8 nm) |
| Distances, 20,000 frames x 5,000 pairs | 737.5 ms | 401.3 ms | 438.9 ms | yes (5e-7 nm) |
| Surface area, 5 frames x 423 atoms | 1,900 ms | 12.7 ms | 89.4 ms | yes |
| Surface area, 2 frames x 11,421 atoms | 19,126 ms | 155 ms | not run | yes (0.0013 nm^2) |

Peak GPU memory 4.6 GB. `set_backend("auto")` picked the GPU.

What this says:
- Surface area on the GPU is about 7x faster than MDTraj and 120-150x faster than Dynome's NumPy.
- Distances on the GPU are level with MDTraj.
- RMSD is the weak spot: MDTraj's hand-vectorised C is 40x faster than Dynome on either
  backend, and the GPU gives no gain at this size. RMSD needs a compiled kernel.
- Dynome's NumPy surface area is 21x slower than MDTraj. Without a GPU, use MDTraj's for now.

## Simulation and Markov model

2EQQ (28 residues, 423 atoms with hydrogens), amber14 + GBn2 implicit solvent, CUDA.
8 runs x 2 ns from 8 NMR models, a frame every 2 ps, written to a store.

- 16 ns in 638 s: 2,166 ns/day. 8,000 frames, 40.8 MB on disk, all finite.
- CA RMSD to the start: mean 0.49 nm, max 0.755 nm.
- MSM (backbone torsions, 108 features, 29 tICA dimensions, 100 clusters, lag 50 ps) built in 0.6 s.

The model is a check that the pipeline runs end to end, not a result about the peptide:
only 11.6 % of the frames fall in the largest connected set (8 states), because eight 2 ns
runs from different starting models barely visit each other's states. Its timescales
(185 ps, 73 ps) still rise with lag (141 -> 269 ps from lag 10 to 100 ps), so it is not converged.

Installation note: `pip install openmm` has no CUDA platform; `pip install "openmm[cuda12]"` does.

## Boltz-2 through dynome-predict

`predict_boltz("ENFSGGCVAGYMRTPDGRCKPTFYQLIT", n_samples=5, msa="none")`: 60 s including model
loading. The output layout matched what the adapter expected. 5 samples, 216 heavy atoms,
pLDDT 52.6-86.5 (mean 73.6), confidence 0.69-0.71, pTM 0.53-0.60. Samples differ from the
top one by 0.16-0.60 nm CA RMSD; the closest sample-to-NMR-model CA RMSD is 0.30 nm
(single-sequence mode, so modest accuracy is expected).

All five samples then went through `dynome_sim.prepare` and short CUDA runs (50 frames, finite).

Three things the real run found, all fixed:
- Boltz-2 fails without the optional `cuequivariance` package unless `--no_kernels` is passed.
  The adapter now retries with it.
- Predicted chains have no terminal OXT, so the force field rejected the last residue.
  `prepare` now adds it.
- `run_many` did not record the platform in a store's provenance. Fixed.

## Not done

BioEmu-2 was not run: it needs an 80 GB GPU.
