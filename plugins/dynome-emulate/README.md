# dynome-emulate

Generative emulators as sources of [dynome](../../README.md) ensembles. BioEmu-2 (Microsoft
Research) is supported; it runs through the `bioemu2` command line, so it can live in its own
Python environment.

```bash
pip install dynome-emulate
# BioEmu-2 itself: see github.com/microsoft/bioemu2 (Linux, NVIDIA GPU)
```

```python
import dynome_emulate as de

ens = de.emulate_bioemu("NLYIQWLKDGGPSSGRPPPS", n_samples=64,
                        bioemu_command="/path/to/bioemu2-env/bin/bioemu2")
ens.time is None                    # independent equilibrium samples, not a trajectory
ens.annotations["physicality"]      # BioEmu's per-sample check
```

The samples are independent draws, so the ensemble has no time axis and equal weights. It can
be analysed like any other, or used as seeds for simulation
(`dynome_sim.prepare(ens, frames=range(ens.n_frames))`).

- **Rejected samples.** Frames that BioEmu's physicality check rejects are dropped by default;
  `drop_rejected=False` keeps them, labelled.
- **Complexes and ligands.** Pass several sequences as a list or `{chain: sequence}`, and
  ligands as SMILES strings; or pass your own BioEmu system file with `system=`.
- **Existing runs.** `read_bioemu_output(out_dir)` loads a `bioemu2 sample-equilibrium` run
  made elsewhere.
- **What leaves the machine.** BioEmu looks up a multiple sequence alignment on first use,
  which sends the sequences to a public server.

## Measured

On an NVIDIA A100 (28 Nov 2026), a 28-residue peptide: 20 samples took 237 s and 200 samples
278 s. About 230 s of each call is start-up; after that sampling ran at roughly 4 samples per
second. Peak GPU memory was about 5 GB. All samples passed BioEmu's physicality check, and
samples went straight into `dynome_sim.prepare` and CUDA runs. See
`docs/gpu-verification-2026-11-28.md`.
