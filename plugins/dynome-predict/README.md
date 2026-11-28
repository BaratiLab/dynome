# dynome-predict

Structure predictors as sources of [dynome](../../README.md) ensembles. Boltz-2 is supported;
it runs through the `boltz` command line, so it can live in its own Python environment.

```bash
pip install dynome-predict
pip install boltz            # in the same or a separate environment
```

```python
import dynome_predict as dp

ens = dp.predict_boltz("ENFSGGCVAGYMRTPDGRCKPTFYQLIT", n_samples=10,
                       boltz_command="/path/to/boltz-env/bin/boltz")
ens.n_frames                        # 10 diffusion samples, best-ranked first
ens.annotations["plddt"]            # per-residue confidence, 0 to 100
ens.annotations["confidence_score"] # per sample
```

The result is an ordinary ensemble with no time axis, so it can be analysed, viewed coloured by
confidence (`dynome_view.view(ens, color="plddt")`), or prepared as starting points for
simulation (`dynome_sim.prepare(ens, frames=range(ens.n_frames))`).

- **MSA.** `msa="server"` (the default) sends the sequences to the public ColabFold server.
  `msa="none"` runs single-sequence mode: nothing leaves the machine, accuracy is lower.
  A dict of chain id to `.a3m` path uses your own alignments.
- **Complexes and ligands.** Pass several sequences as a list or `{chain: sequence}`, and
  ligands as SMILES strings.
- **Existing runs.** `read_boltz_output(out_dir)` loads a `boltz predict` run made elsewhere
  (PDB output format).

Checked against real Boltz-2 on an NVIDIA A40 (27 Nov 2026): five samples of a 28-residue
peptide in single-sequence mode took 60 s including model loading, and went straight into
`dynome_sim.prepare` and a CUDA run. If Boltz's optional `cuequivariance` kernels are not
installed, the adapter reruns with `--no_kernels` by itself.

AlphaFold 3 is not supported yet: its weights are released under restricted terms, and dynome
has no mmCIF reader yet for its output.
