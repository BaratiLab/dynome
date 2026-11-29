# Install

Dynome is not on PyPI yet. Until the first public release, install from the repository:

```bash
git clone https://github.com/BaratiLab/dynome.git
cd dynome
pip install -e .                        # core: needs only NumPy
pip install -e ".[formats]"             # adds XTC, DCD, HDF5, NetCDF through MDTraj
```

Plugins live in `plugins/` and install the same way:

```bash
pip install -e plugins/dynome-accel     # compiled RMSD (needs a C compiler)
pip install -e plugins/dynome-sim       # OpenMM; add "openmm[cuda12]" for NVIDIA GPUs
pip install -e plugins/dynome-kinetics
pip install -e plugins/dynome-predict   # Boltz-2 is installed separately
pip install -e plugins/dynome-emulate   # BioEmu-2 is installed separately
pip install -e plugins/dynome-view
pip install -e plugins/dynome-agents
```

Python 3.11 or newer. The GPU backend needs PyTorch with CUDA.

## Run the tests

```bash
pip install -e ".[test]"
pytest
```
