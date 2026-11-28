"""Structure predictors as sources of dynome ensembles.

    import dynome_predict as dp
    ens = dp.predict_boltz("ENFSGGCVAGYMRTPDGRCKPTFYQLIT", n_samples=10)
    ens.annotations["plddt"]          # per-residue confidence, 0 to 100
"""
from .boltz import PredictError, predict_boltz, read_boltz_output, write_input

__version__ = "0.1.0"
__all__ = ["PredictError", "predict_boltz", "read_boltz_output", "write_input"]
