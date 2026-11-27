"""Markov state models from dynome ensembles, built on deeptime's estimators."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from deeptime.clustering import KMeans
from deeptime.decomposition import TICA
from deeptime.markov import TransitionCountEstimator
from deeptime.markov.msm import MaximumLikelihoodMSM

from .features import FeatureSet, KineticsError, featurize


def _check_lag(fs: FeatureSet, lag: int, what: str):
    if not isinstance(lag, (int, np.integer)) or lag < 1:
        raise KineticsError(f"{what} must be a positive whole number of frames, got {lag!r}")
    longest = max(len(d) for d in fs.data)
    if lag >= longest:
        raise KineticsError(
            f"{what} of {lag} frames is not shorter than the longest trajectory ({longest} "
            "frames); no transition can be counted")


def fit_tica(fs: FeatureSet, lag: int, dim: int | None = None, var_cutoff: float = 0.95):
    """Time-lagged independent component analysis. Returns a deeptime model with ``transform``."""
    _check_lag(fs, lag, "the tICA lag")
    usable = [d for d in fs.data if len(d) > lag]
    est = TICA(lagtime=int(lag), dim=dim, var_cutoff=None if dim is not None else var_cutoff)
    return est.fit_fetch(usable)


def fit_clusters(projected: list, n_clusters: int, seed: int = 0):
    """k-means on the projected trajectories. Returns a deeptime clustering model."""
    data = np.concatenate(projected)
    n_distinct = len(np.unique(data.round(12), axis=0))
    if n_clusters > n_distinct:
        raise KineticsError(f"asked for {n_clusters} clusters but there are only {n_distinct} "
                            "distinct frames")
    return KMeans(n_clusters=int(n_clusters), init_strategy="kmeans++", fixed_seed=int(seed),
                  max_iter=200).fit_fetch(data)


def fit_msm(dtrajs: list, lag: int, reversible: bool = True):
    """Maximum-likelihood MSM on the connected set of states that holds the most data.

    States are connected when each can be reached from the other. When the data splits into
    several such sets, the one with the most transition counts is kept (not the one with the
    most states), so the model describes as many frames as possible.
    """
    usable = [np.asarray(d) for d in dtrajs if len(d) > lag]
    if not usable:
        raise KineticsError(f"no trajectory is longer than the lag of {lag} frames")
    counts = TransitionCountEstimator(lagtime=int(lag), count_mode="sliding").fit_fetch(usable)
    kept = counts.submodel_largest(directed=True, sort_by_population=True)
    return MaximumLikelihoodMSM(reversible=reversible, lagtime=int(lag)).fit_fetch(kept)


@dataclass
class KineticModel:
    """A fitted pipeline: features -> tICA -> clusters -> Markov state model."""
    features: FeatureSet
    tica: object
    clustering: object
    msm: object
    dtrajs: list
    lag: int
    reversible: bool

    # -- basic properties ------------------------------------------------------------------
    @property
    def dt_ps(self) -> float:
        return self.features.dt_ps

    @property
    def lag_time_ps(self) -> float:
        return self.lag * self.dt_ps

    @property
    def n_clusters(self) -> int:
        return int(self.clustering.n_clusters)

    @property
    def active_states(self) -> np.ndarray:
        """Cluster indices kept in the MSM (the largest connected set)."""
        return np.asarray(self.msm.count_model.state_symbols)

    @property
    def n_states(self) -> int:
        return int(self.msm.n_states)

    @property
    def transition_matrix(self) -> np.ndarray:
        return np.asarray(self.msm.transition_matrix)

    @property
    def stationary_distribution(self) -> np.ndarray:
        return np.asarray(self.msm.stationary_distribution)

    def timescales(self, k: int | None = None) -> np.ndarray:
        """Implied relaxation timescales in picoseconds, slowest first."""
        if self.n_states < 2:
            return np.zeros(0)
        return np.asarray(self.msm.timescales(k)) * self.dt_ps

    @property
    def active_fraction(self) -> float:
        """Fraction of frames that fall in the active set."""
        flat = np.concatenate(self.dtrajs)
        return float(np.isin(flat, self.active_states).mean())

    # -- applying the model ----------------------------------------------------------------
    def transform(self, ens) -> list:
        """tICA coordinates of another ensemble, one array per trajectory."""
        fs = featurize(ens, self.features.spec)
        if fs.labels != self.features.labels:
            raise KineticsError("this ensemble yields different features than the model was fit on")
        return [self.tica.transform(d) for d in fs.data]

    def assign(self, ens) -> list:
        """Cluster index of each frame of another ensemble, one array per trajectory."""
        return [self.clustering.transform(p) for p in self.transform(ens)]

    def frame_weights(self) -> np.ndarray:
        """Equilibrium weight of every training frame, in the source ensemble's frame order.

        Each active state's stationary probability is shared equally among its frames. Frames
        outside the active set get zero. The weights sum to 1.
        """
        n = sum(len(f) for f in self.features.frames)
        flat = np.concatenate(self.dtrajs)
        order = np.concatenate(self.features.frames)
        pi = np.zeros(self.n_clusters)
        pi[self.active_states] = self.stationary_distribution
        counts = np.bincount(flat, minlength=self.n_clusters)
        per_frame = np.divide(pi, counts, out=np.zeros_like(pi), where=counts > 0)
        weights = np.zeros(n)
        weights[order] = per_frame[flat]
        return weights / weights.sum()

    def reweight(self, ens):
        """Set an in-memory ensemble's weights to the model's equilibrium weights; returns it."""
        w = self.frame_weights()
        if len(w) != ens.n_frames:
            raise KineticsError("reweight needs the ensemble the model was built from")
        if getattr(ens, "is_lazy", False):
            raise KineticsError("a stored ensemble is not modified; use frame_weights() instead")
        ens.weights = w
        return ens

    # -- coarse graining and validation ----------------------------------------------------
    def metastable(self, n_sets: int) -> dict:
        """PCCA+ coarse graining into ``n_sets`` metastable sets.

        Returns populations, each active state's set and the coarse transition matrix.
        """
        if not self.reversible:
            raise KineticsError("metastable sets need a reversible model")
        if not 2 <= n_sets <= self.n_states:
            raise KineticsError(f"n_sets must be between 2 and {self.n_states}")
        pcca = self.msm.pcca(n_sets)
        return {
            "populations": np.asarray(pcca.coarse_grained_stationary_probability),
            "assignments": np.asarray(pcca.assignments),
            "memberships": np.asarray(pcca.memberships),
            "transition_matrix": np.asarray(pcca.coarse_grained_transition_matrix),
        }

    def implied_timescales(self, lags, k: int = 3) -> np.ndarray:
        """Slowest ``k`` timescales (ps) re-estimated at each lag; shape (len(lags), k).

        Timescales that level off with increasing lag indicate the model is Markovian there.
        Entries are NaN where a lag leaves fewer than ``k + 1`` connected states.
        """
        out = np.full((len(lags), k), np.nan)
        for row, lag in enumerate(lags):
            _check_lag(self.features, int(lag), "each lag")
            ts = np.asarray(fit_msm(self.dtrajs, int(lag), self.reversible).timescales(k))
            out[row, :len(ts)] = ts * self.dt_ps
        return out

    def ck_test(self, n_sets: int = 2, multiples=(1, 2, 3, 4, 5)) -> dict:
        """Chapman-Kolmogorov test between metastable sets.

        Compares the model's prediction T(lag)^n with models estimated directly at n x lag.
        ``max_error`` is the largest absolute difference in any set-to-set probability.
        """
        models = []
        for m in multiples:
            _check_lag(self.features, self.lag * int(m), "each tested lag")
            models.append(fit_msm(self.dtrajs, self.lag * int(m), self.reversible))
        test = self.msm.ck_test(models, n_metastable_sets=n_sets)
        pred, est = np.asarray(test.predictions), np.asarray(test.estimates)
        return {"lags_ps": np.asarray(test.lagtimes) * self.dt_ps, "predictions": pred,
                "estimates": est, "max_error": float(np.nanmax(np.abs(pred - est)))}

    def summary(self) -> str:
        ts = self.timescales(min(3, self.n_states - 1)) if self.n_states > 1 else []
        lines = [
            f"Markov state model at lag {self.lag} frames ({self.lag_time_ps:g} ps)",
            f"  data: {self.features.n_trajectories} trajectories, {self.features.n_frames} "
            f"frames, {self.features.n_features} features",
            f"  tICA dimensions: {self.tica.output_dimension}",
            f"  states: {self.n_states} of {self.n_clusters} clusters connected "
            f"({self.active_fraction:.1%} of frames)",
            "  slowest timescales (ps): " + (", ".join(f"{t:.4g}" for t in ts) or
                                              "none (a single state has no dynamics)"),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        slow = f"{self.timescales(1)[0]:.4g} ps" if self.n_states > 1 else "none"
        return (f"<KineticModel: {self.n_states} states, lag {self.lag_time_ps:g} ps, "
                f"slowest timescale {slow}>")


def build_msm(ens, lag: int, features=("backbone_torsions",), tica_lag: int | None = None,
              tica_dim: int | None = None, var_cutoff: float = 0.95,
              n_clusters: int | None = None, reversible: bool = True, seed: int = 0) -> KineticModel:
    """Build a Markov state model from a time-ordered ensemble.

    ``lag`` and ``tica_lag`` (default: ``lag``) are in frames. ``n_clusters`` defaults to the
    square root of the frame count, capped at 200. Trajectories are taken from
    ``ens.members``; transitions are never counted across two of them.
    """
    fs = features if isinstance(features, FeatureSet) else featurize(ens, features)
    _check_lag(fs, lag, "the MSM lag")
    tica = fit_tica(fs, lag if tica_lag is None else tica_lag, tica_dim, var_cutoff)
    projected = [tica.transform(d) for d in fs.data]
    if n_clusters is None:
        n_clusters = int(min(max(np.sqrt(fs.n_frames), 2), 200))
    clustering = fit_clusters(projected, n_clusters, seed)
    dtrajs = [np.asarray(clustering.transform(p)) for p in projected]
    msm = fit_msm(dtrajs, lag, reversible)
    return KineticModel(fs, tica, clustering, msm, dtrajs, int(lag), reversible)
