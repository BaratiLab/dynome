"""Standard figures for ensembles. Needs matplotlib (``pip install 'dynome-view[plots]'``)."""
from __future__ import annotations

import numpy as np

import dynome as dn

from .viewer import ViewError

KT_KJ_MOL_300K = 2.494339


def _plt():
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plots need matplotlib: pip install 'dynome-view[plots]'") from exc
    return plt


def _axes(ax, figsize):
    plt = _plt()
    if ax is not None:
        return ax.figure, ax
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    return fig, ax


def _weights(ens, weights, n):
    w = np.asarray(ens.weights if weights is None else weights, dtype=np.float64)
    if w.shape != (n,):
        raise ViewError(f"weights must have one entry per frame ({n})")
    return w / w.sum()


def plot_free_energy(x, y, weights=None, bins: int = 60, temperature: float = 300.0,
                     labels=("x", "y"), max_kj_mol: float | None = None, ax=None):
    """Free-energy surface over two per-frame coordinates: F = -kT ln p, in kJ/mol.

    ``weights`` (per frame) should be equilibrium weights, for example from an MSM; without
    them the surface reflects how the data was sampled. The lowest bin is set to zero. Empty
    bins are left blank.
    """
    x, y = np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape or len(x) == 0:
        raise ViewError("x and y must be per-frame arrays of the same, non-zero length")
    w = np.full(len(x), 1.0 / len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != x.shape or w.sum() <= 0:
        raise ViewError("weights must have one non-negative entry per frame")
    hist, xe, ye = np.histogram2d(x, y, bins=bins, weights=w / w.sum())
    kt = KT_KJ_MOL_300K * temperature / 300.0
    with np.errstate(divide="ignore"):
        f = -kt * np.log(hist)
    f -= f[np.isfinite(f)].min()
    f[~np.isfinite(f)] = np.nan
    fig, ax = _axes(ax, (5.2, 4.2))
    mesh = ax.pcolormesh(xe, ye, f.T, cmap="viridis", vmax=max_kj_mol, shading="flat")
    fig.colorbar(mesh, ax=ax, label="free energy (kJ/mol)")
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    return fig


def plot_ramachandran(ens, residue: int | None = None, weights=None, bins: int = 72, ax=None):
    """Backbone phi/psi density in degrees, for all residues or one (by residue index)."""
    phi_idx, phi = dn.compute_phi(ens)
    psi_idx, psi = dn.compute_psi(ens)
    top = ens.topology
    phi_res = {int(top.atom_residue[q[1]]): k for k, q in enumerate(phi_idx)}
    psi_res = {int(top.atom_residue[q[1]]): k for k, q in enumerate(psi_idx)}
    both = sorted(set(phi_res) & set(psi_res))
    if residue is not None:
        if residue not in both:
            raise ViewError(f"residue index {residue} has no phi/psi pair (terminal residues "
                            "lack one of them)")
        both = [residue]
    if not both:
        raise ViewError("no residues with both phi and psi; this needs a protein")
    w = _weights(ens, weights, ens.n_frames)
    a = np.degrees(np.concatenate([phi[:, phi_res[r]] for r in both]))
    b = np.degrees(np.concatenate([psi[:, psi_res[r]] for r in both]))
    fig, ax = _axes(ax, (4.6, 4.2))
    hist = ax.hist2d(a, b, bins=bins, range=[[-180, 180], [-180, 180]],
                     weights=np.tile(w, len(both)) / len(both), cmap="Blues", cmin=1e-12)
    fig.colorbar(hist[3], ax=ax, label="probability per bin")
    ax.set_xlabel("phi (degrees)")
    ax.set_ylabel("psi (degrees)")
    ax.set_xticks(range(-180, 181, 90))
    ax.set_yticks(range(-180, 181, 90))
    ax.set_aspect("equal")
    ax.set_title(str(top.residue(residue)) if residue is not None else f"{len(both)} residues",
                 fontsize=10)
    return fig


def plot_contact_map(ens, cutoff_nm: float = 0.45, scheme: str = "closest-heavy", weights=None,
                     ax=None):
    """How often each pair of residues is in contact (fraction of the ensemble)."""
    dist, pairs = dn.compute_contacts(ens, scheme=scheme)
    if len(pairs) == 0:
        raise ViewError("no residue pairs to compare; contacts need at least four protein residues")
    w = _weights(ens, weights, ens.n_frames)
    freq = np.tensordot(w, (dist < cutoff_nm).astype(np.float64), axes=(0, 0))
    n = ens.n_residues
    grid = np.full((n, n), np.nan)
    grid[pairs[:, 0], pairs[:, 1]] = freq
    grid[pairs[:, 1], pairs[:, 0]] = freq
    fig, ax = _axes(ax, (4.8, 4.2))
    image = ax.imshow(grid, origin="lower", cmap="magma_r", vmin=0, vmax=1, interpolation="nearest")
    fig.colorbar(image, ax=ax, label=f"fraction within {cutoff_nm:g} nm")
    ax.set_xlabel("residue index")
    ax.set_ylabel("residue index")
    return fig


def plot_timeseries(ens, values, label: str = "value", ax=None):
    """A per-frame observable against time, one line per member (independent run)."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (ens.n_frames,):
        raise ViewError(f"values must have one entry per frame ({ens.n_frames})")
    fig, ax = _axes(ax, (6.0, 3.2))
    members = np.asarray(ens.members)
    ids = np.unique(members)
    for m in ids:
        rows = np.flatnonzero(members == m)
        x = np.asarray(ens.time)[rows] if ens.time is not None else np.arange(len(rows))
        ax.plot(x, values[rows], lw=1.0, label=f"run {m}" if len(ids) > 1 else None)
    ax.set_xlabel("time (ps)" if ens.time is not None else "frame")
    ax.set_ylabel(label)
    if 1 < len(ids) <= 8:
        ax.legend(frameon=False, fontsize=8)
    return fig


def plot_implied_timescales(model, lags, k: int = 3, ax=None):
    """Implied timescales of a ``dynome_kinetics`` model against lag time (both in ps).

    Timescales that level off as the lag grows support the model. The shaded region is where a
    timescale is shorter than the lag and cannot be resolved.
    """
    lags = sorted(int(l) for l in lags)
    its = model.implied_timescales(lags, k)
    lag_ps = np.array(lags) * model.dt_ps
    fig, ax = _axes(ax, (5.2, 3.6))
    for j in range(its.shape[1]):
        ax.plot(lag_ps, its[:, j], marker="o", ms=4, lw=1.2, label=f"process {j + 1}")
    ax.fill_between(lag_ps, lag_ps, ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else lag_ps.min() / 10,
                    color="0.85", lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("lag time (ps)")
    ax.set_ylabel("implied timescale (ps)")
    ax.legend(frameon=False, fontsize=8)
    return fig
