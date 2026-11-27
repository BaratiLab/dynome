"""Adaptive sampling: restart simulations from the least explored parts of what has been seen."""
from __future__ import annotations

import numpy as np

import dynome as dn

from .run import _next_member, _open_target, combine, run
from .system import SimSystem, SimulationError


def adaptive_sampling(system: SimSystem, seeds, rounds: int, runs_per_round: int, n_steps: int,
                      report_interval: int, features, n_clusters: int | None = None, store=None,
                      seed: int = 0, **run_options):
    """Rounds of short runs, each round started from the least visited regions so far.

    Round 1 starts from ``seeds`` (any Ensemble matching the system: prepared emulator samples,
    experimental models, earlier frames). After each round, all frames collected so far are
    described by ``features`` (as in ``dynome_kinetics.featurize``) and grouped by k-means;
    the next round starts one run from a random frame of each of the ``runs_per_round`` least
    populated clusters ("least counts" adaptive sampling).

    Returns ``(data, history)``: the Ensemble (or store) of all runs, each run a member, and a
    list with one record per round. Needs ``pip install dynome-kinetics``.
    """
    try:
        import dynome_kinetics as dk
    except ImportError as exc:
        raise SimulationError("adaptive sampling needs the kinetics plugin: "
                              "pip install dynome-kinetics") from exc
    for name, value in (("rounds", rounds), ("runs_per_round", runs_per_round)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise SimulationError(f"{name} must be a positive whole number, got {value!r}")
    if seeds.n_frames == 0:
        raise SimulationError("no seed frames given")
    rng = np.random.default_rng(seed)
    target = None if store is None else _open_target(
        store, system, {"source": "md", **system.description, "protocol": "adaptive"})
    data, history = target, []
    run_seed = seed

    def launch(source, frames, round_number):
        nonlocal data, run_seed
        for f in frames:
            member = _next_member(target, [] if data is None or target is not None else [data])
            out = run(system, source, n_steps, report_interval, frame=int(f), store=target,
                      seed=run_seed, member=member, **run_options)
            run_seed += 1
            if target is None:
                data = out if data is None else combine([data, out])
        if target is not None:
            data = target

    first = (rng.choice(seeds.n_frames, runs_per_round, replace=seeds.n_frames < runs_per_round)
             if seeds.n_frames != runs_per_round else np.arange(seeds.n_frames))
    launch(seeds, first, 1)
    history.append({"round": 1, "started_from": "seeds", "frames": [int(f) for f in first],
                    "total_frames": int(data.n_frames)})
    for r in range(2, rounds + 1):
        fs = dk.featurize(data, features)
        matrix = np.concatenate(fs.data)
        order = np.concatenate(fs.frames)
        k = n_clusters or int(min(max(np.sqrt(len(matrix)), runs_per_round, 2), 200))
        k = min(k, len(np.unique(matrix.round(12), axis=0)))
        clustering = dk.fit_clusters([matrix], k, seed=seed + r)
        labels = np.asarray(clustering.transform(matrix))
        counts = np.bincount(labels, minlength=k)
        visited = np.flatnonzero(counts)
        rarest = visited[np.argsort(counts[visited], kind="stable")][:runs_per_round]
        picks = [int(order[rng.choice(np.flatnonzero(labels == c))]) for c in rarest]
        while len(picks) < runs_per_round:                # fewer clusters than runs: reuse them
            c = rarest[len(picks) % len(rarest)]
            picks.append(int(order[rng.choice(np.flatnonzero(labels == c))]))
        source = data if target is None else dn.open_store(target.path)
        launch(source, picks, r)
        history.append({"round": r, "started_from": "least populated clusters", "frames": picks,
                        "cluster_counts_chosen": [int(counts[c]) for c in rarest],
                        "median_cluster_count": float(np.median(counts[visited])),
                        "n_clusters": int(k), "total_frames": int(data.n_frames)})
    return data, history
