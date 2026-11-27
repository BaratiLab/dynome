"""Time dynome against MDTraj on the test fixture. Run: python benchmarks/run.py"""
import os
import time

import mdtraj
import numpy as np

import dynome as dn

PDB = os.path.join(os.path.dirname(__file__), "..", "tests", "data", "2EQQ.pdb")


def clock(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best * 1000


def main():
    t = mdtraj.load(PDB, standard_names=False)
    e = dn.load(PDB)
    big_t, big_e = mdtraj.join([t] * 50), e.join([e] * 49)
    pairs = np.random.default_rng(0).choice(e.n_atoms, (5000, 2))
    rows = [
        ("rmsd, 1000 frames x 423 atoms", lambda: dn.rmsd(big_e, big_e, 0),
         lambda: mdtraj.rmsd(big_t, big_t, 0)),
        ("distances, 1000 frames x 5000 pairs", lambda: dn.compute_distances(big_e, pairs),
         lambda: mdtraj.compute_distances(big_t, pairs)),
        ("contacts closest-heavy, 20 frames", lambda: dn.compute_contacts(e),
         lambda: mdtraj.compute_contacts(t)),
        ("surface area, 5 frames", lambda: dn.shrake_rupley(e[:5]),
         lambda: mdtraj.shrake_rupley(t[:5])),
    ]
    backends = ["numpy"]
    try:
        import torch  # noqa: F401
        backends.append("torch")
    except ImportError:
        pass
    print(f"{'':38s}" + "".join(f"{'dynome/' + b:>16s}" for b in backends) + f"{'mdtraj':>12s}")
    for name, ours, theirs in rows:
        cells = []
        for b in backends:
            with dn.use_backend(b):
                cells.append(f"{clock(ours):13.1f} ms")
        print(f"{name:38s}" + "".join(cells) + f"{clock(theirs):9.1f} ms")


if __name__ == "__main__":
    main()
