"""Compiled kernels for dynome. Installing this package is all that is needed: dynome's
NumPy backend picks it up by itself.

    import dynome_accel
    dynome_accel.rmsd_many(xyz, ref)      # float32 (frames,), nm
"""
import os

from . import _rmsd
from ._rmsd import openmp_threads

__version__ = "0.1.0"
__all__ = ["default_threads", "openmp_threads", "rmsd_many"]


def default_threads() -> int:
    """Threads to use when none are asked for: the CPUs this process may actually use.

    Containers often show every CPU of the host while allowing only a few; starting a thread
    per visible CPU there is far slower than using one. So this takes the smallest of
    ``OMP_NUM_THREADS``, the CPU affinity mask and the container's CPU quota.
    """
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            limits.append(max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:
            quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if quota > 0 and period > 0:
                limits.append(max(1, quota // period))
        except (OSError, ValueError):
            pass
    env = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if env.isdigit() and int(env) > 0:
        limits.append(int(env))
    return max(1, min(limits))


def rmsd_many(xyz, ref, threads=None):
    """Minimal RMSD of each frame of ``xyz`` (frames, atoms, 3) to ``ref`` (atoms, 3) after
    optimal superposition. Returns float32 (frames,), in the units of the input."""
    return _rmsd.rmsd_many(xyz, ref, default_threads() if not threads else int(threads))
