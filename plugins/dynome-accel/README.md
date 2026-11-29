# dynome-accel

Compiled kernels for [dynome](../../README.md). Install it and dynome's default (NumPy)
backend uses it by itself; nothing else changes.

```bash
pip install dynome-accel        # needs a C compiler when no wheel fits your machine
```

```python
import dynome as dn
dn.rmsd(ens, ens, 0)            # now runs the compiled, multi-threaded kernel
dn.use_compiled(False)          # switch back to pure NumPy, for example to compare
```

So far it holds one kernel, RMSD after optimal superposition. It works in single precision
with vectorised loops, one frame per OpenMP thread, and redoes near-identical frames in
double precision, where single precision would cancel. On 20,000 frames of 423 atoms on a
2-core machine it takes 8.5 ms, against 18 ms for MDTraj and 173 ms for dynome's NumPy kernel.

Building with `DYNOME_ACCEL_NATIVE=1` tunes the code for the machine it is built on. On
macOS the default compiler has no OpenMP, so the kernel runs on one thread there.
