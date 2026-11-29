import os
import sys

import numpy
from setuptools import Extension, setup

if sys.platform == "win32":
    compile_args, link_args = ["/O2", "/openmp"], []
elif sys.platform == "darwin":            # Apple clang has no OpenMP by default
    compile_args, link_args = ["-O3", "-ffast-math"], []
else:
    compile_args, link_args = ["-O3", "-ffast-math", "-fopenmp"], ["-fopenmp"]
if os.environ.get("DYNOME_ACCEL_NATIVE"):  # tune for this machine; not for wheels you share
    compile_args.append("-march=native")
elif sys.platform not in ("win32", "darwin") and os.uname().machine == "x86_64":
    compile_args.append("-mavx2")           # every x86-64 CPU since about 2013
    compile_args.append("-mfma")

setup(ext_modules=[Extension("dynome_accel._rmsd", ["src/dynome_accel/_rmsd.c"],
                             include_dirs=[numpy.get_include()],
                             extra_compile_args=compile_args, extra_link_args=link_args)])
